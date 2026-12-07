#!/usr/bin/env python3
"""Enable L3 HiCacheFile storage on TP>1 hybrid Compressed-DSA + Mamba models.

GLM-5.3-Flash is a hybrid Compressed-DSA MLA + KDA/Mamba model running at TP=2
with physical KV/indexer ``page_size=64`` and ``index_kpool=4`` (so the radix
tree owns 256-token compression groups). Three upstream SGLang v0.4.3 issues
break or block L3 file storage on this topology:

1. ``HiCacheFile`` drops ``_{tp_rank}_{tp_size}`` when ``is_mla_model=True``
   because MLA KV and DSA indexer caches are replicated across TP ranks.
   However, KDA/Mamba linear-attention state IS TP-sharded and
   ``HybridCacheController.should_backup`` backs up ``PoolName.MAMBA`` on every
   TP rank. Without rank-sharded Mamba keys, TP0 and TP1 collide on the same
   ``{hash}.mamba_{model}.bin`` file and TP1 restores TP0's shard (silent
   corruption).
2. When ``max_size`` / ``min_free_space`` eviction is enabled,
   ``LRUFileEvictor`` rejects all writes from non-owner MLA ranks
   (``tp_rank != 0``), blocking TP1 from writing its Mamba shard, and rank 0's
   evictor does not unlink sibling rank shards when evicting rank 0's paired
   Mamba entry.
3. ``UnifiedRadixCache.init_hicache`` rejects any storage backend whenever
   Compressed DSA widens ``self.page_size`` (256) above the physical transfer
   ``params.page_size`` (64), because ``UnifiedTreeCore`` hashed and sliced
   ``node.hash_value`` at ``self.page_size`` instead of ``_transfer_page_size``.

This patch fixes all three fail-closed against pinned upstream SHA-256 digests:
- Appends ``_tp{tp_rank}_{tp_size}`` to ``PoolName.MAMBA`` keys in
  ``HiCacheFile`` when ``is_mla_model`` and ``tp_size > 1``, and checks
  ``os.path.exists(tensor_path)`` in ``HiCacheFile.set`` so a stale per-rank
  metadata cache never skips rewriting an evicted file.
- Admits own rank-sharded Mamba writes on non-owner MLA ranks in
  ``LRUFileEvictor``, skips non-zero sibling shards during rank 0 startup scan,
  and unlinks sibling ``.mamba_tp{r}_{tp_size}.bin`` files when rank 0 evicts
  ``.mamba_tp0_{tp_size}``.
- Separates ``UnifiedTreeCore.hash_page_size`` (physical transfer page size, 64)
  from tree ownership ``page_size`` (256) on Compressed DSA in cache mode,
  flooring L3 prefetch hits to multiples of ``self.page_size`` (256) and
  indexing ``hash_value`` by ``_transfer_page_size`` (64) across backup,
  prefetch, verification, and host-tree insertion.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


SRC = Path("/opt/sglang-source/python/sglang/srt/mem_cache")
HICACHE_STORAGE = SRC / "hicache_storage.py"
HICACHE_STORAGE_SHA256 = "40d892d038557bbce41f3b35369c8a1bf2feeed56b907f709492f7e0f113d313"
LRU_EVICTOR = SRC / "storage/file/lru_file_evictor.py"
LRU_EVICTOR_SHA256 = "9e590e144c1169d463102e9aa147432cf5fa9108f1f8936de1184903c79a1330"
UNIFIED_TREE_CORE = SRC / "unified_cache/unified_tree_core.py"
UNIFIED_TREE_CORE_SHA256 = "3be39f6e9ff429507e7f8391b1e53049394523fd743eef336e831a937a5dbcdc"
UNIFIED_RADIX_CACHE = SRC / "unified_radix_cache.py"
UNIFIED_RADIX_CACHE_SHA256 = "08b9468066c3c896a47d7860a74455243232b4214397a4f490057ae4a4fe63b0"


def replace_once(source: str, old: str, new: str, what: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(f"pinned source shape changed: {what}")
    return source.replace(old, new, 1)


def patch_hicache_storage(source: str) -> str:
    source = replace_once(
        source,
        """        self._evictor = LRUFileEvictor(
            self.file_path,
            self.config_suffix,
            tp_rank=tp_rank,
            is_mla_model=is_mla_model,
            extra_config=storage_config.extra_config,
            on_evict=(
                self.metadata_cache.remove if self.metadata_cache is not None else None
            ),
        )

    def _get_suffixed_key(self, key: str) -> str:
        return key + self.config_suffix

    def _get_component_key(self, key: str, component_name: Optional[str] = None) -> str:
        if component_name is None or component_name in ("__default__", PoolName.KV):
            return self._get_suffixed_key(key)
        return self._get_suffixed_key(f"{key}.{component_name}")
""",
        """        self._tp_rank = tp_rank
        self._tp_size = tp_size
        self._is_mla_model = is_mla_model

        self._evictor = LRUFileEvictor(
            self.file_path,
            self.config_suffix,
            tp_rank=tp_rank,
            tp_size=tp_size,
            is_mla_model=is_mla_model,
            extra_config=storage_config.extra_config,
            on_evict=(
                self.metadata_cache.remove if self.metadata_cache is not None else None
            ),
        )

    def _get_suffixed_key(self, key: str) -> str:
        return key + self.config_suffix

    def _component_rank_suffix(self, component_name: Optional[str]) -> str:
        # Mamba/KDA state is TP-sharded even when the primary MLA KV pool is
        # replicated across TP ranks.
        if (
            self._is_mla_model
            and self._tp_size > 1
            and component_name == PoolName.MAMBA
        ):
            return f"_tp{self._tp_rank}_{self._tp_size}"
        return ""

    def _get_component_key(self, key: str, component_name: Optional[str] = None) -> str:
        if component_name is None or component_name in ("__default__", PoolName.KV):
            return self._get_suffixed_key(key)
        rank_suffix = self._component_rank_suffix(component_name)
        return self._get_suffixed_key(f"{key}.{component_name}{rank_suffix}")
""",
        "HiCacheFile init and component key",
    )
    source = replace_once(
        source,
        """        # Fast path: same key already on disk. Refresh recency and skip rewrite.
        if self.exists(key):
            logger.debug(f"Key {key} already exists. Skipped.")
            self._evictor.touch(suffixed, tensor_path)
            return True
""",
        """        # Fast path: same key already on disk. Check the filesystem directly so
        # a stale per-rank metadata cache never skips rewriting an evicted file.
        if os.path.exists(tensor_path):
            logger.debug(f"Key {key} already exists. Skipped.")
            self._evictor.touch(suffixed, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
""",
        "HiCacheFile.set exists check",
    )
    return replace_once(
        source,
        """    def _log_key(self, pool_name: str, key: str) -> str:
        return key if pool_name == PoolName.KV else f"{key}.{pool_name}"
""",
        """    def _log_key(self, pool_name: str, key: str) -> str:
        if pool_name == PoolName.KV:
            return key
        rank_suffix = self._component_rank_suffix(pool_name)
        return f"{key}.{pool_name}{rank_suffix}"
""",
        "HiCacheFile._log_key",
    )


def patch_lru_evictor(source: str) -> str:
    source = replace_once(
        source,
        """    def __init__(
        self,
        file_path: str,
        config_suffix: str,
        *,
        tp_rank: int,
        is_mla_model: bool,
        extra_config: Optional[dict] = None,
        on_evict: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.file_path = file_path
        self.config_suffix = config_suffix
        self._tp_rank = tp_rank
        self._on_evict = on_evict

        # MLA ranks share the same physical files, so centralize LRU bookkeeping
        # on rank 0; non-MLA ranks each own their own files via the suffix.
        self._is_storage_owner = (not is_mla_model) or (tp_rank == 0)
""",
        """    def __init__(
        self,
        file_path: str,
        config_suffix: str,
        *,
        tp_rank: int,
        tp_size: int = 1,
        is_mla_model: bool = False,
        extra_config: Optional[dict] = None,
        on_evict: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.file_path = file_path
        self.config_suffix = config_suffix
        self._tp_rank = tp_rank
        self._tp_size = tp_size
        self._is_mla_model = is_mla_model
        self._on_evict = on_evict

        # MLA ranks share the same physical files, so centralize LRU bookkeeping
        # on rank 0; non-MLA ranks each own their own files via the suffix.
        self._is_storage_owner = (not is_mla_model) or (tp_rank == 0)
""",
        "LRUFileEvictor.__init__",
    )
    source = replace_once(
        source,
        """        if not self._is_storage_owner:
            logger.warning(
                f"HiCacheFile rank {self._tp_rank} is not the MLA storage owner; "
                f"not caching new key {key} because file eviction is enabled."
            )
            return False
""",
        """        if not self._is_storage_owner:
            # Rank-sharded Mamba state on MLA TP>1 models must still persist on
            # every TP rank; rank 0 unlinks sibling shards when evicting rank 0's
            # paired entry.
            if self._is_own_mamba_shard(suffixed_key):
                return True
            logger.warning(
                f"HiCacheFile rank {self._tp_rank} is not the MLA storage owner; "
                f"not caching new key {key} because file eviction is enabled."
            )
            return False
""",
        "LRUFileEvictor.reserve non-owner mamba shard",
    )
    source = replace_once(
        source,
        """            # Only files belonging to this rank/model.
            if not stem.endswith(self.config_suffix):
                continue
""",
        """            # Only files belonging to this rank/model. Skip non-zero TP
            # sibling mamba shards on rank 0; they are cleaned up alongside
            # rank 0's paired .mamba_tp0_{tp_size} entry.
            if not stem.endswith(self.config_suffix):
                continue
            if self._is_sibling_mamba_shard(stem):
                continue
""",
        "LRUFileEvictor._scan_existing_files sibling skip",
    )
    return replace_once(
        source,
        """        self._total_bytes -= evict_size
        return "evicted", freed
""",
        """        self._unlink_sibling_mamba_shards(evict_stem)
        self._total_bytes -= evict_size
        return "evicted", freed

    def _is_own_mamba_shard(self, stem: str) -> bool:
        if not (self._is_mla_model and self._tp_size > 1):
            return False
        tag = f".mamba_tp{self._tp_rank}_{self._tp_size}{self.config_suffix}"
        return stem.endswith(tag)

    def _is_sibling_mamba_shard(self, stem: str) -> bool:
        if not (self._is_mla_model and self._tp_rank == 0 and self._tp_size > 1):
            return False
        for rank in range(1, self._tp_size):
            if stem.endswith(f".mamba_tp{rank}_{self._tp_size}{self.config_suffix}"):
                return True
        return False

    def _unlink_sibling_mamba_shards(self, evict_stem: str) -> None:
        if not (self._is_mla_model and self._tp_rank == 0 and self._tp_size > 1):
            return
        tag0 = f".mamba_tp0_{self._tp_size}{self.config_suffix}"
        if not evict_stem.endswith(tag0):
            return
        prefix = evict_stem[: -len(tag0)]
        for rank in range(1, self._tp_size):
            sibling_stem = f"{prefix}.mamba_tp{rank}_{self._tp_size}{self.config_suffix}"
            sibling_path = os.path.join(self.file_path, f"{sibling_stem}.bin")
            try:
                os.remove(sibling_path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning(
                    f"HiCacheFile sibling shard cleanup failed for {sibling_stem}: {e}"
                )
""",
        "LRUFileEvictor sibling shard helpers",
    )


def patch_unified_tree_core(source: str) -> str:
    source = replace_once(
        source,
        """        self.page_size = params.page_size
        self.is_eagle = params.is_eagle and ComponentType.MAMBA not in components
""",
        """        self.page_size = params.page_size
        self.hash_page_size = params.page_size
        self.is_eagle = params.is_eagle and ComponentType.MAMBA not in components
""",
        "UnifiedTreeCore.__init__ hash_page_size",
    )
    source = replace_once(
        source,
        """            if node is not self.root_node and node.hash_value is None:
                node.hash_value = compute_node_hash_values(node, self.page_size)
""",
        """            if node is not self.root_node and node.hash_value is None:
                node.hash_value = compute_node_hash_values(node, self.hash_page_size)
""",
        "UnifiedTreeCore.backfill_missing_hash_values",
    )
    source = replace_once(
        source,
        """        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )
""",
        """        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.hash_page_size
        )
""",
        "UnifiedTreeCore._split_node hash_value split",
    )
    source = replace_once(
        source,
        """        if self.enable_storage or self.enable_external_cache_linker:
            new_node.hash_value = compute_node_hash_values(new_node, self.page_size)
""",
        """        if self.enable_storage or self.enable_external_cache_linker:
            new_node.hash_value = compute_node_hash_values(new_node, self.hash_page_size)
""",
        "UnifiedTreeCore._add_new_node hash_value",
    )
    return replace_once(
        source,
        """            key = key[prefix_len:]
            host_value = host_value[prefix_len:]
            hash_value = hash_value[prefix_len // self.page_size :]
""",
        """            key = key[prefix_len:]
            host_value = host_value[prefix_len:]
            hash_value = hash_value[prefix_len // self.hash_page_size :]
""",
        "UnifiedTreeCore.insert_host hash_value slice",
    )


def patch_unified_radix_cache(source: str) -> str:
    source = replace_once(
        source,
        """        self.tree_core = create_tree_core(
            name=self._tree_core_backend,
            params=params,
            components=self.components,
        )
""",
        """        self.tree_core = create_tree_core(
            name=self._tree_core_backend,
            params=params,
            components=self.components,
        )
        if hasattr(self.tree_core, "hash_page_size"):
            self.tree_core.hash_page_size = self._transfer_page_size
""",
        "UnifiedRadixCache.__init__ tree_core.hash_page_size",
    )
    source = replace_once(
        source,
        """        if storage_backend is not None and self.page_size != params.page_size:
            raise ValueError(
                "Compressed DSA currently supports L2 HiCache only; "
                "storage hashes and transfers require matching page sizes."
            )
""",
        """        if storage_backend is not None and self.page_size != params.page_size:
            if (
                self.page_size % params.page_size != 0
                or self.host_memory_mode == "buffer_only"
                or not hasattr(self.tree_core, "hash_page_size")
            ):
                raise ValueError(
                    "Compressed DSA currently supports L2 HiCache only; "
                    "storage hashes and transfers require matching page sizes."
                )
""",
        "UnifiedRadixCache.init_hicache compressed DSA guard",
    )
    source = replace_once(
        source,
        """        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            fetched_key,
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self.page_size],
        )
""",
        """        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            fetched_key,
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self._transfer_page_size],
        )
""",
        "UnifiedRadixCache._handle_prefetch_result hash_value slice",
    )
    source = replace_once(
        source,
        """        expected_tokens = len(hash_value) * self.page_size
        all_succeeded = completed_tokens == expected_tokens and all(
            transfer.keys is not None and count == len(transfer.keys)
            for transfer, count in zip(pool_transfers, pool_hit_pages)
        )
        if pool_transfers and not all_succeeded:
            # Drop the KV beliefs from the first page any pool failed to serve;
            # the next insert then re-writes that span through one FULL check,
            # restoring the missing aux pages.
            keep_pages = completed_tokens // self.page_size
""",
        """        expected_tokens = len(hash_value) * self._transfer_page_size
        all_succeeded = (
            completed_tokens == expected_tokens
            and completed_tokens % self.page_size == 0
            and all(
                transfer.keys is not None and count == len(transfer.keys)
                for transfer, count in zip(pool_transfers, pool_hit_pages)
            )
        )
        if pool_transfers and not all_succeeded:
            # Drop the KV beliefs from the first page any pool failed to serve;
            # the next insert then re-writes that span through one FULL check,
            # restoring the missing aux pages.
            keep_pages = completed_tokens // self._transfer_page_size
""",
        "UnifiedRadixCache._check_hybrid_prefetch_result transfer page size",
    )
    source = replace_once(
        source,
        """        self.storage_existence_cache.invalidate_beyond(
            PoolName.KV, chain, keep_pages=operation.storage_hit_count // self.page_size
        )
""",
        """        self.storage_existence_cache.invalidate_beyond(
            PoolName.KV,
            chain,
            keep_pages=operation.storage_hit_count // self._transfer_page_size,
        )
""",
        "UnifiedRadixCache._invalidate_absent_from_hit_query",
    )
    source = replace_once(
        source,
        """            operation.storage_hit_count = alloc_len
            operation.hash_value = operation.hash_value[: alloc_len // self.page_size]
""",
        """            operation.storage_hit_count = alloc_len
            operation.hash_value = operation.hash_value[
                : alloc_len // self._transfer_page_size
            ]
""",
        "UnifiedRadixCache._try_alloc_storage_hit hash_value slice",
    )
    source = replace_once(
        source,
        """            for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):
                req_id = operation.request_id
                hit_tokens = operation.storage_hit_count
""",
        """            for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):
                req_id = operation.request_id
                hit_tokens = operation.storage_hit_count
                if self.page_size != self._transfer_page_size:
                    hit_tokens -= hit_tokens % self.page_size
                    operation.storage_hit_count = hit_tokens
                    operation.hash_value = operation.hash_value[
                        : hit_tokens // self._transfer_page_size
                    ]
""",
        "UnifiedRadixCache._drain_and_alloc_storage_hit align hit_tokens",
    )
    return replace_once(
        source,
        """        if self.page_size != self.cache_controller.page_size:
            return False, "Compressed DSA currently supports L2 HiCache only."
""",
        """        if self.page_size != self.cache_controller.page_size and (
            self.page_size % self.cache_controller.page_size != 0
            or self.host_memory_mode == "buffer_only"
            or not hasattr(self.tree_core, "hash_page_size")
        ):
            return False, "Compressed DSA currently supports L2 HiCache only."
""",
        "UnifiedRadixCache.attach_storage_backend compressed DSA guard",
    )


def apply(path: Path, expected: str, patch) -> str:
    source = path.read_text()
    actual = hashlib.sha256(source.encode()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{path}: expected SHA-256 {expected}, got {actual}")
    patched = patch(source)
    compile(patched, str(path), "exec")
    path.write_text(patched)
    return hashlib.sha256(patched.encode()).hexdigest()


def main() -> None:
    for path, expected, patch in (
        (HICACHE_STORAGE, HICACHE_STORAGE_SHA256, patch_hicache_storage),
        (LRU_EVICTOR, LRU_EVICTOR_SHA256, patch_lru_evictor),
        (UNIFIED_TREE_CORE, UNIFIED_TREE_CORE_SHA256, patch_unified_tree_core),
        (UNIFIED_RADIX_CACHE, UNIFIED_RADIX_CACHE_SHA256, patch_unified_radix_cache),
    ):
        print(f"{path}: {apply(path, expected, patch)}")


if __name__ == "__main__":
    main()
