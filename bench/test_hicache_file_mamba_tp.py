"""Unit tests for the SGLang HiCacheFile TP>1 Compressed-DSA + Mamba patch."""

from __future__ import annotations

import importlib.util
import pathlib
import unittest


PATCH_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "deploy"
    / "glm53_flash_sm120"
    / "patch-hicache-file-mamba-tp.py"
)


def load_patch_module():
    spec = importlib.util.spec_from_file_location("patch_hicache_file_mamba_tp", PATCH_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


HICACHE_STORAGE_STUB = """\
class HiCacheFile:
    def __init__(self):
        self._evictor = LRUFileEvictor(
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

    def set(self, key, value):
        # Fast path: same key already on disk. Refresh recency and skip rewrite.
        if self.exists(key):
            logger.debug(f"Key {key} already exists. Skipped.")
            self._evictor.touch(suffixed, tensor_path)
            return True

    def _log_key(self, pool_name: str, key: str) -> str:
        return key if pool_name == PoolName.KV else f"{key}.{pool_name}"
"""

LRU_EVICTOR_STUB = """\
class LRUFileEvictor:
    def __init__(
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

    def reserve(self, key, suffixed_key):
        if not self._is_storage_owner:
            logger.warning(
                f"HiCacheFile rank {self._tp_rank} is not the MLA storage owner; "
                f"not caching new key {key} because file eviction is enabled."
            )
            return False

    def _scan_existing_files(self):
        for stem in []:
            # Only files belonging to this rank/model.
            if not stem.endswith(self.config_suffix):
                continue

    def _evict_one(self):
        self._total_bytes -= evict_size
        return "evicted", freed
"""

UNIFIED_TREE_CORE_STUB = """\
class UnifiedTreeCore:
    def __init__(self, params, components):
        self.page_size = params.page_size
        self.is_eagle = params.is_eagle and ComponentType.MAMBA not in components

    def backfill(self):
        for node in []:
            if node is not self.root_node and node.hash_value is None:
                node.hash_value = compute_node_hash_values(node, self.page_size)

    def _split_node(self, new_node, child, split_len):
        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )

    def _add_new_node(self, new_node):
        if self.enable_storage or self.enable_external_cache_linker:
            new_node.hash_value = compute_node_hash_values(new_node, self.page_size)

    def insert_host(self, key, host_value, hash_value, prefix_len):
        while False:
            key = key[prefix_len:]
            host_value = host_value[prefix_len:]
            hash_value = hash_value[prefix_len // self.page_size :]
"""

UNIFIED_RADIX_CACHE_STUB = """\
class UnifiedRadixCache:
    def __init__(self, params):
        self.tree_core = create_tree_core(
            name=self._tree_core_backend,
            params=params,
            components=self.components,
        )

    def init_hicache(self, storage_backend, params):
        if storage_backend is not None and self.page_size != params.page_size:
            raise ValueError(
                "Compressed DSA currently supports L2 HiCache only; "
                "storage hashes and transfers require matching page sizes."
            )

    def _handle_prefetch_result(self, last_host_node_id, fetched_key, host_indices, completed_tokens, hash_value):
        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            fetched_key,
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self.page_size],
        )

    def _check_hybrid_prefetch_result(self, hash_value, completed_tokens, pool_transfers, pool_hit_pages):
        expected_tokens = len(hash_value) * self.page_size
        all_succeeded = completed_tokens == expected_tokens and all(
            transfer.keys is not None and count == len(transfer.keys)
            for transfer, count in zip(pool_transfers, pool_hit_pages)
        )
        if pool_transfers and not all_succeeded:
            # Drop the KV beliefs from the first page any pool failed to serve;
            # the next insert then re-writes that span through one FULL check,
            # restoring the missing aux pages.
            keep_pages = completed_tokens // self.page_size

    def _invalidate(self, chain, operation):
        self.storage_existence_cache.invalidate_beyond(
            PoolName.KV, chain, keep_pages=operation.storage_hit_count // self.page_size
        )

    def _drain(self, cc, n_storage_hit, alloc_len, operation):
        if True:
            operation.storage_hit_count = alloc_len
            operation.hash_value = operation.hash_value[: alloc_len // self.page_size]
        if True:
            for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):
                req_id = operation.request_id
                hit_tokens = operation.storage_hit_count

    def attach_storage_backend(self):
        if self.page_size != self.cache_controller.page_size:
            return False, "Compressed DSA currently supports L2 HiCache only."
"""


class PatchHiCacheFileMambaTpTest(unittest.TestCase):
    def test_patch_hicache_storage_transforms_and_compiles(self):
        mod = load_patch_module()
        patched = mod.patch_hicache_storage(HICACHE_STORAGE_STUB)
        compile(patched, "hicache_storage.py", "exec")
        self.assertIn("def _component_rank_suffix", patched)
        self.assertIn('f"_tp{self._tp_rank}_{self._tp_size}"', patched)
        self.assertIn("if os.path.exists(tensor_path):", patched)
        self.assertIn("tp_size=tp_size,", patched)

    def test_patch_lru_evictor_transforms_and_compiles(self):
        mod = load_patch_module()
        patched = mod.patch_lru_evictor(LRU_EVICTOR_STUB)
        compile(patched, "lru_file_evictor.py", "exec")
        self.assertIn("if self._is_own_mamba_shard(suffixed_key):", patched)
        self.assertIn("if self._is_sibling_mamba_shard(stem):", patched)
        self.assertIn("self._unlink_sibling_mamba_shards(evict_stem)", patched)

    def test_patch_unified_tree_core_transforms_and_compiles(self):
        mod = load_patch_module()
        patched = mod.patch_unified_tree_core(UNIFIED_TREE_CORE_STUB)
        compile(patched, "unified_tree_core.py", "exec")
        self.assertIn("self.hash_page_size = params.page_size", patched)
        self.assertEqual(patched.count("self.hash_page_size"), 5)

    def test_patch_unified_radix_cache_transforms_and_compiles(self):
        mod = load_patch_module()
        patched = mod.patch_unified_radix_cache(UNIFIED_RADIX_CACHE_STUB)
        compile(patched, "unified_radix_cache.py", "exec")
        self.assertIn("self.tree_core.hash_page_size = self._transfer_page_size", patched)
        self.assertIn("hit_tokens -= hit_tokens % self.page_size", patched)
        self.assertIn("and completed_tokens % self.page_size == 0", patched)
        self.assertIn("self._transfer_page_size", patched)

    def test_patch_fails_closed_on_missing_anchor(self):
        mod = load_patch_module()
        for fn in (
            mod.patch_hicache_storage,
            mod.patch_lru_evictor,
            mod.patch_unified_tree_core,
            mod.patch_unified_radix_cache,
        ):
            with self.assertRaises(SystemExit):
                fn("class Empty: pass\n")


if __name__ == "__main__":
    unittest.main()
