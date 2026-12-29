# Cyber-Frost-35B TP1 replicas on node06

> **Current state (2026-12-29):** both `cyber-frost-35b-a` and
> `cyber-frost-35b-b` are **stopped, not removed**, and are no longer listed
> by Ramjet; they remain as the pre-NemoChonk rollback path. Start them only
> during a rollback.

Two single-GPU SGLang replicas of `Blackfrost-AI/Cyber-Frost-35B-NVFP4`
(revision `a7a2126a2034453f2ed5df620443c546ef0d7d55`, Qwen4-35B-A3B DWM +
Zero-Gemini `xhigh` Cyber-Heal derivative) on RTX PRO 6000 Blackwell, GPUs 2-3,
deployed 2026-12-04 to replace `Zero-Cool-Mini` (`zero-cool-mini-a/b` remain
stopped, not removed, for rollback). GLM-5.3-Flash TP2 replicas on GPUs 4-7 and
stock Qwen4-35B-A3B TP1 replicas on GPUs 0-1 are untouched.

- Loopback ports: `127.0.0.1:8086` (a, GPU 2), `127.0.0.1:8087` (b, GPU 3).
- Model weights: `/prod/models/Blackfrost-AI/Cyber-Frost-35B-NVFP4-a7a2126a2034`
  (read-only; 11 NVFP4/FP8 PLE safetensors shards + tokenizer/config files,
  SHA-256 verified against `SHA256SUMS`; excludes `ASSETS/`, `DWM_RECIPE/`,
  `evidence/`, and `deployment-kit/`).
- Draft weights: `/prod/models/RadixArk/Qwen4-35B-A3B-Dflash2-cb9d9b218715`
  (shared read-only with `deploy/qwen4_35b_a3b`).
- Image: `lmsysorg/sglang:qwen4`, pinned by digest in `docker-compose.yaml` and
  enforced by `validate-compose.py`.
- Serving recipe: mirrors `deploy/qwen4_35b_a3b` (Cell B: SGLang NVFP4 +
  `flashinfer_cutlass` + GPU PLE + DFlash2 block-8 with `--speculative-draft-kv-cache-dtype=bf16`
  and `--hybrid-cache-checkpoints-level=2`).
- SGLang `modelopt_mixed` compatibility repairs applied losslessly to the local
  checkpoint (0 tensor payload bytes modified):
  1. Generated `hf_quant_config.json` directly from `config.json`'s
     `quantization_config` (identical schema to `RadixArk/Qwen4-35B-A3B-NVFP4`),
     required by `sglang`'s `modelopt_mixed` loader (`weight_utils.py`).
  2. Patched `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale`
     shape in `model-00001-of-00011.safetensors` JSON header from `[]` to `[1]`
     (the only schema diff across all 124,267 tensors vs `RadixArk/Qwen4-35B-A3B-NVFP4`).
- Historical: these replicas were upstreams `cyber-frost-35b-a`/`b` under the
  model name `cyber-frost-35b` before the 2026-12-29 reshape; the current LB
  topology is in `deploy/qwen38_glm53_kev/README.md`.

Recreate one replica while the peer keeps serving:

```bash
docker compose -f /home/luke/inference/cyber_frost_35b/docker-compose.yaml \
  up -d --no-deps cyber-frost-35b-a
```

Rollback to `Zero-Cool-Mini`: stop `cyber-frost-35b-a` and `cyber-frost-35b-b`,
start the stopped `zero-cool-mini-a`/`b` containers, and restore the pre-swap
`deploy/qwen38_glm53_kev/docker-compose.yaml` backup under
`/run/lock/ramjet-node06-deployment.lock`.
