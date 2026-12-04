# Zero-Cool-Mini TP1 replicas on node06

Two single-GPU SGLang replicas of `Blackfrost-Research/Zero-Cool-Mini`
(revision `0cf85ede3361856865c7cdde3da89a01adb52970`) on RTX PRO 6000
Blackwell, GPUs 2-3, deployed 2026-12-04 on the GPUs freed by stopping
`qwen4-sg-e2/e3`. GLM-5.3-Flash TP2 replicas on GPUs 4-7 and the remaining
Qwen4 replicas on GPUs 0-1 are untouched.

- Loopback ports: `127.0.0.1:8084` (a, GPU 2), `127.0.0.1:8085` (b, GPU 3).
- Model weights: `/prod/models/Blackfrost-Research/Zero-Cool-Mini-0cf85ede3361`
  (read-only; the 19.5 GiB shard + 0.6 GiB MTP module plus tokenizer/config
  files only — no ASSETS/BENCHMARKS/RECIPE trees).
- Image: `lmsysorg/sglang:inkling-2-mini`, pinned by digest in
  `docker-compose.yaml` and enforced by `validate-compose.py`.
- Serving recipe: the model card's single-GPU/local-Blackwell DSPARK recipe
  (FA4 + DSPARK, EP == TP == 1). The publisher validated it on B300; SM120
  boot/smoke evidence is in EXPERIMENTS.md (2026-12-04).
- Both replicas sit behind the shared ramjet LB as upstreams `zero-cool-mini-a`
  and `zero-cool-mini-b` under the model name `zero-cool-mini` (see
  `deploy/qwen38_glm53_kev/docker-compose.yaml`).

Recreate one replica while the peer keeps serving:

```bash
docker compose -f /home/luke/inference/zero_cool_mini/docker-compose.yaml \
  up -d --no-deps zero-cool-mini-a
```

Rollback (free GPUs 2-3 for qwen4 again): stop both replicas here, then
restore `qwen4-sg-e2/e3` from the qwen4 compose git history.
