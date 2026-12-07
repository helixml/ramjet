import assert from "node:assert/strict"
import test from "node:test"

import {
  fmtTierShare,
  integrateCacheTiers,
  summarizeEngineCacheTiers,
  summarizeFleetCacheTiers,
} from "./cacheTiers.ts"

test("integrates exact L1, L2, and L3 token totals over raw and downsampled windows", () => {
  // 4 samples, 5 s apart: one 38,144-token L3 burst in a single 5 s tick.
  const rows = [
    { t: 5_000, l1: 10_000, l2: 0, l3: 0 },
    { t: 10_000, l1: 10_000, l2: 2_000, l3: 0 },
    { t: 15_000, l1: 10_000, l2: 0, l3: 7_628.8 },
    { t: 20_000, l1: 10_000, l2: 0, l3: 0 },
  ]
  const summary = integrateCacheTiers(rows)
  assert.equal(summary.hasData, true)
  assert.ok(Math.abs(summary.l1Tokens - 200_000) < 1e-6)
  assert.ok(Math.abs(summary.l2Tokens - 10_000) < 1e-6)
  assert.ok(Math.abs(summary.l3Tokens - 38_144) < 1e-6)
  assert.ok(Math.abs(summary.totalTokens - 248_144) < 1e-6)
  assert.ok(summary.l1SharePct != null && summary.l1SharePct > 80)
  assert.ok(summary.l3SharePct != null && summary.l3SharePct > 15)
})

test("clamps outage gaps so a burst after downtime does not fabricate hours of tokens", () => {
  const rows = [
    { t: 5_000, l1: 100, l2: 0, l3: 0 },
    { t: 10_000, l1: 100, l2: 0, l3: 0 },
    { t: 15_000, l1: 100, l2: 0, l3: 0 },
    // 2-hour downtime gap followed by one burst tick.
    { t: 15_000 + 7_200_000, l1: 1_000, l2: 0, l3: 500 },
  ]
  const summary = integrateCacheTiers(rows)
  // Gap falls back to the 5 s median step, so L3 = 500 * 5 = 2,500 tokens (not 500 * 7200).
  assert.ok(Math.abs(summary.l3Tokens - 2_500) < 1e-6, `got ${summary.l3Tokens}`)
})

test("reports no data when engines do not publish tiered cache metrics", () => {
  const summary = summarizeFleetCacheTiers([
    { t: 1_000, serving: { inflight: 1, requests_per_second: 1, prompt_tps: 100, gen_tps: 50, cached_tps: 80, ttft_p50_ms: 10, ttft_p95_ms: 20, tpot_p95_ms: 5, cache_hit_pct: 80 } },
  ])
  assert.equal(summary.hasData, false)
  assert.equal(summary.totalTokens, 0)
  assert.equal(summary.l1SharePct, null)
})

test("summarizes per-engine cache tiers and omits non-reporting engines", () => {
  const points = [
    {
      t: 5_000,
      engines: [
        { endpoint: "http://glm-c:8000", running: 1, waiting: 0, kv_cache_pct: 20, gen_tps: 10, prompt_tps: 100, prefix_hit_pct: 90, cache_l1_tps: 200, cache_l2_tps: 50, cache_l3_tps: 25 },
        { endpoint: "http://vllm:8000", running: 1, waiting: 0, kv_cache_pct: 20, gen_tps: 10, prompt_tps: 100, prefix_hit_pct: 90 },
      ],
    },
    {
      t: 10_000,
      engines: [
        { endpoint: "http://glm-c:8000", running: 1, waiting: 0, kv_cache_pct: 20, gen_tps: 10, prompt_tps: 100, prefix_hit_pct: 90, cache_l1_tps: 400, cache_l2_tps: 0, cache_l3_tps: 75 },
        { endpoint: "http://vllm:8000", running: 1, waiting: 0, kv_cache_pct: 20, gen_tps: 10, prompt_tps: 100, prefix_hit_pct: 90 },
      ],
    },
  ]
  const byEngine = summarizeEngineCacheTiers(points)
  assert.equal(byEngine.has("http://vllm:8000"), false)
  const glm = byEngine.get("http://glm-c:8000")
  assert.ok(glm)
  assert.ok(Math.abs(glm.l1Tokens - 3_000) < 1e-6)
  assert.ok(Math.abs(glm.l2Tokens - 250) < 1e-6)
  assert.ok(Math.abs(glm.l3Tokens - 500) < 1e-6)
})

test("fmtTierShare keeps tiny non-zero L2/L3 contributions distinct from zero", () => {
  assert.equal(fmtTierShare(null, 0), "—")
  assert.equal(fmtTierShare(0, 0), "0%")
  assert.equal(fmtTierShare(0.02, 4_096), "<0.1%")
  assert.equal(fmtTierShare(0.14, 38_144), "0.1%")
  assert.equal(fmtTierShare(98.34, 32_000_000), "98.3%")
  assert.equal(fmtTierShare(100, 10_000), "100%")
})
