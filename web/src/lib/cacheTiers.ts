import type { Sample } from "./api"

export interface CacheTierRow {
  t: number
  l1?: number | null
  l2?: number | null
  l3?: number | null
}

export interface CacheTierSummary {
  /** True when at least one sample carried tiered cache telemetry. */
  hasData: boolean
  /** Integrated cached prompt tokens served from L1 (GPU VRAM / device). */
  l1Tokens: number
  /** Integrated cached prompt tokens served from L2 (host DRAM HiCache). */
  l2Tokens: number
  /** Integrated cached prompt tokens served from L3 (NVMe / storage HiCache). */
  l3Tokens: number
  /** Sum of L1 + L2 + L3 tokens over the integrated window. */
  totalTokens: number
  /** Share of tiered cached tokens served by each tier, or null if none. */
  l1SharePct: number | null
  l2SharePct: number | null
  l3SharePct: number | null
  /** Average host disk write rate in GB/hr across the window (NVMe endurance sizing). */
  diskWriteGbPerHour?: number | null
  /** Projected daily NVMe write volume in TB/day at the window's write rate. */
  diskWriteTbPerDay?: number | null
  /** Average empirical prefill share of request time (p in Little's Law). */
  prefillSharePct?: number | null
  /** Theoretical PD disaggregation decode interactivity multiplier 1/(1-p). */
  pdDisaggGain?: number | null
}

const DEFAULT_STEP_MS = 5_000
const MIN_MAX_GAP_MS = 60_000

function finiteNonNeg(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null
}

function medianPositiveStep(rows: CacheTierRow[]): number {
  const gaps: number[] = []
  for (let i = 1; i < rows.length; i += 1) {
    const gap = rows[i].t - rows[i - 1].t
    if (Number.isFinite(gap) && gap > 0) gaps.push(gap)
  }
  if (gaps.length === 0) return DEFAULT_STEP_MS
  gaps.sort((a, b) => a - b)
  return gaps[Math.floor(gaps.length / 2)]
}

/**
 * Integrates per-second L1 / L2 / L3 cache hit rates over a time-ordered series
 * into total cached tokens served from each tier during that window.
 *
 * Because downsampled buckets store the arithmetic mean of rates (including
 * zero-rate idle ticks), integrating `rate * dt` recovers exact token totals
 * on both raw 5 s scrapes and downsampled multi-hour ranges. Gaps larger than
 * four normal steps (e.g. a restart or outage) fall back to one normal step so
 * silence never multiplies a single burst rate into fabricated volume.
 */
export function integrateCacheTiers(rows: CacheTierRow[]): CacheTierSummary {
  let hasData = false
  let l1Tokens = 0
  let l2Tokens = 0
  let l3Tokens = 0

  if (rows.length > 0) {
    const stepMs = medianPositiveStep(rows)
    const maxGapMs = Math.max(stepMs * 4, MIN_MAX_GAP_MS)
    for (let i = 0; i < rows.length; i += 1) {
      const row = rows[i]
      const l1 = finiteNonNeg(row.l1)
      const l2 = finiteNonNeg(row.l2)
      const l3 = finiteNonNeg(row.l3)
      if (l1 == null && l2 == null && l3 == null) continue
      hasData = true

      let dtMs: number
      if (i > 0) {
        const gap = row.t - rows[i - 1].t
        dtMs = gap > 0 && gap <= maxGapMs ? gap : stepMs
      } else if (rows.length > 1) {
        const gap = rows[1].t - row.t
        dtMs = gap > 0 && gap <= maxGapMs ? gap : stepMs
      } else {
        dtMs = stepMs
      }
      const dtSeconds = dtMs / 1000
      if (l1 != null) l1Tokens += l1 * dtSeconds
      if (l2 != null) l2Tokens += l2 * dtSeconds
      if (l3 != null) l3Tokens += l3 * dtSeconds
    }
  }

  const totalTokens = l1Tokens + l2Tokens + l3Tokens
  return {
    hasData,
    l1Tokens,
    l2Tokens,
    l3Tokens,
    totalTokens,
    l1SharePct: totalTokens > 0 ? (l1Tokens / totalTokens) * 100 : null,
    l2SharePct: totalTokens > 0 ? (l2Tokens / totalTokens) * 100 : null,
    l3SharePct: totalTokens > 0 ? (l3Tokens / totalTokens) * 100 : null,
  }
}

/** Fleet-wide L1 / L2 / L3 summary integrated across the sampled series. */
export function summarizeFleetCacheTiers(points: Sample[]): CacheTierSummary {
  const rows: CacheTierRow[] = points.map((sample) => ({
    t: sample.t,
    l1: sample.serving?.cache_l1_tps,
    l2: sample.serving?.cache_l2_tps,
    l3: sample.serving?.cache_l3_tps,
  }))
  const base = integrateCacheTiers(rows)
  let writeSum = 0
  let writeCount = 0
  let prefillSum = 0
  let prefillCount = 0
  for (const sample of points) {
    const w = finiteNonNeg(sample.host?.disk_write_bps)
    if (w != null) {
      writeSum += w
      writeCount += 1
    }
    const p = finiteNonNeg(sample.serving?.prefill_time_share_pct)
    if (p != null) {
      prefillSum += p
      prefillCount += 1
    }
  }
  const avgWriteBps = writeCount > 0 ? writeSum / writeCount : null
  const diskWriteGbPerHour =
    avgWriteBps != null ? (avgWriteBps * 3600) / 1e9 : null
  const diskWriteTbPerDay =
    diskWriteGbPerHour != null ? (diskWriteGbPerHour * 24) / 1000 : null
  const prefillSharePct = prefillCount > 0 ? prefillSum / prefillCount : null
  const pdDisaggGain =
    prefillSharePct != null && prefillSharePct < 95
      ? 1 / (1 - prefillSharePct / 100)
      : null
  return {
    ...base,
    diskWriteGbPerHour,
    diskWriteTbPerDay,
    prefillSharePct,
    pdDisaggGain,
  }
}

/** Per-engine L1 / L2 / L3 summaries keyed by engine endpoint URL. */
export function summarizeEngineCacheTiers(points: Sample[]): Map<string, CacheTierSummary> {
  const byEndpoint = new Map<string, CacheTierRow[]>()
  for (const sample of points) {
    for (const engine of sample.engines ?? []) {
      let rows = byEndpoint.get(engine.endpoint)
      if (!rows) {
        rows = []
        byEndpoint.set(engine.endpoint, rows)
      }
      rows.push({
        t: sample.t,
        l1: engine.cache_l1_tps,
        l2: engine.cache_l2_tps,
        l3: engine.cache_l3_tps,
      })
    }
  }
  const result = new Map<string, CacheTierSummary>()
  for (const [endpoint, rows] of byEndpoint) {
    const summary = integrateCacheTiers(rows)
    if (summary.hasData) {
      result.set(endpoint, summary)
    }
  }
  return result
}

/**
 * Formats a tier's share percentage cleanly without rounding small non-zero
 * L2/L3 contributions down to "0%".
 */
export function fmtTierShare(pct: number | null | undefined, tokens = 0): string {
  if (pct == null || !Number.isFinite(pct)) return "—"
  if (tokens > 0 && pct < 0.05) return "<0.1%"
  if (pct >= 99.95) return "100%"
  if (pct >= 10) return `${pct.toFixed(1)}%`
  if (pct === 0) return "0%"
  return `${pct.toFixed(1)}%`
}
