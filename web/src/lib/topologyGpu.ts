import type { GpuSample } from "./api"

export type TimedRow = { t: number } & Record<string, number | null>

export interface EngineGpuPoint {
  t: number
  util: number | null
  util_min: number | null
  util_max: number | null
  [key: string]: number | null
}

export interface EngineGpuUtilSummary {
  series: EngineGpuPoint[]
  currentPct: number | null
  avgPct: number | null
  peakPct: number | null
  perGpuAvg: Map<number, number>
  hasHistory: boolean
}

function finiteOrNull(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null
}

/**
 * Aggregates per-GPU SM busy series for one topology engine over the selected
 * time range. Missing samples are skipped rather than treated as zero.
 */
export function summarizeEngineGpuUtil(
  gpuIndices: number[],
  gpuRows: TimedRow[],
  liveGpus: GpuSample[],
): EngineGpuUtilSummary {
  const perGpuSum = new Map<number, number>()
  const perGpuCount = new Map<number, number>()

  let totalSum = 0
  let totalCount = 0
  let peakPct: number | null = null

  const series: EngineGpuPoint[] = gpuRows.map((row) => {
    let sum = 0
    let count = 0
    let min: number | null = null
    let max: number | null = null

    for (const index of gpuIndices) {
      const value = finiteOrNull(row[`gpu_${index}`])
      if (value == null) continue
      sum += value
      count += 1
      min = min == null ? value : Math.min(min, value)
      max = max == null ? value : Math.max(max, value)
      perGpuSum.set(index, (perGpuSum.get(index) ?? 0) + value)
      perGpuCount.set(index, (perGpuCount.get(index) ?? 0) + 1)
    }

    const util = count > 0 ? sum / count : null
    if (util != null) {
      totalSum += util
      totalCount += 1
      peakPct = peakPct == null ? util : Math.max(peakPct, util)
    }

    return {
      t: row.t,
      util,
      util_min: min,
      util_max: max,
    }
  })

  const perGpuAvg = new Map<number, number>()
  for (const index of gpuIndices) {
    const count = perGpuCount.get(index) ?? 0
    if (count > 0) {
      perGpuAvg.set(index, (perGpuSum.get(index) ?? 0) / count)
    }
  }

  let liveSum = 0
  let liveCount = 0
  for (const index of gpuIndices) {
    const value = finiteOrNull(liveGpus.find((gpu) => gpu.index === index)?.util_pct)
    if (value == null) continue
    liveSum += value
    liveCount += 1
  }

  return {
    series,
    currentPct: liveCount > 0 ? liveSum / liveCount : null,
    avgPct: totalCount > 0 ? totalSum / totalCount : null,
    peakPct,
    perGpuAvg,
    hasHistory: totalCount >= 2,
  }
}
