import assert from "node:assert/strict"
import test from "node:test"

import { summarizeEngineGpuUtil } from "./topologyGpu.ts"

test("computes engine mean, min/max envelope, peak, and per-GPU averages across TP ranks", () => {
  const gpuRows = [
    { t: 10_000, gpu_0: 20, gpu_1: 40, gpu_6: 90 },
    { t: 20_000, gpu_0: 60, gpu_1: 80, gpu_6: 10 },
    { t: 30_000, gpu_0: null, gpu_1: 100, gpu_6: 0 },
  ]
  const liveGpus = [
    { index: 0, name: "GPU", util_pct: 10, mem_used_bytes: null, mem_total_bytes: null, power_watts: null, temp_c: null, sm_mhz: null },
    { index: 1, name: "GPU", util_pct: 30, mem_used_bytes: null, mem_total_bytes: null, power_watts: null, temp_c: null, sm_mhz: null },
  ]

  const summary = summarizeEngineGpuUtil([0, 1], gpuRows, liveGpus)
  assert.equal(summary.hasHistory, true)
  assert.equal(summary.currentPct, 20)
  // Sample means: 30, 70, 100 -> average 66.666..., peak 100
  assert.ok(summary.avgPct != null && Math.abs(summary.avgPct - 200 / 3) < 1e-6)
  assert.equal(summary.peakPct, 100)
  assert.equal(summary.series[0].util, 30)
  assert.equal(summary.series[0].util_min, 20)
  assert.equal(summary.series[0].util_max, 40)
  assert.equal(summary.series[2].util, 100)
  assert.equal(summary.perGpuAvg.get(0), 40)
  assert.ok(Math.abs((summary.perGpuAvg.get(1) ?? 0) - 220 / 3) < 1e-6)
})

test("handles empty GPU ownership and missing telemetry without fabricating zeros", () => {
  const summary = summarizeEngineGpuUtil(
    [],
    [{ t: 10_000, gpu_0: 50 }, { t: 20_000, gpu_0: 50 }],
    [],
  )
  assert.equal(summary.hasHistory, false)
  assert.equal(summary.currentPct, null)
  assert.equal(summary.avgPct, null)
  assert.equal(summary.peakPct, null)
  assert.equal(summary.perGpuAvg.size, 0)

  const missingTelemetry = summarizeEngineGpuUtil(
    [6],
    [{ t: 10_000, gpu_6: null }, { t: 20_000, gpu_6: null }],
    [],
  )
  assert.equal(missingTelemetry.hasHistory, false)
  assert.equal(missingTelemetry.avgPct, null)
  assert.equal(missingTelemetry.peakPct, null)
})
