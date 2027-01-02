// Runtime-configurable automated traffic capture API client & mock state.

import { isMockMode } from "@/lib/api"
import { NotFoundError, UnauthorizedError } from "@/lib/accounting"

export interface RuntimeCaptureConfig {
  enabled: boolean
  models: string[]
  principals: string[]
  sample_rate: number
  max_bytes_per_day: number
}

export interface DroppedStats {
  total: number
  queue_full: number
  daily_budget_exceeded: number
  request_too_large: number
  invalid_json: number
  io_error: number
}

export interface CaptureStatsSnapshot {
  written_total: number
  bytes_total: number
  redactions_total: number
  dropped_total: DroppedStats
  bytes_today: number
  current_file: string | null
  by_model: Record<string, number>
  by_principal: Record<string, number>
}

export interface CapturePrincipalOption {
  key: string
  name: string
  kind: "master" | "anonymous" | "token" | string
}

export interface CaptureStatusResponse {
  configured: boolean
  writable: boolean
  capture_dir: string | null
  config: RuntimeCaptureConfig
  stats: CaptureStatsSnapshot
  available_models: string[]
  available_principals: CapturePrincipalOption[]
}

export type UpdateCaptureRequest = RuntimeCaptureConfig

const MIB = 1024 * 1024

let mockState: CaptureStatusResponse = {
  configured: true,
  writable: true,
  capture_dir: "/var/lib/ramjet-capture",
  config: {
    enabled: true,
    models: [],
    principals: [],
    sample_rate: 1.0,
    max_bytes_per_day: 2 * 1024 * MIB,
  },
  stats: {
    written_total: 1482,
    bytes_total: 184 * MIB,
    redactions_total: 27,
    dropped_total: {
      total: 3,
      queue_full: 0,
      daily_budget_exceeded: 0,
      request_too_large: 2,
      invalid_json: 1,
      io_error: 0,
    },
    bytes_today: 184 * MIB,
    current_file: `capture-${new Date().toISOString().slice(0, 10)}.jsonl`,
    by_model: {
      "GLM-5.3-Flash": 894,
      "Qwen4-35B-A3B": 412,
      "Cyber-Frost-35B-NVFP4": 176,
    },
    by_principal: {
      master: 620,
      tok_opencode: 548,
      tok_ci_eval: 314,
    },
  },
  available_models: [
    "Cyber-Frost-35B-NVFP4",
    "GLM-5.3-Flash",
    "Qwen4-35B-A3B",
  ],
  available_principals: [
    { key: "master", name: "master token", kind: "master" },
    { key: "tok_opencode", name: "opencode-dev", kind: "token" },
    { key: "tok_ci_eval", name: "ci-eval-runner", kind: "token" },
  ],
}

function cloneMock(): CaptureStatusResponse {
  return structuredClone(mockState)
}

async function requestCapture<T>(
  method: "GET" | "PUT",
  body?: UpdateCaptureRequest,
): Promise<T> {
  const path = "/api/capture"
  const response = await fetch(path, {
    method,
    credentials: "same-origin",
    headers:
      body === undefined
        ? { accept: "application/json" }
        : { accept: "application/json", "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (response.status === 401) throw new UnauthorizedError(path)
  if (response.status === 404) {
    const payload = (await response.json().catch(() => null)) as { error?: string } | null
    if (payload?.error) throw new Error(payload.error)
    throw new NotFoundError(path)
  }
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { error?: string } | null
    throw new Error(payload?.error ?? `${path}: HTTP ${response.status}`)
  }
  return (await response.json()) as T
}

export async function fetchCaptureStatus(): Promise<CaptureStatusResponse> {
  if (isMockMode()) return cloneMock()
  return requestCapture<CaptureStatusResponse>("GET")
}

export async function updateCaptureConfig(
  body: UpdateCaptureRequest,
): Promise<CaptureStatusResponse> {
  if (isMockMode()) {
    if (!Number.isFinite(body.sample_rate) || body.sample_rate < 0 || body.sample_rate > 1) {
      throw new Error("sample_rate must be a finite number in 0.0..=1.0")
    }
    if (!Number.isFinite(body.max_bytes_per_day) || body.max_bytes_per_day <= 0) {
      throw new Error("max_bytes_per_day must be > 0")
    }
    mockState = {
      ...mockState,
      config: {
        enabled: body.enabled,
        models: [...new Set(body.models)].sort(),
        principals: [...new Set(body.principals)].sort(),
        sample_rate: body.sample_rate,
        max_bytes_per_day: Math.round(body.max_bytes_per_day),
      },
    }
    return cloneMock()
  }
  return requestCapture<CaptureStatusResponse>("PUT", body)
}
