// Model inventory + managed model aliases / outage fallbacks.
// Mirrors src/model_aliases.rs (snake_case JSON) with deterministic `?mock=1`
// support aligned to accountingMock.ts.

import { isMockMode } from "@/lib/api"
import { NotFoundError, UnauthorizedError } from "@/lib/accounting"

export type AliasMode = "always" | "on_outage"
export type AliasSource = "static" | "managed"

export interface ModelUpstreamView {
  index: number
  endpoint: string
  healthy: boolean
  drained: boolean
  inflight: number
}

export interface ActiveRedirectView {
  target: string
  mode: AliasMode
}

export type ModelStatus = "serving" | "degraded" | "unavailable"

export interface ServedModelView {
  id: string
  replicas: number
  healthy_replicas: number
  drained_replicas: number
  inflight: number
  status: ModelStatus
  upstreams: ModelUpstreamView[]
  active_redirect: ActiveRedirectView | null
}

export interface AliasView {
  alias: string
  target: string
  effective_target: string
  mode: AliasMode
  source: AliasSource
  description: string
  active: boolean
  overrides_model: boolean
  created_at_ms: number | null
  updated_at_ms: number | null
}

export interface ModelsOverviewResponse {
  multi_model: boolean
  persisted: boolean
  can_manage: boolean
  models: ServedModelView[]
  aliases: AliasView[]
}

export interface AliasCreate {
  alias: string
  target: string
  mode: AliasMode
  description?: string
}

export interface AliasPatch {
  target?: string
  mode?: AliasMode
  description?: string
}

function encodeAliasPath(alias: string): string {
  return alias
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")
}

async function request<T>(
  path: string,
  init: { method?: string; body?: unknown } = {},
): Promise<T> {
  const response = await fetch(path, {
    method: init.method ?? "GET",
    credentials: "same-origin",
    headers:
      init.body === undefined
        ? { accept: "application/json" }
        : { accept: "application/json", "content-type": "application/json" },
    body: init.body === undefined ? undefined : JSON.stringify(init.body),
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
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

// ---------------------------------------------------------------------------
// Deterministic mock data for `?mock=1`
// ---------------------------------------------------------------------------

interface MockManagedEntry {
  alias: string
  target: string
  mode: AliasMode
  description: string
  created_at_ms: number
  updated_at_ms: number
}

const MOCK_NOW = Date.now()
const MOCK_DAY = 86_400_000

const MOCK_MODELS_BASE: Array<{
  id: string
  upstreams: ModelUpstreamView[]
}> = [
  {
    id: "qwen3.8-flash-next",
    upstreams: [
      { index: 0, endpoint: "http://qwen38flashnext-a:8000", healthy: true, drained: false, inflight: 4 },
      { index: 1, endpoint: "http://qwen38flashnext-b:8000", healthy: true, drained: false, inflight: 3 },
    ],
  },
  {
    id: "glm-5.3",
    upstreams: [
      { index: 2, endpoint: "http://glm53-a:30000", healthy: true, drained: false, inflight: 2 },
    ],
  },
]

const MOCK_STATIC_ALIASES: Record<string, string> = {
  "qwen3.8-flash": "qwen3.8-flash-next",
}

let mockManaged: MockManagedEntry[] = [
  {
    alias: "gpt-4o",
    target: "qwen3.8-flash-next",
    mode: "always",
    description: "Legacy OpenAI client compatibility",
    created_at_ms: MOCK_NOW - 14 * MOCK_DAY,
    updated_at_ms: MOCK_NOW - 14 * MOCK_DAY,
  },
  {
    alias: "glm-5.3",
    target: "qwen3.8-flash-next",
    mode: "on_outage",
    description: "Automatic failover if GLM-5.3 replica restarts",
    created_at_ms: MOCK_NOW - 3 * MOCK_DAY,
    updated_at_ms: MOCK_NOW - 3 * MOCK_DAY,
  },
]

function mockCanonicalIds(): Set<string> {
  return new Set(MOCK_MODELS_BASE.map((m) => m.id))
}

function mockIsHealthy(id: string): boolean {
  const model = MOCK_MODELS_BASE.find((m) => m.id === id)
  return model ? model.upstreams.some((u) => u.healthy && !u.drained) : false
}

function mockResolve(requested: string): string | null {
  let current = requested
  let rewrote = false
  for (let hop = 0; hop < 16; hop += 1) {
    const managed = mockManaged.find((e) => e.alias === current)
    if (managed) {
      const active = managed.mode === "always" || !mockIsHealthy(current)
      if (active) {
        current = managed.target
        rewrote = true
        continue
      }
      break
    }
    const staticTarget = MOCK_STATIC_ALIASES[current]
    if (staticTarget) {
      current = staticTarget
      rewrote = true
      continue
    }
    break
  }
  return rewrote ? current : null
}

function mockWouldCycle(alias: string, target: string): boolean {
  const seen = new Set<string>([alias])
  let cursor: string | undefined = target
  while (cursor) {
    if (seen.has(cursor)) return true
    seen.add(cursor)
    const managed = mockManaged.find((e) => e.alias === cursor)
    cursor = managed ? managed.target : MOCK_STATIC_ALIASES[cursor]
  }
  return false
}

function mockBuildAliases(): AliasView[] {
  const canonical = mockCanonicalIds()
  const views: AliasView[] = []
  for (const [alias, target] of Object.entries(MOCK_STATIC_ALIASES)) {
    views.push({
      alias,
      target,
      effective_target: mockResolve(alias) ?? target,
      mode: "always",
      source: "static",
      description: "",
      active: true,
      overrides_model: canonical.has(alias),
      created_at_ms: null,
      updated_at_ms: null,
    })
  }
  for (const entry of mockManaged) {
    const active = entry.mode === "always" || !mockIsHealthy(entry.alias)
    views.push({
      alias: entry.alias,
      target: entry.target,
      effective_target: active ? (mockResolve(entry.alias) ?? entry.target) : entry.target,
      mode: entry.mode,
      source: "managed",
      description: entry.description,
      active,
      overrides_model: canonical.has(entry.alias),
      created_at_ms: entry.created_at_ms,
      updated_at_ms: entry.updated_at_ms,
    })
  }
  return views.sort((a, b) => a.alias.localeCompare(b.alias))
}

function mockOverview(): ModelsOverviewResponse {
  const models: ServedModelView[] = MOCK_MODELS_BASE.map((base) => {
    const healthy = base.upstreams.filter((u) => u.healthy && !u.drained).length
    const drained = base.upstreams.filter((u) => u.drained).length
    const inflight = base.upstreams.reduce((sum, u) => sum + u.inflight, 0)
    const status: ModelStatus =
      healthy === 0 ? "unavailable" : healthy < base.upstreams.length ? "degraded" : "serving"
    const managed = mockManaged.find((e) => e.alias === base.id)
    const activeRedirect =
      managed && (managed.mode === "always" || healthy === 0)
        ? { target: mockResolve(base.id) ?? managed.target, mode: managed.mode }
        : null
    return {
      id: base.id,
      replicas: base.upstreams.length,
      healthy_replicas: healthy,
      drained_replicas: drained,
      inflight,
      status,
      upstreams: base.upstreams.map((u) => ({ ...u })),
      active_redirect: activeRedirect,
    }
  })
  return {
    multi_model: true,
    persisted: true,
    can_manage: true,
    models,
    aliases: mockBuildAliases(),
  }
}

export async function fetchModelsOverview(): Promise<ModelsOverviewResponse> {
  if (isMockMode()) return mockOverview()
  return request<ModelsOverviewResponse>("/api/models")
}

export async function createModelAlias(input: AliasCreate): Promise<AliasView> {
  if (isMockMode()) {
    const alias = input.alias.trim()
    const target = input.target.trim()
    const canonical = mockCanonicalIds()
    if (!alias) throw new Error("alias must be non-empty")
    if (!canonical.has(target)) throw new Error(`target model '${target}' is not a configured served model`)
    if (alias === target) throw new Error("alias and target model must be different")
    if (input.mode === "on_outage" && !canonical.has(alias)) {
      throw new Error(`on_outage fallback requires '${alias}' to be a configured served model`)
    }
    if (alias in MOCK_STATIC_ALIASES) {
      throw new Error(`'${alias}' is statically configured via RJ_MODEL_ALIASES`)
    }
    if (mockManaged.some((e) => e.alias === alias)) {
      throw new Error(`alias '${alias}' already exists`)
    }
    if (mockWouldCycle(alias, target)) {
      throw new Error(`routing '${alias}' to '${target}' would create a cycle`)
    }
    const now = Date.now()
    mockManaged = [
      ...mockManaged,
      {
        alias,
        target,
        mode: input.mode,
        description: (input.description ?? "").trim(),
        created_at_ms: now,
        updated_at_ms: now,
      },
    ]
    return mockBuildAliases().find((v) => v.alias === alias)!
  }
  const result = await request<{ alias: AliasView }>("/api/models/aliases", {
    method: "POST",
    body: input,
  })
  return result.alias
}

export async function updateModelAlias(alias: string, patch: AliasPatch): Promise<AliasView> {
  if (isMockMode()) {
    const existing = mockManaged.find((e) => e.alias === alias)
    if (!existing) throw new Error("alias not found")
    const target = (patch.target ?? existing.target).trim()
    const mode = patch.mode ?? existing.mode
    const canonical = mockCanonicalIds()
    if (!canonical.has(target)) throw new Error(`target model '${target}' is not a configured served model`)
    if (alias === target) throw new Error("alias and target model must be different")
    if (mode === "on_outage" && !canonical.has(alias)) {
      throw new Error(`on_outage fallback requires '${alias}' to be a configured served model`)
    }
    if (mockWouldCycle(alias, target)) {
      throw new Error(`routing '${alias}' to '${target}' would create a cycle`)
    }
    mockManaged = mockManaged.map((e) =>
      e.alias === alias
        ? {
            ...e,
            target,
            mode,
            description: patch.description !== undefined ? patch.description.trim() : e.description,
            updated_at_ms: Date.now(),
          }
        : e,
    )
    return mockBuildAliases().find((v) => v.alias === alias)!
  }
  const result = await request<{ alias: AliasView }>(
    `/api/models/aliases/${encodeAliasPath(alias)}`,
    { method: "PATCH", body: patch },
  )
  return result.alias
}

export async function deleteModelAlias(alias: string): Promise<void> {
  if (isMockMode()) {
    mockManaged = mockManaged.filter((e) => e.alias !== alias)
    return
  }
  await request<void>(`/api/models/aliases/${encodeAliasPath(alias)}`, {
    method: "DELETE",
  })
}
