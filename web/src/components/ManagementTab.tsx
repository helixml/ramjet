import { useMemo, useState } from "react"
import {
  AlertTriangle,
  ArrowRight,
  ChevronRight,
  Cpu,
  GitBranch,
  KeyRound,
  Lock,
  Pencil,
  Plus,
  Server,
  ShieldAlert,
  Trash2,
} from "lucide-react"
import { BucketChart } from "@/components/BucketChart"
import { Modal, Segmented, inputClass } from "@/components/Controls"
import { TokensTab } from "@/components/TokensTab"
import {
  DEFAULT_RANGE,
  METRICS,
  PCT_TICKS,
  RangeControls,
  buildView,
  ms,
  pct,
  rangeMsOf,
  windowFor,
} from "@/components/UsageParts"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { usePoll } from "@/hooks/usePoll"
import {
  UnauthorizedError,
  fetchUsageMeta,
  fetchUsageSeries,
  listTokens,
  localTzOffsetMin,
  tokenStatusOf,
  type Granularity,
  type SeriesResponse,
  type StatsTotal,
} from "@/lib/accounting"
import type { ServingTopologyEngine } from "@/lib/api"
import { fmtCount, fmtMs, fmtNum, fmtPct } from "@/lib/format"
import {
  createModelAlias,
  deleteModelAlias,
  fetchModelsOverview,
  updateModelAlias,
  type AliasMode,
  type AliasView,
  type ModelStatus,
  type ModelsOverviewResponse,
  type ServedModelView,
} from "@/lib/models"
import { seriesFor, type Metric } from "@/lib/usage"

export type ManagementSection = "all" | "models" | "usage" | "tokens"

type UsageMetricKey = "tokens" | "requests" | "cacheHit" | "ttftP90"

const DAY = 86_400_000

const MODEL_STATUS_STYLE: Record<ModelStatus, { color: string; label: string }> = {
  serving: { color: "var(--status-good)", label: "serving" },
  degraded: { color: "var(--status-warning)", label: "degraded" },
  unavailable: { color: "var(--status-critical)", label: "unavailable" },
}

type AliasDialogState =
  | { kind: "create"; prefillSource?: string; prefillIntent?: CreateIntent }
  | { kind: "edit"; alias: AliasView }
  | { kind: "delete"; alias: AliasView }
  | null

type CreateIntent = "legacy" | "outage" | "redirect"

export function ManagementTab({
  section,
  onSectionChange,
  topology,
  onOpenUsageModel,
  onUnauthorized,
}: {
  section: ManagementSection
  onSectionChange: (next: ManagementSection) => void
  topology: ServingTopologyEngine[]
  onOpenUsageModel: (model: string) => void
  onUnauthorized: () => void
}) {
  const models = usePoll(fetchModelsOverview, "models-overview", 15_000, onUnauthorized)
  const tokensList = usePoll(listTokens, "mgmt-tokens-summary", 30_000, onUnauthorized)
  const tz = useMemo(() => localTzOffsetMin(), [])
  const usage24h = usePoll(
    () =>
      fetchUsageSeries({
        granularity: "hour",
        ...windowFor("hour", DAY, tz),
        group_by: "model",
        tz_offset_min: tz,
      }),
    "mgmt-model-usage-24h",
    60_000,
    onUnauthorized,
  )

  const [dialog, setDialog] = useState<AliasDialogState>(null)

  const overview = models.data
  const servedModels = useMemo(() => overview?.models ?? [], [overview])
  const aliases = useMemo(() => overview?.aliases ?? [], [overview])
  const usageByModel24h = useMemo(
    () => new Map((usage24h.data?.totals ?? []).map((row) => [row.key, row])),
    [usage24h.data],
  )
  const topologyByModel = useMemo(() => {
    const map = new Map<string, ServingTopologyEngine[]>()
    for (const engine of topology) {
      if (!engine.model) continue
      const existing = map.get(engine.model) ?? []
      existing.push(engine)
      map.set(engine.model, existing)
    }
    return map
  }, [topology])

  // KPI strip computations
  const kpi = useMemo(() => {
    const healthyModels = servedModels.filter((m) => m.status === "serving").length
    const totalReplicas = servedModels.reduce((sum, m) => sum + m.replicas, 0)
    const healthyReplicas = servedModels.reduce((sum, m) => sum + m.healthy_replicas, 0)
    const inflight = servedModels.reduce((sum, m) => sum + m.inflight, 0)

    const activeRules = aliases.filter((a) => a.active).length
    const standbyRules = aliases.length - activeRules

    const overall = usage24h.data?.overall
    const tokens24 = overall ? overall.prompt_tokens + overall.completion_tokens : null
    const reqs24 = overall ? overall.requests : null
    const hit24 =
      overall?.cache_hit_ratio != null ? overall.cache_hit_ratio * 100 : null

    const tokenRows = tokensList.data?.tokens ?? []
    const now = Date.now()
    let activeKeys = 0
    let expiredKeys = 0
    let revokedKeys = 0
    for (const t of tokenRows) {
      const s = tokenStatusOf(t, now)
      if (s === "active") activeKeys += 1
      else if (s === "expired") expiredKeys += 1
      else revokedKeys += 1
    }
    return {
      healthyModels,
      totalModels: servedModels.length,
      totalReplicas,
      healthyReplicas,
      inflight,
      totalRules: aliases.length,
      activeRules,
      standbyRules,
      tokens24,
      reqs24,
      hit24,
      tokensEnabled: tokensList.data?.enabled ?? null,
      totalKeys: tokenRows.length,
      activeKeys,
      expiredKeys,
      revokedKeys,
    }
  }, [servedModels, aliases, usage24h.data, tokensList.data])

  const showModels = section === "all" || section === "models"
  const showUsage = section === "all" || section === "usage"
  const showTokens = section === "all" || section === "tokens"

  return (
    <div className="flex flex-col gap-4">
      {/* Control strip: section focus + live persistence note */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented<ManagementSection>
          label="Management section"
          value={section}
          onChange={onSectionChange}
          options={[
            { value: "all", label: "All" },
            { value: "models", label: "Models & routing" },
            { value: "usage", label: "Model usage" },
            { value: "tokens", label: "API keys" },
          ]}
        />
        <div className="text-faint-foreground flex items-center gap-2 text-[11px]">
          {overview && !overview.persisted ? (
            <span style={{ color: "var(--status-warning)" }}>
              in-memory aliases (set RJ_API_STATE_DIR to persist)
            </span>
          ) : null}
          {models.error && !models.missing ? (
            <span style={{ color: "var(--status-critical)" }}>⚠ {models.error}</span>
          ) : null}
        </div>
      </div>

      {/* Compact 4-tile control-plane summary */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <SummaryCard
          label="Served models"
          value={
            models.loading && overview == null
              ? null
              : `${kpi.healthyModels} / ${kpi.totalModels}`
          }
          detail={
            overview == null
              ? undefined
              : `${kpi.healthyReplicas}/${kpi.totalReplicas} replicas · ${fmtNum(kpi.inflight)} in flight`
          }
          onClick={() => onSectionChange("models")}
        />
        <SummaryCard
          label="Routing rules"
          value={models.loading && overview == null ? null : fmtNum(kpi.totalRules)}
          detail={
            overview == null
              ? undefined
              : kpi.totalRules === 0
                ? "no aliases or fallbacks"
                : `${kpi.activeRules} active · ${kpi.standbyRules} standby`
          }
          onClick={() => onSectionChange("models")}
        />
        <SummaryCard
          label="Model tokens (24h)"
          value={usage24h.loading && usage24h.data == null ? null : fmtCount(kpi.tokens24)}
          detail={
            kpi.reqs24 == null
              ? undefined
              : `${fmtCount(kpi.reqs24)} reqs${kpi.hit24 != null ? ` · ${fmtPct(kpi.hit24)} cache hit` : ""}`
          }
          onClick={() => onSectionChange("usage")}
        />
        <SummaryCard
          label="API keys"
          value={
            tokensList.loading && tokensList.data == null
              ? null
              : kpi.tokensEnabled === false
                ? "off"
                : `${kpi.activeKeys} active`
          }
          detail={
            tokensList.data == null
              ? undefined
              : kpi.tokensEnabled === false
                ? "RJ_API_TOKENS_MODE=off"
                : `${kpi.totalKeys} total · ${kpi.expiredKeys} expired · ${kpi.revokedKeys} revoked`
          }
          onClick={() => onSectionChange("tokens")}
        />
      </div>

      {/* 1 & 2: Served models + Managed aliases & fallbacks */}
      {showModels ? (
        <div className="flex flex-col gap-3">
          <ServedModelsCard
            overview={overview}
            loading={models.loading && overview == null}
            missing={models.missing}
            usageByModel={usageByModel24h}
            topologyByModel={topologyByModel}
            onAddFallback={(modelId) =>
              setDialog({
                kind: "create",
                prefillSource: modelId,
                prefillIntent: "outage",
              })
            }
            onEditRule={(alias) => setDialog({ kind: "edit", alias })}
            onOpenUsage={onOpenUsageModel}
          />
          <AliasesCard
            overview={overview}
            loading={models.loading && overview == null}
            missing={models.missing}
            onCreate={() => setDialog({ kind: "create", prefillIntent: "legacy" })}
            onEdit={(alias) => setDialog({ kind: "edit", alias })}
            onDelete={(alias) => setDialog({ kind: "delete", alias })}
          />
        </div>
      ) : null}

      {/* 3: Usage by model over time */}
      {showUsage ? (
        <ModelUsageSection
          tz={tz}
          onOpenUsageModel={onOpenUsageModel}
          onUnauthorized={onUnauthorized}
        />
      ) : null}

      {/* 4: API keys (moved from #tokens) */}
      {showTokens ? <TokensTab onUnauthorized={onUnauthorized} pageSize={15} /> : null}

      {/* Alias create / edit / delete dialogs */}
      {dialog?.kind === "create" ? (
        <AliasFormDialog
          mode="create"
          servedModels={servedModels}
          initialSource={dialog.prefillSource}
          initialIntent={dialog.prefillIntent ?? "legacy"}
          onClose={() => setDialog(null)}
          onUnauthorized={onUnauthorized}
          onSaved={() => {
            setDialog(null)
            models.refresh()
          }}
        />
      ) : null}
      {dialog?.kind === "edit" ? (
        <AliasFormDialog
          mode="edit"
          servedModels={servedModels}
          existing={dialog.alias}
          onClose={() => setDialog(null)}
          onUnauthorized={onUnauthorized}
          onSaved={() => {
            setDialog(null)
            models.refresh()
          }}
        />
      ) : null}
      {dialog?.kind === "delete" ? (
        <DeleteAliasDialog
          alias={dialog.alias}
          onClose={() => setDialog(null)}
          onUnauthorized={onUnauthorized}
          onDeleted={() => {
            setDialog(null)
            models.refresh()
          }}
        />
      ) : null}
    </div>
  )
}

function SummaryCard({
  label,
  value,
  detail,
  onClick,
}: {
  label: string
  value: string | null
  detail?: string
  onClick: () => void
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="bg-card border-border hover:border-foreground/25 flex flex-col gap-1 rounded-xl border px-3.5 py-3 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
    >
      <span className="text-muted-foreground text-[11px] font-medium">{label}</span>
      {value == null ? (
        <Skeleton className="mt-0.5 h-6 w-20" />
      ) : (
        <span className="text-lg font-semibold tracking-tight tabular-nums">{value}</span>
      )}
      {detail ? (
        <span className="text-muted-foreground text-[11px] leading-snug tabular-nums">{detail}</span>
      ) : (
        <span className="text-[11px]">&nbsp;</span>
      )}
    </button>
  )
}

function ModelStatusBadge({ status }: { status: ModelStatus }) {
  const style = MODEL_STATUS_STYLE[status]
  return (
    <Badge variant="outline" className="whitespace-nowrap">
      <span aria-hidden className="size-1.5 rounded-full" style={{ background: style.color }} />
      {style.label}
    </Badge>
  )
}

function ServedModelsCard({
  overview,
  loading,
  missing,
  usageByModel,
  topologyByModel,
  onAddFallback,
  onEditRule,
  onOpenUsage,
}: {
  overview: ModelsOverviewResponse | null
  loading: boolean
  missing: boolean
  usageByModel: Map<string, StatsTotal>
  topologyByModel: Map<string, ServingTopologyEngine[]>
  onAddFallback: (modelId: string) => void
  onEditRule: (alias: AliasView) => void
  onOpenUsage: (modelId: string) => void
}) {
  const models = overview?.models ?? []
  const aliases = overview?.aliases ?? []
  const canManage = Boolean(overview?.can_manage && overview?.multi_model && models.length >= 2)

  return (
    <Card>
      <CardHeader className="flex-row flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <CardTitle>Served models</CardTitle>
          <CardDescription>
            Models configured on this load balancer, live replica readiness, GPU ownership, and 24h traffic.
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {loading ? (
          <div className="flex flex-col gap-2">
            <Skeleton className="h-12 w-full" />
            <Skeleton className="h-12 w-full" />
          </div>
        ) : missing ? (
          <div className="text-muted-foreground rounded-lg border border-dashed border-border py-6 text-center text-xs">
            Model management API (<code>/api/models</code>) is not enabled on this load balancer build.
          </div>
        ) : !overview?.multi_model || models.length === 0 ? (
          <div className="text-muted-foreground flex flex-col items-center gap-1.5 rounded-lg border border-dashed border-border py-6 text-center text-xs">
            <Server className="text-faint-foreground size-5" />
            <span>Single-model deployment — configure <code>RJ_UPSTREAM_MODELS</code> to manage per-model routing and fallbacks.</span>
          </div>
        ) : (
          <>
            {/* Desktop table */}
            <div className="hidden overflow-x-auto md:block">
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr className="text-muted-foreground border-b border-border text-left text-[11px]">
                    <th className="py-2 pr-3 font-medium">Model</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-3 py-2 font-medium">Replicas</th>
                    <th className="px-3 py-2 font-medium">GPUs</th>
                    <th className="px-3 py-2 text-right font-medium">24h tokens</th>
                    <th className="px-3 py-2 text-right font-medium">24h reqs</th>
                    <th className="px-3 py-2 font-medium">Routing</th>
                    <th className="py-2 pl-3 text-right font-medium">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {models.map((model) => {
                    const stats = usageByModel.get(model.id)
                    const totalTokens = stats ? stats.prompt_tokens + stats.completion_tokens : null
                    const engines = topologyByModel.get(model.id) ?? []
                    const gpuSet = engines.flatMap((e) => e.gpus)
                    const tp = engines[0]?.tensor_parallel_size
                    const ownRule = aliases.find(
                      (a) => a.alias === model.id && a.source === "managed",
                    )
                    const incomingAliases = aliases.filter(
                      (a) => a.target === model.id && a.alias !== model.id && !a.overrides_model,
                    ).length
                    const fallbackFor = aliases
                      .filter(
                        (a) => a.target === model.id && a.alias !== model.id && a.overrides_model,
                      )
                      .map((a) => a.alias)

                    return (
                      <tr key={model.id} className="hover:bg-muted/35 transition-colors">
                        <td className="py-2.5 pr-3">
                          <button
                            type="button"
                            onClick={() => onOpenUsage(model.id)}
                            className="group hover:text-primary inline-flex items-center gap-1 font-mono text-xs font-medium transition-colors"
                            title="Open Usage tab filtered to this model"
                          >
                            <span>{model.id}</span>
                            <ChevronRight className="text-faint-foreground group-hover:text-primary size-3 transition-colors" />
                          </button>
                        </td>
                        <td className="px-3 py-2.5">
                          <ModelStatusBadge status={model.status} />
                        </td>
                        <td className="px-3 py-2.5 tabular-nums">
                          <span className="font-medium">
                            {model.healthy_replicas}/{model.replicas}
                          </span>
                          {model.inflight > 0 ? (
                            <span className="text-muted-foreground ml-1.5 text-[11px]">
                              · {model.inflight} in flight
                            </span>
                          ) : null}
                        </td>
                        <td className="text-muted-foreground px-3 py-2.5 text-[11px] tabular-nums">
                          {gpuSet.length > 0 ? (
                            <span className="inline-flex items-center gap-1">
                              <Cpu className="size-3" />
                              {tp ? `TP${tp} · ` : ""}
                              {gpuSet.join(",")}
                            </span>
                          ) : (
                            <span className="text-faint-foreground">Not reported</span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                          {totalTokens != null ? fmtCount(totalTokens) : <span className="text-faint-foreground">0</span>}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                          {stats ? fmtCount(stats.requests) : <span className="text-faint-foreground">0</span>}
                        </td>
                        <td className="px-3 py-2.5">
                          <ModelRoutingCell
                            model={model}
                            ownRule={ownRule}
                            incomingAliases={incomingAliases}
                            fallbackFor={fallbackFor}
                          />
                        </td>
                        <td className="py-2.5 pl-3 text-right">
                          {canManage ? (
                            ownRule ? (
                              <Button
                                variant="outline"
                                className="px-2 text-[11px]"
                                onClick={() => onEditRule(ownRule)}
                              >
                                <Pencil className="size-3" /> Edit rule
                              </Button>
                            ) : (
                              <Button
                                variant="outline"
                                className="px-2 text-[11px]"
                                onClick={() => onAddFallback(model.id)}
                              >
                                <GitBranch className="size-3" /> Add fallback
                              </Button>
                            )
                          ) : (
                            <span className="text-faint-foreground text-[11px]">—</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile stacked cards (zero horizontal overflow at 390px) */}
            <div className="flex flex-col gap-2 md:hidden">
              {models.map((model) => {
                const stats = usageByModel.get(model.id)
                const totalTokens = stats ? stats.prompt_tokens + stats.completion_tokens : 0
                const engines = topologyByModel.get(model.id) ?? []
                const gpuSet = engines.flatMap((e) => e.gpus)
                const tp = engines[0]?.tensor_parallel_size
                const ownRule = aliases.find(
                  (a) => a.alias === model.id && a.source === "managed",
                )
                const incomingAliases = aliases.filter(
                  (a) => a.target === model.id && a.alias !== model.id && !a.overrides_model,
                ).length
                const fallbackFor = aliases
                  .filter(
                    (a) => a.target === model.id && a.alias !== model.id && a.overrides_model,
                  )
                  .map((a) => a.alias)
                return (
                  <div
                    key={model.id}
                    className="flex flex-col gap-2 rounded-lg border border-border p-3"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => onOpenUsage(model.id)}
                        className="inline-flex min-w-0 items-center gap-1 truncate font-mono text-xs font-semibold"
                      >
                        <span className="truncate">{model.id}</span>
                        <ChevronRight className="text-faint-foreground size-3 shrink-0" />
                      </button>
                      <ModelStatusBadge status={model.status} />
                    </div>
                    <div className="text-muted-foreground flex flex-wrap gap-x-3 gap-y-1 text-[11px] tabular-nums">
                      <span>
                        {model.healthy_replicas}/{model.replicas} replicas
                        {model.inflight > 0 ? ` · ${model.inflight} in flight` : ""}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Cpu className="size-3" />
                        {gpuSet.length > 0
                          ? `${tp ? `TP${tp} · ` : ""}${gpuSet.join(",")}`
                          : "GPUs not reported"}
                      </span>
                    </div>
                    <div className="text-muted-foreground flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums">
                      <span>{fmtCount(totalTokens)} tok (24h)</span>
                      <span>{fmtCount(stats?.requests ?? 0)} reqs</span>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
                      <ModelRoutingCell
                        model={model}
                        ownRule={ownRule}
                        incomingAliases={incomingAliases}
                        fallbackFor={fallbackFor}
                      />
                      {canManage ? (
                        ownRule ? (
                          <Button
                            variant="outline"
                            className="px-2 text-[11px]"
                            onClick={() => onEditRule(ownRule)}
                          >
                            Edit rule
                          </Button>
                        ) : (
                          <Button
                            variant="outline"
                            className="px-2 text-[11px]"
                            onClick={() => onAddFallback(model.id)}
                          >
                            Add fallback
                          </Button>
                        )
                      ) : null}
                    </div>
                  </div>
                )
              })}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  )
}

function ModelRoutingCell({
  model,
  ownRule,
  incomingAliases,
  fallbackFor,
}: {
  model: ServedModelView
  ownRule?: AliasView
  incomingAliases: number
  fallbackFor: string[]
}) {
  if (model.active_redirect) {
    return (
      <Badge
        variant="outline"
        className="max-w-full gap-1 border-amber-500/40 text-amber-600 dark:text-amber-400"
      >
        <span className="font-medium">
          {model.active_redirect.mode === "on_outage" ? "Failover active" : "Redirected"}
        </span>
        <ArrowRight className="size-3 shrink-0" />
        <span className="truncate font-mono">{model.active_redirect.target}</span>
      </Badge>
    )
  }
  if (ownRule) {
    return (
      <span className="inline-flex flex-wrap items-center gap-1.5 text-[11px]">
        <Badge variant="outline" className="text-[10px]">
          <span
            aria-hidden
            className="size-1.5 rounded-full"
            style={{ background: "var(--muted-foreground)" }}
          />
          standby
        </Badge>
        <span className="text-muted-foreground">
          on outage → <span className="font-mono text-foreground">{ownRule.target}</span>
        </span>
      </span>
    )
  }
  const parts: string[] = []
  if (incomingAliases > 0) {
    parts.push(`${incomingAliases} ${incomingAliases === 1 ? "alias" : "aliases"}`)
  }
  if (fallbackFor.length > 0) {
    parts.push(
      fallbackFor.length === 1
        ? `fallback target for ${fallbackFor[0]}`
        : `fallback target for ${fallbackFor.length} models`,
    )
  }
  if (parts.length > 0) {
    return <span className="text-muted-foreground text-[11px]">{parts.join(" · ")}</span>
  }
  return <span className="text-faint-foreground text-[11px]">direct</span>
}

function AliasesCard({
  overview,
  loading,
  missing,
  onCreate,
  onEdit,
  onDelete,
}: {
  overview: ModelsOverviewResponse | null
  loading: boolean
  missing: boolean
  onCreate: () => void
  onEdit: (alias: AliasView) => void
  onDelete: (alias: AliasView) => void
}) {
  const aliases = overview?.aliases ?? []
  const canManage = Boolean(overview?.can_manage && overview?.multi_model)

  return (
    <Card>
      <CardHeader className="flex-row flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <CardTitle>Model aliases &amp; routing fallbacks</CardTitle>
          <CardDescription>
            Map legacy model IDs to served models, or arm automatic outage fallbacks so clients stay online when a model goes down.
          </CardDescription>
        </div>
        {canManage ? (
          <Button onClick={onCreate}>
            <Plus /> Add rule
          </Button>
        ) : null}
      </CardHeader>
      <CardContent>
        {loading ? (
          <div className="flex flex-col gap-2">
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
          </div>
        ) : missing ? (
          <div className="text-muted-foreground py-4 text-xs">
            Unavailable on this load balancer build.
          </div>
        ) : aliases.length === 0 ? (
          <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed border-border py-8 text-center">
            <GitBranch className="text-faint-foreground size-5" />
            <div className="text-muted-foreground max-w-md text-xs">
              No model aliases or outage fallbacks configured yet. Add one to serve a legacy model ID or automatically fail over during an outage.
            </div>
          </div>
        ) : (
          <>
            {/* Desktop table */}
            <div className="hidden overflow-x-auto md:block">
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr className="text-muted-foreground border-b border-border text-left text-[11px]">
                    <th className="py-2 pr-3 font-medium">Requested model</th>
                    <th className="px-3 py-2 font-medium">Target model</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium">State</th>
                    <th className="px-3 py-2 font-medium">Note</th>
                    <th className="py-2 pl-3 text-right font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {aliases.map((rule) => (
                    <tr key={rule.alias} className="hover:bg-muted/35 transition-colors">
                      <td className="py-2.5 pr-3 font-mono font-medium">{rule.alias}</td>
                      <td className="px-3 py-2.5">
                        <span className="inline-flex items-center gap-1.5 font-mono">
                          <ArrowRight className="text-muted-foreground size-3 shrink-0" />
                          {rule.target}
                        </span>
                        {rule.effective_target !== rule.target ? (
                          <span className="text-muted-foreground ml-1.5 font-mono text-[11px]">
                            (currently ⇒ {rule.effective_target})
                          </span>
                        ) : null}
                      </td>
                      <td className="px-3 py-2.5">
                        <RuleTypeBadge rule={rule} />
                      </td>
                      <td className="px-3 py-2.5">
                        <RuleStateBadge rule={rule} />
                      </td>
                      <td className="text-muted-foreground max-w-[240px] truncate px-3 py-2.5 text-[11px]" title={rule.description || undefined}>
                        {rule.description || (
                          rule.source === "static" ? (
                            <span className="text-faint-foreground">RJ_MODEL_ALIASES</span>
                          ) : (
                            <span className="text-faint-foreground">—</span>
                          )
                        )}
                      </td>
                      <td className="py-2.5 pl-3 text-right">
                        {rule.source === "static" ? (
                          <span
                            className="text-faint-foreground inline-flex items-center gap-1 text-[11px]"
                            title="Configured via RJ_MODEL_ALIASES environment variable"
                          >
                            <Lock className="size-3" /> config
                          </span>
                        ) : canManage ? (
                          <div className="inline-flex items-center gap-1">
                            <Button
                              variant="ghost"
                              size="icon"
                              aria-label={`Edit ${rule.alias}`}
                              title={`Edit ${rule.alias}`}
                              onClick={() => onEdit(rule)}
                            >
                              <Pencil className="size-3.5" />
                            </Button>
                            <Button
                              variant="ghost"
                              size="icon"
                              aria-label={`Delete ${rule.alias}`}
                              title={`Delete ${rule.alias}`}
                              className="hover:text-red-600 dark:hover:text-red-400"
                              onClick={() => onDelete(rule)}
                            >
                              <Trash2 className="size-3.5" />
                            </Button>
                          </div>
                        ) : (
                          <span className="text-faint-foreground text-[11px]">read-only</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Mobile stacked cards */}
            <div className="flex flex-col gap-2 md:hidden">
              {aliases.map((rule) => (
                <div
                  key={rule.alias}
                  className="flex flex-col gap-2 rounded-lg border border-border p-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs font-semibold">{rule.alias}</div>
                      <div className="text-muted-foreground mt-0.5 flex items-center gap-1 font-mono text-[11px]">
                        <ArrowRight className="size-3 shrink-0" />
                        <span className="truncate">{rule.target}</span>
                      </div>
                    </div>
                    <RuleStateBadge rule={rule} />
                  </div>
                  {rule.description ? (
                    <div className="text-muted-foreground text-[11px]">{rule.description}</div>
                  ) : null}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
                    <RuleTypeBadge rule={rule} />
                    {rule.source === "static" ? (
                      <span className="text-faint-foreground inline-flex items-center gap-1 text-[11px]">
                        <Lock className="size-3" /> config
                      </span>
                    ) : canManage ? (
                      <div className="flex items-center gap-1">
                        <Button
                          variant="ghost"
                          className="px-2 text-[11px]"
                          onClick={() => onEdit(rule)}
                        >
                          Edit
                        </Button>
                        <Button
                          variant="ghost"
                          className="px-2 text-[11px]"
                          onClick={() => onDelete(rule)}
                        >
                          Delete
                        </Button>
                      </div>
                    ) : null}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  )
}

function RuleTypeBadge({ rule }: { rule: AliasView }) {
  const label =
    rule.mode === "on_outage"
      ? "outage fallback"
      : rule.overrides_model
        ? "manual redirect"
        : "legacy alias"
  return <span className="text-muted-foreground text-[11px] whitespace-nowrap">{label}</span>
}

function RuleStateBadge({ rule }: { rule: AliasView }) {
  return (
    <Badge variant="outline" className="whitespace-nowrap">
      <span
        aria-hidden
        className="size-1.5 rounded-full"
        style={{
          background: rule.active ? "var(--status-good)" : "var(--muted-foreground)",
        }}
      />
      {rule.active ? "active" : "standby"}
    </Badge>
  )
}

function AliasFormDialog({
  mode,
  servedModels,
  existing,
  initialSource,
  initialIntent = "legacy",
  onClose,
  onUnauthorized,
  onSaved,
}: {
  mode: "create" | "edit"
  servedModels: ServedModelView[]
  existing?: AliasView
  initialSource?: string
  initialIntent?: CreateIntent
  onClose: () => void
  onUnauthorized: () => void
  onSaved: () => void
}) {
  const modelIds = useMemo(() => servedModels.map((m) => m.id), [servedModels])
  const [intent, setIntent] = useState<CreateIntent>(() => {
    if (existing) {
      if (existing.mode === "on_outage") return "outage"
      return existing.overrides_model ? "redirect" : "legacy"
    }
    return initialIntent
  })
  const [alias, setAlias] = useState(
    existing?.alias ?? initialSource ?? (initialIntent === "legacy" ? "" : (modelIds[0] ?? "")),
  )
  const [target, setTarget] = useState(() => {
    if (existing) return existing.target
    const src = initialSource ?? (initialIntent === "legacy" ? "" : modelIds[0])
    return modelIds.find((id) => id !== src) ?? modelIds[0] ?? ""
  })
  const [description, setDescription] = useState(existing?.description ?? "")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const aliasMode: AliasMode = intent === "outage" ? "on_outage" : "always"
  const isModelSource = intent === "outage" || intent === "redirect"

  const targetOptions = useMemo(
    () =>
      modelIds
        .filter((id) => id !== alias.trim())
        .map((id) => ({ value: id, label: id })),
    [modelIds, alias],
  )

  const handleIntentChange = (next: CreateIntent) => {
    setIntent(next)
    setError(null)
    if (next === "legacy") {
      if (modelIds.includes(alias)) setAlias("")
    } else {
      const nextSource = modelIds.includes(alias) ? alias : (modelIds[0] ?? "")
      setAlias(nextSource)
      if (target === nextSource || !target) {
        setTarget(modelIds.find((id) => id !== nextSource) ?? "")
      }
    }
  }

  const handleSourceModelChange = (nextSource: string) => {
    setAlias(nextSource)
    if (target === nextSource) {
      setTarget(modelIds.find((id) => id !== nextSource) ?? "")
    }
  }

  const submit = async () => {
    const trimmedAlias = alias.trim()
    const trimmedTarget = target.trim()
    if (!trimmedAlias) {
      setError("Enter a source model name.")
      return
    }
    if (!trimmedTarget) {
      setError("Select a target model.")
      return
    }
    setBusy(true)
    setError(null)
    try {
      if (mode === "create") {
        await createModelAlias({
          alias: trimmedAlias,
          target: trimmedTarget,
          mode: aliasMode,
          description: description.trim(),
        })
      } else if (existing) {
        await updateModelAlias(existing.alias, {
          target: trimmedTarget,
          mode: aliasMode,
          description: description.trim(),
        })
      }
      onSaved()
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        onUnauthorized()
        return
      }
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const previewText = useMemo(() => {
    const src = alias.trim()
    const dst = target.trim()
    if (!src) {
      return "Enter a model name to preview this rule."
    }
    if (!dst) {
      return "Select a target model to preview this rule."
    }
    if (intent === "outage") {
      return `Requests for ${src} stay on its own replicas while healthy. If all replicas become unavailable, ramjet transparently serves them with ${dst}.`
    }
    if (intent === "redirect") {
      return `All requests for ${src} are immediately rewritten and served by ${dst}, even if ${src} replicas are up.`
    }
    return `Requests for ${src} are rewritten and served by ${dst}, and ${src} is advertised in /v1/models.`
  }, [alias, target, intent])

  const notePlaceholder =
    intent === "legacy"
      ? "e.g. Legacy OpenAI client compatibility"
      : intent === "outage"
        ? "e.g. Automatic failover during GPU maintenance"
        : "e.g. Temporary redirect while investigating latency"

  const intentHelp =
    intent === "legacy"
      ? "Always serves this model name with the target model and advertises it in /v1/models."
      : intent === "outage"
        ? "Routes normally while healthy; automatically fails over to the target if all replicas go down."
        : "Immediately sends all traffic for this model to the target until you remove or edit this rule."

  const canSave = !busy && alias.trim().length > 0 && target.trim().length > 0

  return (
    <Modal
      title={mode === "create" ? "Add routing rule" : `Edit rule: ${existing?.alias}`}
      description="Applies immediately to live routing and /v1/models."
      icon={<GitBranch className="size-4" />}
      busy={busy}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" disabled={busy} onClick={onClose}>
            Cancel
          </Button>
          <Button
            disabled={!canSave}
            className="disabled:bg-muted disabled:text-muted-foreground disabled:opacity-100"
            onClick={submit}
          >
            {busy ? "Saving…" : mode === "create" ? "Save rule" : "Update rule"}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-3">
        {mode === "create" ? (
          <div className="flex flex-col gap-1.5">
            <span className="text-[11px] font-medium text-muted-foreground">Rule type</span>
            <div
              role="radiogroup"
              aria-label="Rule type"
              className="bg-muted grid grid-cols-3 gap-0.5 rounded-lg p-0.5"
            >
              {(
                [
                  { value: "legacy", label: "Legacy alias" },
                  { value: "outage", label: "Outage fallback" },
                  { value: "redirect", label: "Manual redirect" },
                ] as const
              ).map((option) => (
                <Button
                  key={option.value}
                  variant="segment"
                  role="radio"
                  aria-checked={option.value === intent}
                  data-active={option.value === intent}
                  className="w-full"
                  onClick={() => handleIntentChange(option.value)}
                >
                  {option.label}
                </Button>
              ))}
            </div>
            <p className="text-muted-foreground text-[11px] leading-relaxed">{intentHelp}</p>
          </div>
        ) : existing?.overrides_model ? (
          <div className="flex flex-col gap-1.5">
            <span className="text-[11px] font-medium text-muted-foreground">Trigger</span>
            <div
              role="radiogroup"
              aria-label="Trigger"
              className="bg-muted grid grid-cols-2 gap-0.5 rounded-lg p-0.5"
            >
              {(
                [
                  { value: "outage", label: "On outage only" },
                  { value: "redirect", label: "Always redirect" },
                ] as const
              ).map((option) => (
                <Button
                  key={option.value}
                  variant="segment"
                  role="radio"
                  aria-checked={option.value === intent}
                  data-active={option.value === intent}
                  className="w-full"
                  onClick={() => handleIntentChange(option.value)}
                >
                  {option.label}
                </Button>
              ))}
            </div>
            <p className="text-muted-foreground text-[11px] leading-relaxed">{intentHelp}</p>
          </div>
        ) : null}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="flex flex-col gap-1 text-[11px] text-muted-foreground">
            <span>{isModelSource ? "Source served model" : "Requested model name"}</span>
            {mode === "edit" ? (
              <input value={alias} disabled className={`${inputClass} font-mono`} />
            ) : isModelSource ? (
              <select
                value={alias}
                onChange={(event) => handleSourceModelChange(event.target.value)}
                className={`${inputClass} font-mono`}
              >
                {modelIds.map((id) => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
              </select>
            ) : (
              <input
                value={alias}
                onChange={(event) => setAlias(event.target.value)}
                placeholder="e.g. gpt-4o or qwen3-coder"
                className={`${inputClass} font-mono`}
              />
            )}
          </label>

          <label className="flex flex-col gap-1 text-[11px] text-muted-foreground">
            <span>Served by (target model)</span>
            <select
              value={target}
              onChange={(event) => setTarget(event.target.value)}
              className={`${inputClass} font-mono`}
            >
              {targetOptions.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="flex flex-col gap-1 text-[11px] text-muted-foreground">
          <span>Note (optional)</span>
          <input
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            placeholder={notePlaceholder}
            className={inputClass}
          />
        </label>

        <div className="rounded-lg border border-border/80 bg-muted/40 px-3 py-2.5 text-[11px] leading-relaxed text-muted-foreground">
          {previewText}
        </div>

        {error ? (
          <div className="flex items-start gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
            <span>{error}</span>
          </div>
        ) : null}
      </div>
    </Modal>
  )
}

function DeleteAliasDialog({
  alias,
  onClose,
  onUnauthorized,
  onDeleted,
}: {
  alias: AliasView
  onClose: () => void
  onUnauthorized: () => void
  onDeleted: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const confirm = async () => {
    setBusy(true)
    setError(null)
    try {
      await deleteModelAlias(alias.alias)
      onDeleted()
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        onUnauthorized()
        return
      }
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal
      title="Remove routing rule?"
      description={
        <>
          <code className="font-mono text-foreground">{alias.alias}</code> will no longer route to{" "}
          <code className="font-mono text-foreground">{alias.target}</code>.
        </>
      }
      icon={<ShieldAlert className="size-4" />}
      busy={busy}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" disabled={busy} onClick={onClose}>
            Cancel
          </Button>
          <Button
            className="bg-red-600 text-white hover:bg-red-700"
            disabled={busy}
            onClick={confirm}
          >
            {busy ? "Removing…" : "Remove rule"}
          </Button>
        </>
      }
    >
      {error ? (
        <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
          {error}
        </div>
      ) : null}
    </Modal>
  )
}

const MODEL_USAGE_METRICS: Record<
  UsageMetricKey,
  {
    label: string
    title: string
    description: string
    metric: Metric
    kind: "bar" | "line"
    format: (value: number) => string
    domain?: [number | "auto", number | "auto"]
    ticks?: number[]
  }
> = {
  tokens: {
    label: "Tokens",
    title: "Tokens by model over time",
    description: "prompt + completion tokens per bucket, stacked by served model",
    metric: METRICS.tokens,
    kind: "bar",
    format: (v) => fmtCount(v),
  },
  requests: {
    label: "Requests",
    title: "Requests by model over time",
    description: "requests per bucket, stacked by served model",
    metric: METRICS.requests,
    kind: "bar",
    format: (v) => fmtCount(v),
  },
  cacheHit: {
    label: "Cache hit",
    title: "Cache hit ratio by model",
    description: "cached ÷ prompt tokens per model; gaps are buckets with no prompts",
    metric: METRICS.cacheHit,
    kind: "line",
    format: pct,
    domain: [0, 100],
    ticks: PCT_TICKS,
  },
  ttftP90: {
    label: "TTFT p90",
    title: "TTFT p90 by model",
    description: "90th percentile time to first token per model",
    metric: METRICS.ttftP90,
    kind: "line",
    format: ms,
  },
}

function ModelUsageSection({
  tz,
  onOpenUsageModel,
  onUnauthorized,
}: {
  tz: number
  onOpenUsageModel: (model: string) => void
  onUnauthorized: () => void
}) {
  const [granularity, setGranularity] = useState<Granularity>("hour")
  const [range, setRange] = useState(DEFAULT_RANGE.hour)
  const [metricKey, setMetricKey] = useState<UsageMetricKey>("tokens")

  const meta = usePoll(fetchUsageMeta, "mgmt-usage-meta", 60_000, onUnauthorized)
  const rangeMs = rangeMsOf(granularity, range)
  const seriesKey = ["mgmt-model-usage", granularity, range].join("|")
  const series = usePoll(
    () =>
      fetchUsageSeries({
        granularity,
        ...windowFor(granularity, rangeMs, tz),
        group_by: "model",
        tz_offset_min: tz,
      }),
    seriesKey,
    granularity === "minute" ? 15_000 : 60_000,
    onUnauthorized,
  )

  const response: SeriesResponse | null = series.data
  const loading = series.loading && response == null
  const shownGranularity = response?.granularity ?? granularity
  const view = useMemo(
    () => (response ? buildView(response, meta.data, tz) : null),
    [response, meta.data, tz],
  )
  const spec = MODEL_USAGE_METRICS[metricKey]
  const chartData = useMemo(() => (view ? view.rows(spec.metric) : []), [view, spec.metric])
  const MODEL_CHART_PALETTE = [
    "var(--chart-1)",
    "var(--chart-4)",
    "var(--chart-7)",
    "var(--chart-3)",
    "var(--chart-2)",
  ]
  const chartSeries = useMemo(() => {
    const groups = view?.groups ?? []
    return seriesFor(groups, spec.metric)
      .filter(
        (def) =>
          spec.metric.kind === "count" ||
          chartData.some((row) => typeof row[def.key] === "number"),
      )
      .map((def, index) => ({
        ...def,
        color: MODEL_CHART_PALETTE[index % MODEL_CHART_PALETTE.length],
      }))
  }, [view, spec.metric, chartData])

  const totals = response?.totals ?? []

  return (
    <Card>
      <CardHeader className="flex-col gap-3 pb-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <CardTitle>Usage by model over time</CardTitle>
            <CardDescription>{spec.description}</CardDescription>
          </div>
          <span className="text-muted-foreground text-[11px]">
            {series.error ? (
              <span style={{ color: "var(--status-critical)" }}>⚠ {series.error}</span>
            ) : (
              `Refreshes every ${granularity === "minute" ? "15 s" : "60 s"}`
            )}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-border/60 pt-2.5">
          <div className="flex items-center gap-1.5">
            <span className="text-muted-foreground text-[11px]">Metric</span>
            <Segmented<UsageMetricKey>
              label="Model usage metric"
              value={metricKey}
              onChange={setMetricKey}
              options={[
                { value: "tokens", label: "Tokens" },
                { value: "requests", label: "Requests" },
                { value: "cacheHit", label: "Cache hit" },
                { value: "ttftP90", label: "TTFT p90" },
              ]}
            />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-muted-foreground text-[11px]">Window</span>
            <RangeControls
              granularity={granularity}
              range={range}
              onGranularity={setGranularity}
              onRange={setRange}
            />
          </div>
        </div>
      </CardHeader>

      <CardContent className="flex flex-col gap-4">
        <BucketChart
          title={spec.title}
          description={`Window: ${range} · ${shownGranularity} buckets`}
          data={chartData}
          series={chartSeries}
          kind={spec.kind}
          granularity={shownGranularity}
          format={spec.format}
          domain={spec.domain}
          ticks={spec.ticks}
          height={230}
          loading={loading}
        />

        {/* Per-model summary breakdown inside the same section card */}
        <div className="flex flex-col gap-2 border-t border-border/60 pt-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <span className="text-xs font-semibold">Per-model totals ({range})</span>
            <span className="text-muted-foreground text-[11px]">
              Select any model to inspect full request logs in Usage
            </span>
          </div>
          {loading ? (
            <Skeleton className="h-20 w-full" />
          ) : totals.length === 0 ? (
            <div className="text-muted-foreground py-6 text-center text-xs">
              No model usage recorded in this window.
            </div>
          ) : (
            <>
              {/* Desktop table */}
              <div className="hidden overflow-x-auto md:block">
                <table className="w-full border-collapse text-xs">
                  <thead>
                    <tr className="text-muted-foreground border-b border-border text-left text-[11px]">
                      <th className="py-2 pr-3 font-medium">Model</th>
                      <th className="px-3 py-2 text-right font-medium">Requests</th>
                      <th className="px-3 py-2 text-right font-medium">Prompt</th>
                      <th className="px-3 py-2 text-right font-medium">Cached</th>
                      <th className="px-3 py-2 text-right font-medium">Generated</th>
                      <th className="px-3 py-2 text-right font-medium">Cache hit</th>
                      <th className="px-3 py-2 text-right font-medium">TTFT p50</th>
                      <th className="px-3 py-2 text-right font-medium">TTFT p90</th>
                      <th className="py-2 pl-3 text-right font-medium">Errors</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/60">
                    {totals.map((row) => {
                      const errors = row.client_errors + row.server_errors
                      const errPct = row.requests > 0 ? (errors / row.requests) * 100 : 0
                      return (
                        <tr
                          key={row.key}
                          onClick={() => onOpenUsageModel(row.key)}
                          className="cursor-pointer hover:bg-muted/35 transition-colors"
                        >
                          <td className="py-2 pr-3">
                            <button
                              type="button"
                              onClick={(event) => {
                                event.stopPropagation()
                                onOpenUsageModel(row.key)
                              }}
                              className="group hover:text-primary inline-flex items-center gap-1 font-mono font-medium transition-colors"
                            >
                              <span>{row.key}</span>
                              <ChevronRight className="text-faint-foreground group-hover:text-primary size-3 transition-colors" />
                            </button>
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtCount(row.requests)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtCount(row.prompt_tokens)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtCount(row.cached_tokens)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtCount(row.completion_tokens)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {row.cache_hit_ratio != null
                              ? fmtPct(row.cache_hit_ratio * 100)
                              : "—"}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtMs(row.ttft_p50_ms)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {fmtMs(row.ttft_p90_ms)}
                          </td>
                          <td className="py-2 pl-3 text-right font-mono tabular-nums">
                            {errors > 0 ? (
                              <span
                                style={
                                  errPct >= 2 ? { color: "var(--status-critical)" } : undefined
                                }
                              >
                                {fmtCount(errors)}{" "}
                                <span className="text-muted-foreground text-[11px]">
                                  ({errPct.toFixed(1)}%)
                                </span>
                              </span>
                            ) : (
                              <span className="text-faint-foreground">0</span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              {/* Mobile stacked cards (zero horizontal clipping at 390px) */}
              <div className="flex flex-col gap-2 md:hidden">
                {totals.map((row) => {
                  const errors = row.client_errors + row.server_errors
                  const errPct = row.requests > 0 ? (errors / row.requests) * 100 : 0
                  return (
                    <button
                      key={row.key}
                      type="button"
                      onClick={() => onOpenUsageModel(row.key)}
                      className="flex flex-col gap-2 rounded-lg border border-border p-3 text-left transition-colors hover:bg-muted/35"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono text-xs font-semibold">{row.key}</span>
                        <ChevronRight className="text-faint-foreground size-3.5 shrink-0" />
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px]">
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">Requests</span>
                          <span className="font-mono tabular-nums">{fmtCount(row.requests)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">Cache hit</span>
                          <span className="font-mono tabular-nums">
                            {row.cache_hit_ratio != null
                              ? fmtPct(row.cache_hit_ratio * 100)
                              : "—"}
                          </span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">Prompt</span>
                          <span className="font-mono tabular-nums">{fmtCount(row.prompt_tokens)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">Generated</span>
                          <span className="font-mono tabular-nums">{fmtCount(row.completion_tokens)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">TTFT p50</span>
                          <span className="font-mono tabular-nums">{fmtMs(row.ttft_p50_ms)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-muted-foreground">TTFT p90</span>
                          <span className="font-mono tabular-nums">{fmtMs(row.ttft_p90_ms)}</span>
                        </div>
                        <div className="col-span-2 flex justify-between gap-2 border-t border-border/50 pt-1">
                          <span className="text-muted-foreground">Errors</span>
                          <span
                            className="font-mono tabular-nums"
                            style={errPct >= 2 ? { color: "var(--status-critical)" } : undefined}
                          >
                            {errors > 0 ? `${fmtCount(errors)} (${errPct.toFixed(1)}%)` : "0"}
                          </span>
                        </div>
                      </div>
                    </button>
                  )
                })}
              </div>
            </>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

export { KeyRound }
