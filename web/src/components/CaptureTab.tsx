import { useCallback, useEffect, useMemo, useState } from "react"
import { Check, Pause, Play, RefreshCw, RotateCcw, Save, ShieldCheck } from "lucide-react"
import { StatTile } from "@/components/StatTile"
import { Meter } from "@/components/Meter"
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
import { UnauthorizedError } from "@/lib/accounting"
import {
  fetchCaptureStatus,
  updateCaptureConfig,
  type CaptureStatusResponse,
  type RuntimeCaptureConfig,
} from "@/lib/capture"
import { fmtBytes, fmtCount } from "@/lib/format"
import { cn } from "@/lib/utils"

const MIB = 1024 * 1024
const GIB = 1024 * MIB
const POLL_MS = 3000

type BudgetUnit = "MiB" | "GiB"

interface DraftConfig {
  models: string[]
  principals: string[]
  sampleRate: string
  budgetAmount: string
  budgetUnit: BudgetUnit
}

function toDraft(config: RuntimeCaptureConfig): DraftConfig {
  const useGib = config.max_bytes_per_day >= GIB && config.max_bytes_per_day % MIB === 0
  const unit: BudgetUnit = useGib ? "GiB" : "MiB"
  const divisor = unit === "GiB" ? GIB : MIB
  const raw = config.max_bytes_per_day / divisor
  const formatted = Number.isInteger(raw) ? String(raw) : raw.toFixed(2).replace(/\.?0+$/, "")
  return {
    models: [...config.models].sort(),
    principals: [...config.principals].sort(),
    sampleRate: String(config.sample_rate),
    budgetAmount: formatted,
    budgetUnit: unit,
  }
}

function setsEqual(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false
  const sa = [...a].sort()
  const sb = [...b].sort()
  return sa.every((v, i) => v === sb[i])
}

function parseDraft(
  draft: DraftConfig,
  enabled: boolean,
): { ok: true; value: RuntimeCaptureConfig } | { ok: false; error: string } {
  const sampleRate = Number(draft.sampleRate.trim())
  if (!Number.isFinite(sampleRate) || sampleRate < 0 || sampleRate > 1) {
    return { ok: false, error: "Sample rate must be between 0.0 and 1.0." }
  }
  const amount = Number(draft.budgetAmount.trim())
  if (!Number.isFinite(amount) || amount <= 0) {
    return { ok: false, error: "Daily budget must be greater than 0." }
  }
  const multiplier = draft.budgetUnit === "GiB" ? GIB : MIB
  const maxBytesPerDay = Math.round(amount * multiplier)
  if (!Number.isSafeInteger(maxBytesPerDay) || maxBytesPerDay <= 0) {
    return { ok: false, error: "Daily budget is out of valid range." }
  }
  return {
    ok: true,
    value: {
      enabled,
      models: [...draft.models].sort(),
      principals: [...draft.principals].sort(),
      sample_rate: sampleRate,
      max_bytes_per_day: maxBytesPerDay,
    },
  }
}

function BreakdownCard({
  title,
  description,
  emptyText,
  rows,
}: {
  title: string
  description: string
  emptyText: string
  rows: Array<{ key: string; label: string; sublabel?: string; count: number }>
}) {
  const total = rows.reduce((sum, row) => sum + row.count, 0)
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>
        {rows.length === 0 ? (
          <div className="text-muted-foreground py-3 text-xs">{emptyText}</div>
        ) : (
          <div className="flex flex-col gap-2">
            {rows.map((row) => {
              const pct = total > 0 ? (row.count / total) * 100 : 0
              return (
                <div
                  key={row.key}
                  className="rounded-md border border-border/70 px-2.5 py-2"
                >
                  <div className="flex items-baseline justify-between gap-3 text-xs">
                    <div className="min-w-0">
                      <span className="truncate font-medium" title={row.label}>
                        {row.label}
                      </span>
                      {row.sublabel ? (
                        <span className="text-faint-foreground ml-1.5 font-mono text-[10px]">
                          {row.sublabel}
                        </span>
                      ) : null}
                    </div>
                    <span className="shrink-0 font-mono tabular-nums">
                      {fmtCount(row.count)}
                      <span className="text-faint-foreground ml-1.5 text-[10px]">
                        ({pct.toFixed(0)}%)
                      </span>
                    </span>
                  </div>
                  <div className="bg-muted mt-1.5 h-1.5 w-full overflow-hidden rounded-full">
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${pct}%`, background: "var(--chart-1)" }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

export function CaptureTab({ onUnauthorized }: { onUnauthorized: () => void }) {
  const [status, setStatus] = useState<CaptureStatusResponse | null>(null)
  const [draft, setDraft] = useState<DraftConfig | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [toggling, setToggling] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(null)

  const load = useCallback(
    async (syncDraft: boolean) => {
      try {
        const next = await fetchCaptureStatus()
        setStatus(next)
        setError(null)
        if (syncDraft) {
          setDraft(toDraft(next.config))
        }
      } catch (err) {
        if (err instanceof UnauthorizedError) {
          onUnauthorized()
          return
        }
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [onUnauthorized],
  )

  useEffect(() => {
    void load(true)
  }, [load])

  useEffect(() => {
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void load(false)
      }
    }, POLL_MS)
    return () => window.clearInterval(id)
  }, [load])

  const dirty = useMemo(() => {
    if (!status || !draft) return false
    const parsed = parseDraft(draft, status.config.enabled)
    if (!parsed.ok) return true
    return (
      !setsEqual(parsed.value.models, status.config.models) ||
      !setsEqual(parsed.value.principals, status.config.principals) ||
      Math.abs(parsed.value.sample_rate - status.config.sample_rate) > 1e-9 ||
      parsed.value.max_bytes_per_day !== status.config.max_bytes_per_day
    )
  }, [status, draft])

  const principalNames = useMemo(() => {
    const map = new Map<string, { name: string; kind: string }>()
    for (const p of status?.available_principals ?? []) {
      map.set(p.key, { name: p.name, kind: p.kind })
    }
    return map
  }, [status])

  const modelRows = useMemo(() => {
    if (!status) return []
    return Object.entries(status.stats.by_model)
      .map(([model, count]) => ({ key: model, label: model, count }))
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
  }, [status])

  const principalRows = useMemo(() => {
    if (!status) return []
    return Object.entries(status.stats.by_principal)
      .map(([key, count]) => {
        const info = principalNames.get(key)
        return {
          key,
          label: info?.name ?? key,
          sublabel: info && info.name !== key ? key : undefined,
          count,
        }
      })
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
  }, [status, principalNames])

  async function onToggleEnabled() {
    if (!status || !status.configured || !status.writable) return
    setToggling(true)
    setFeedback(null)
    try {
      const updated = await updateCaptureConfig({
        ...status.config,
        enabled: !status.config.enabled,
      })
      setStatus(updated)
      setFeedback({
        kind: "ok",
        text: updated.config.enabled
          ? "Traffic capture started."
          : "Traffic capture paused.",
      })
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        onUnauthorized()
        return
      }
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setToggling(false)
    }
  }

  async function onSave() {
    if (!status || !draft || !status.configured || !status.writable) return
    const parsed = parseDraft(draft, status.config.enabled)
    if (!parsed.ok) {
      setFeedback({ kind: "err", text: parsed.error })
      return
    }
    setSaving(true)
    setFeedback(null)
    try {
      const updated = await updateCaptureConfig(parsed.value)
      setStatus(updated)
      setDraft(toDraft(updated.config))
      setFeedback({ kind: "ok", text: "Capture settings saved to capture-config.json." })
    } catch (err) {
      if (err instanceof UnauthorizedError) {
        onUnauthorized()
        return
      }
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setSaving(false)
    }
  }

  function toggleItem(list: string[], item: string): string[] {
    return list.includes(item) ? list.filter((x) => x !== item) : [...list, item].sort()
  }

  if (loading && !status) {
    return (
      <div className="flex flex-col gap-3">
        <Skeleton className="h-20 w-full rounded-lg" />
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} className="h-20 w-full rounded-lg" />
          ))}
        </div>
      </div>
    )
  }

  if (error && !status) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Traffic Capture</CardTitle>
          <CardDescription>Unable to reach /api/capture — {error}</CardDescription>
        </CardHeader>
        <CardContent>
          <Button variant="outline" onClick={() => void load(true)}>
            <RefreshCw /> Retry
          </Button>
        </CardContent>
      </Card>
    )
  }

  if (!status || !draft) return null

  const isCapturing = status.configured && status.config.enabled && status.config.sample_rate > 0
  const stateLabel = !status.configured
    ? "Unconfigured"
    : isCapturing
      ? "Capturing"
      : "Paused"

  const budgetPct =
    status.config.max_bytes_per_day > 0
      ? Math.min(100, (status.stats.bytes_today / status.config.max_bytes_per_day) * 100)
      : 0

  const dropEntries = [
    ["daily budget", status.stats.dropped_total.daily_budget_exceeded],
    ["queue full", status.stats.dropped_total.queue_full],
    ["too large", status.stats.dropped_total.request_too_large],
    ["invalid json", status.stats.dropped_total.invalid_json],
    ["i/o error", status.stats.dropped_total.io_error],
  ] as const
  const activeDrops = dropEntries.filter(([, n]) => n > 0)
  const dropDetail =
    activeDrops.length > 0
      ? activeDrops.map(([label, n]) => `${label}: ${n}`).join(" · ")
      : "no records dropped"

  const editable = status.configured && status.writable

  return (
    <div className="flex flex-col gap-3">
      {/* Header / live toggle card */}
      <Card>
        <CardContent className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5">
          <div className="flex min-w-0 flex-col gap-1">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-medium leading-none">Automated Traffic Capture</h2>
              <Badge
                variant={status.configured ? "default" : "outline"}
                className={cn(
                  isCapturing && "bg-[color-mix(in_srgb,var(--status-good)_16%,transparent)] text-[var(--status-good)]",
                  status.configured &&
                    !isCapturing &&
                    "bg-[color-mix(in_srgb,var(--status-warning)_16%,transparent)] text-[var(--status-warning)]",
                )}
              >
                <span
                  className="size-1.5 rounded-full"
                  style={{
                    background: !status.configured
                      ? "var(--muted-foreground)"
                      : isCapturing
                        ? "var(--status-good)"
                        : "var(--status-warning)",
                  }}
                />
                {stateLabel}
              </Badge>
            </div>
            <p className="text-muted-foreground truncate text-xs">
              {status.configured ? (
                <>
                  Directory{" "}
                  <span className="text-foreground font-mono">{status.capture_dir}</span>
                  {status.stats.current_file ? (
                    <>
                      {" "}
                      · active file{" "}
                      <span className="text-foreground font-mono">
                        {status.stats.current_file}
                      </span>
                    </>
                  ) : null}
                </>
              ) : (
                "Set RJ_CAPTURE_DIR on ramjet to enable secret-redacted JSONL capture."
              )}
            </p>
          </div>

          <div className="flex items-center gap-2">
            {status.configured ? (
              <Button
                variant={status.config.enabled ? "outline" : "default"}
                disabled={!editable || toggling}
                onClick={() => void onToggleEnabled()}
              >
                {status.config.enabled ? <Pause /> : <Play />}
                {toggling
                  ? "Updating…"
                  : status.config.enabled
                    ? "Stop Capture"
                    : "Start Capture"}
              </Button>
            ) : null}
          </div>
        </CardContent>
      </Card>

      {feedback ? (
        <div
          className={cn(
            "flex items-center justify-between gap-2 rounded-md border px-3 py-2 text-xs",
            feedback.kind === "ok"
              ? "border-[color-mix(in_srgb,var(--status-good)_40%,transparent)] bg-[color-mix(in_srgb,var(--status-good)_10%,transparent)] text-foreground"
              : "border-[color-mix(in_srgb,var(--status-critical)_40%,transparent)] bg-[color-mix(in_srgb,var(--status-critical)_10%,transparent)] text-foreground",
          )}
        >
          <span>{feedback.text}</span>
          <button
            type="button"
            className="text-muted-foreground hover:text-foreground text-[11px]"
            onClick={() => setFeedback(null)}
          >
            Dismiss
          </button>
        </div>
      ) : null}

      {/* Stat tiles */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile
          label="Captured requests"
          value={fmtCount(status.stats.written_total)}
          detail={status.stats.current_file ?? "awaiting first write"}
        />
        <StatTile
          label="Written today"
          value={fmtBytes(status.stats.bytes_today)}
          detail={`of ${fmtBytes(status.config.max_bytes_per_day)} · ${fmtBytes(status.stats.bytes_total)} session`}
        />
        <StatTile
          label="Secrets redacted"
          value={fmtCount(status.stats.redactions_total)}
          detail="PEM, Bearer, JWT, API keys"
        />
        <StatTile
          label="Dropped requests"
          value={fmtCount(status.stats.dropped_total.total)}
          detail={dropDetail}
        />
      </div>

      {/* Daily budget meter */}
      <Card>
        <CardContent className="px-4 py-3.5">
          <Meter
            label="Daily capture storage budget (UTC)"
            pct={budgetPct}
            detail={`${fmtBytes(status.stats.bytes_today)} / ${fmtBytes(status.config.max_bytes_per_day)}`}
          />
          {activeDrops.length > 0 ? (
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
              <span className="text-muted-foreground text-[11px]">Drops by reason:</span>
              {activeDrops.map(([label, n]) => (
                <Badge key={label} variant="outline" className="font-mono text-[10px]">
                  {label}: {fmtCount(n)}
                </Badge>
              ))}
            </div>
          ) : null}
        </CardContent>
      </Card>

      {/* Interactive Filter & Budget Editor */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <CardTitle>Capture Filters &amp; Budget</CardTitle>
              <CardDescription>
                Changes persist atomically to <code className="font-mono">capture-config.json</code>{" "}
                (mode 0600) and apply immediately without restarting ramjet.
              </CardDescription>
            </div>
            {!status.writable && status.configured ? (
              <Badge variant="outline">
                <ShieldCheck className="size-3" /> Read-only (set RJ_UI_AUTH_TOKEN to edit)
              </Badge>
            ) : null}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {/* Models filter */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium">
                Models{" "}
                <span className="text-muted-foreground font-normal">
                  ({draft.models.length === 0 ? "all models" : `${draft.models.length} selected`})
                </span>
              </span>
              {draft.models.length > 0 ? (
                <button
                  type="button"
                  disabled={!editable}
                  onClick={() => setDraft({ ...draft, models: [] })}
                  className="text-muted-foreground hover:text-foreground text-[11px] disabled:opacity-50"
                >
                  Capture all models
                </button>
              ) : null}
            </div>
            {status.available_models.length === 0 ? (
              <div className="text-muted-foreground text-xs">
                No configured upstream models discovered yet (capturing all models).
              </div>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {status.available_models.map((model) => {
                  const selected = draft.models.includes(model)
                  return (
                    <button
                      key={model}
                      type="button"
                      disabled={!editable}
                      onClick={() =>
                        setDraft({ ...draft, models: toggleItem(draft.models, model) })
                      }
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-mono transition-colors disabled:opacity-50",
                        selected
                          ? "border-primary bg-[color-mix(in_srgb,var(--primary)_14%,transparent)] text-foreground"
                          : "border-border text-muted-foreground hover:border-foreground/30 hover:text-foreground",
                      )}
                    >
                      {selected ? <Check className="size-3 text-primary" /> : null}
                      {model}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {/* Principals filter */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium">
                API Keys / Principals{" "}
                <span className="text-muted-foreground font-normal">
                  (
                  {draft.principals.length === 0
                    ? "all principals"
                    : `${draft.principals.length} selected`}
                  )
                </span>
              </span>
              {draft.principals.length > 0 ? (
                <button
                  type="button"
                  disabled={!editable}
                  onClick={() => setDraft({ ...draft, principals: [] })}
                  className="text-muted-foreground hover:text-foreground text-[11px] disabled:opacity-50"
                >
                  Capture all principals
                </button>
              ) : null}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {status.available_principals.map((principal) => {
                const selected = draft.principals.includes(principal.key)
                return (
                  <button
                    key={principal.key}
                    type="button"
                    disabled={!editable}
                    onClick={() =>
                      setDraft({
                        ...draft,
                        principals: toggleItem(draft.principals, principal.key),
                      })
                    }
                    className={cn(
                      "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors disabled:opacity-50",
                      selected
                        ? "border-primary bg-[color-mix(in_srgb,var(--primary)_14%,transparent)] text-foreground"
                        : "border-border text-muted-foreground hover:border-foreground/30 hover:text-foreground",
                    )}
                  >
                    {selected ? <Check className="size-3 text-primary" /> : null}
                    <span className="font-medium">{principal.name}</span>
                    {principal.name !== principal.key ? (
                      <span className="text-faint-foreground font-mono text-[10px]">
                        {principal.key}
                      </span>
                    ) : null}
                  </button>
                )
              })}
            </div>
          </div>

          {/* Sample rate + Daily max budget */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium">
                Sample rate{" "}
                <span className="text-muted-foreground font-normal">(0.0 – 1.0)</span>
              </span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  disabled={!editable}
                  value={draft.sampleRate}
                  onChange={(e) => setDraft({ ...draft, sampleRate: e.target.value })}
                  className="bg-background border-border focus:border-primary h-7 w-28 rounded-md border px-2 font-mono text-xs outline-none disabled:opacity-50"
                />
                <div className="flex items-center gap-1">
                  {[1, 0.5, 0.25, 0.1].map((preset) => (
                    <Button
                      key={preset}
                      type="button"
                      variant="outline"
                      disabled={!editable}
                      onClick={() => setDraft({ ...draft, sampleRate: String(preset) })}
                      className="h-7 px-2 font-mono text-[11px]"
                    >
                      {Math.round(preset * 100)}%
                    </Button>
                  ))}
                </div>
              </div>
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="text-xs font-medium">Daily max size</span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={1}
                  step="any"
                  disabled={!editable}
                  value={draft.budgetAmount}
                  onChange={(e) => setDraft({ ...draft, budgetAmount: e.target.value })}
                  className="bg-background border-border focus:border-primary h-7 w-28 rounded-md border px-2 font-mono text-xs outline-none disabled:opacity-50"
                />
                <div className="border-border bg-muted inline-flex rounded-md border p-0.5">
                  {(["MiB", "GiB"] as const).map((unit) => (
                    <button
                      key={unit}
                      type="button"
                      disabled={!editable}
                      onClick={() => setDraft({ ...draft, budgetUnit: unit })}
                      className={cn(
                        "rounded px-2 py-0.5 text-[11px] font-medium transition-colors disabled:opacity-50",
                        draft.budgetUnit === unit
                          ? "bg-card text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground",
                      )}
                    >
                      {unit}
                    </button>
                  ))}
                </div>
              </div>
            </label>
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-border pt-3">
            <Button
              type="button"
              variant="ghost"
              disabled={!editable || !dirty || saving}
              onClick={() => {
                setDraft(toDraft(status.config))
                setFeedback(null)
              }}
            >
              <RotateCcw /> Reset
            </Button>
            <Button
              type="button"
              disabled={!editable || !dirty || saving}
              onClick={() => void onSave()}
            >
              <Save /> {saving ? "Saving…" : "Save Changes"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Breakdown tables */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <BreakdownCard
          title="Captured by Model"
          description="Completed requests written this session by canonical model ID"
          emptyText="No requests captured yet."
          rows={modelRows}
        />
        <BreakdownCard
          title="Captured by API Key / Principal"
          description="Completed requests written this session by authenticated principal"
          emptyText="No requests captured yet."
          rows={principalRows}
        />
      </div>
    </div>
  )
}
