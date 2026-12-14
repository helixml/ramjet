import { useState } from "react"
import { ChartArea, Table2 } from "lucide-react"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { TimeChart, type SeriesDef } from "@/components/TimeChart"
import { fmtClockFull, fmtCount, fmtNum } from "@/lib/format"
import { fmtTierShare, type CacheTierSummary } from "@/lib/cacheTiers"
import { windowLabel } from "@/lib/rolling"

type Row = { t: number } & Record<string, number | null>

const ALL_TIER_SERIES: SeriesDef[] = [
  { key: "cache_l1", label: "L1 GPU", color: "var(--chart-1)" },
  { key: "cache_l2", label: "L2 Host", color: "var(--chart-2)" },
  { key: "cache_l3", label: "L3 NVMe", color: "var(--chart-3)" },
]

const HICACHE_TIER_SERIES: SeriesDef[] = [
  { key: "cache_l2", label: "L2 Host", color: "var(--chart-2)" },
  { key: "cache_l3", label: "L3 NVMe", color: "var(--chart-3)" },
]

export interface CacheTiersCardProps {
  data: Row[]
  rangeSeconds: number
  summary: CacheTierSummary
  loading?: boolean
  height?: number
}

function TierTable({ data, series }: { data: Row[]; series: SeriesDef[] }) {
  const rows = [...data].reverse()
  return (
    <div className="max-h-[180px] overflow-y-auto rounded-md border border-border">
      <table className="w-full font-mono text-[11px] tabular-nums">
        <thead className="bg-muted/60 sticky top-0">
          <tr>
            <th className="text-faint-foreground px-2 py-1 text-left font-medium">
              time
            </th>
            {series.map((def) => (
              <th
                key={def.key}
                className="text-faint-foreground px-2 py-1 text-right font-medium"
              >
                {def.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.t} className="border-t border-border/60">
              <td className="text-muted-foreground px-2 py-0.5">
                {fmtClockFull(row.t)}
              </td>
              {series.map((def) => {
                const value = row[def.key]
                return (
                  <td key={def.key} className="px-2 py-0.5 text-right">
                    {typeof value === "number" ? fmtNum(value) : "—"}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function CacheTiersCard({
  data,
  rangeSeconds,
  summary,
  loading = false,
  height = 180,
}: CacheTiersCardProps) {
  const [table, setTable] = useState(false)
  const [hicacheOnly, setHicacheOnly] = useState(false)

  const series = hicacheOnly ? HICACHE_TIER_SERIES : ALL_TIER_SERIES
  const hasData = data.some((row) =>
    series.some((def) => typeof row[def.key] === "number"),
  )
  const rangeLabel = windowLabel(rangeSeconds * 1000)

  const tiers = [
    {
      id: "l1",
      label: "L1 GPU",
      color: "var(--chart-1)",
      tokens: summary.l1Tokens,
      sharePct: summary.l1SharePct,
    },
    {
      id: "l2",
      label: "L2 Host",
      color: "var(--chart-2)",
      tokens: summary.l2Tokens,
      sharePct: summary.l2SharePct,
    },
    {
      id: "l3",
      label: "L3 NVMe",
      color: "var(--chart-3)",
      tokens: summary.l3Tokens,
      sharePct: summary.l3SharePct,
    },
  ]

  return (
    <Card aria-busy={loading || undefined}>
      <CardHeader className="flex-row items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <CardTitle>Cache hits by tier</CardTitle>
          {loading ? (
            <Skeleton className="h-3 w-48" />
          ) : (
            <CardDescription>
              {hicacheOnly
                ? `${rangeLabel} totals · L2 host DRAM + L3 NVMe zoomed (tok/s)`
                : `${rangeLabel} totals · prefix-cache hits across L1 GPU, L2 host DRAM, and L3 NVMe (tok/s)`}
            </CardDescription>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <Button
            variant={hicacheOnly ? "outline" : "ghost"}
            size="default"
            className="px-2 text-[11px]"
            aria-pressed={hicacheOnly}
            onClick={() => setHicacheOnly((current) => !current)}
            disabled={loading}
            title="Toggle L2 Host + L3 NVMe zoom so smaller tiers are not dwarfed by L1"
          >
            L2 + L3
          </Button>
          <Button
            variant="ghost"
            size="icon"
            aria-label={table ? "Show chart" : "Show table"}
            onClick={() => setTable((current) => !current)}
            disabled={loading}
          >
            {table ? <ChartArea /> : <Table2 />}
          </Button>
        </div>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {loading ? (
          <Skeleton className="h-[220px] w-full rounded-md" />
        ) : (
          <>
            <div className="flex flex-col gap-1.5">
              <div className="grid grid-cols-3 gap-2">
                {tiers.map((tier) => (
                  <div
                    key={tier.id}
                    className="rounded-md border border-border/70 px-2.5 py-1.5"
                  >
                    <div className="text-muted-foreground flex items-center gap-1.5 text-[11px]">
                      <span
                        aria-hidden
                        className="size-2 shrink-0 rounded-full"
                        style={{ background: tier.color }}
                      />
                      <span className="truncate">{tier.label}</span>
                    </div>
                    <div className="mt-0.5 flex items-baseline justify-between gap-1.5 font-mono tabular-nums">
                      <span className="text-sm font-medium">
                        {fmtCount(Math.round(tier.tokens))}
                      </span>
                      <span className="text-faint-foreground text-[11px]">
                        {fmtTierShare(tier.sharePct, tier.tokens)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
              {summary.totalTokens > 0 ? (
                <div
                  className="bg-muted flex h-1.5 w-full overflow-hidden rounded-full"
                  role="img"
                  aria-label={`Cache hit split: L1 GPU ${fmtTierShare(summary.l1SharePct, summary.l1Tokens)}, L2 Host ${fmtTierShare(summary.l2SharePct, summary.l2Tokens)}, L3 NVMe ${fmtTierShare(summary.l3SharePct, summary.l3Tokens)}`}
                >
                  {tiers.map((tier) =>
                    tier.tokens > 0 && tier.sharePct != null ? (
                      <div
                        key={tier.id}
                        className="h-full min-w-[3px]"
                        style={{
                          width: `${tier.sharePct}%`,
                          background: tier.color,
                        }}
                      />
                    ) : null,
                  )}
                </div>
              ) : null}
              {summary.diskWriteGbPerHour != null || summary.prefillSharePct != null ? (
                <div className="text-muted-foreground flex flex-wrap items-center justify-between gap-2 pt-0.5 font-mono text-[11px] tabular-nums">
                  {summary.diskWriteGbPerHour != null ? (
                    <span title="Host disk write burn (NVMe KV pools are endurance-bounded in TB written)">
                      NVMe write:{" "}
                      <span className="text-foreground font-medium">
                        {summary.diskWriteGbPerHour.toFixed(1)} GB/hr
                      </span>
                      {summary.diskWriteTbPerDay != null
                        ? ` (${summary.diskWriteTbPerDay.toFixed(2)} TB/d)`
                        : ""}
                    </span>
                  ) : null}
                  {summary.prefillSharePct != null ? (
                    <span title="Little's Law prefill time-sharing fraction p; theoretical PD disaggregation interactivity gain is 1/(1-p)">
                      Prefill share:{" "}
                      <span className="text-foreground font-medium">
                        {summary.prefillSharePct.toFixed(0)}%
                      </span>
                      {summary.pdDisaggGain != null
                        ? ` · PD disagg ${summary.pdDisaggGain.toFixed(2)}×`
                        : ""}
                    </span>
                  ) : null}
                </div>
              ) : null}
            </div>

            {hasData ? (
              table ? (
                <TierTable data={data} series={series} />
              ) : (
                <TimeChart
                  data={data}
                  series={series}
                  rangeSeconds={rangeSeconds}
                  format={(v) => fmtNum(v)}
                  stacked
                  height={height}
                />
              )
            ) : (
              <div
                className="text-faint-foreground flex items-center justify-center text-xs"
                style={{ height }}
              >
                no data in this window
              </div>
            )}
          </>
        )}
      </CardContent>
    </Card>
  )
}
