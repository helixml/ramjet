import { useEffect, useRef, useState } from "react"
import { cn } from "@/lib/utils"

export interface TabDef {
  id: string
  label: string
}

/** Splits `#tab/rest` into the tab id and an optional sub-route. */
function parseHash(): { tab: string; sub: string } {
  const hash = window.location.hash.slice(1)
  const slash = hash.indexOf("/")
  if (slash < 0) return { tab: hash, sub: "" }
  let sub = hash.slice(slash + 1)
  try {
    sub = decodeURIComponent(sub)
  } catch {
    // Keep the raw text for a malformed escape.
  }
  return { tab: hash.slice(0, slash), sub }
}

/**
 * Underline tabs, synced to the URL hash so a refresh keeps the view. A tab
 * may carry a sub-route (`#management/tokens`, `#tokens/<id>`), which plain
 * links can set; the browser's back button then walks those like any other
 * navigation.
 */
export function useTabs(
  tabs: TabDef[],
  fallback: string,
  resolve?: (tab: string, sub: string) => { active: string; sub: string } | null,
) {
  const match = (tab: string, sub: string): { active: string; sub: string } | null => {
    const resolved = resolve?.(tab, sub)
    if (resolved && tabs.some((candidate) => candidate.id === resolved.active)) {
      return resolved
    }
    if (tabs.some((candidate) => candidate.id === tab)) {
      return { active: tab, sub }
    }
    return null
  }
  const [state, setState] = useState<{ active: string; sub: string }>(() => {
    const { tab, sub } = parseHash()
    return match(tab, sub) ?? { active: fallback, sub: "" }
  })
  useEffect(() => {
    const onHashChange = () => {
      const { tab, sub } = parseHash()
      const resolved = match(tab, sub)
      if (resolved) setState(resolved)
      else if (tab === "") setState({ active: fallback, sub: "" })
    }
    window.addEventListener("hashchange", onHashChange)
    return () => window.removeEventListener("hashchange", onHashChange)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const select = (id: string, sub = "") => {
    setState({ active: id, sub })
    const hash =
      id === fallback && !sub ? "#" : sub ? `#${id}/${encodeURIComponent(sub)}` : `#${id}`
    history.replaceState(null, "", hash)
  }
  return { active: state.active, sub: state.sub, select }
}

export function TabBar({
  tabs,
  active,
  onSelect,
}: {
  tabs: TabDef[]
  active: string
  onSelect: (id: string) => void
}) {
  const activeRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    activeRef.current?.scrollIntoView({ inline: "nearest", block: "nearest" })
  }, [active])
  return (
    <div
      role="tablist"
      className="flex items-center gap-1 overflow-x-auto border-b border-border"
    >
      {tabs.map((tab) => (
        <button
          key={tab.id}
          ref={tab.id === active ? activeRef : undefined}
          role="tab"
          aria-selected={tab.id === active}
          onClick={() => onSelect(tab.id)}
          className={cn(
            "-mb-px shrink-0 rounded-t-md border-b-2 px-3 py-1.5 text-xs font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50",
            tab.id === active
              ? "border-foreground text-foreground"
              : "text-muted-foreground border-transparent hover:text-foreground",
          )}
        >
          {tab.label}
        </button>
      ))}
    </div>
  )
}
