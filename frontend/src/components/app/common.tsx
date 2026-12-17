/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState, type ComponentProps, type ReactNode } from "react"
import { cn } from "@/lib/utils"
import { BUSY, VERDICT } from "@/lib/store"

const TONE: Record<string, string> = {
  pass: "bg-emerald-500/12 text-emerald-600 dark:text-emerald-400",
  pass_with_warnings: "bg-amber-500/14 text-amber-600 dark:text-amber-400",
  reject: "bg-red-500/12 text-red-600 dark:text-red-400",
  busy: "bg-primary/12 text-primary animate-pulse",
  none: "bg-muted text-muted-foreground",
}
export function Pill({ tone = "none", children, className }: { tone?: string; children: ReactNode; className?: string }) {
  return <span className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[0.85rem] font-medium whitespace-nowrap", TONE[tone] || TONE.none, className)}>{children}</span>
}
export function VerdictPill({ guard }: { guard: any }) {
  return guard ? <Pill tone={guard.verdict}>{VERDICT[guard.verdict] || guard.verdict}</Pill> : <Pill>–</Pill>
}
export function StagePill({ f }: { f: any }) {
  if (BUSY.includes(f.stage)) return <Pill tone="busy">{f.stage_text}</Pill>
  if (f.stage === "error") return <Pill tone="reject">오류</Pill>
  const v = f.stage === "confirmed" ? null : f.proposed_verdict || f.verdict
  return <Pill tone={v || "none"}>{f.stage_text}</Pill>
}

export function NativeSelect({ className, ...p }: ComponentProps<"select">) {
  return <select {...p} className={cn("h-9 rounded-lg border border-input bg-background px-2 text-[0.95rem] outline-none transition-colors hover:bg-accent focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/40 dark:bg-input/30", className)} />
}
/** Number input. Clicking selects the whole existing value so a new number can be typed right away, and the value does not come back when everything is deleted. */
export function NumInput({ value, onCommit, ...p }: { value: number; onCommit: (v: number) => void } & Omit<ComponentProps<"input">, "value" | "onChange">) {
  const [draft, setDraft] = useState<string | null>(null)
  return <input type="number" {...p} value={draft ?? String(value)}
    onFocus={(e) => { setDraft(String(value)); e.target.select() }}
    onChange={(e) => { setDraft(e.target.value); const n = parseFloat(e.target.value); if (Number.isFinite(n)) onCommit(n) }}
    onBlur={() => setDraft(null)}
    onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur() }} />
}
export function Field({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return <label className={cn("flex items-center gap-1.5 text-[0.85rem] text-muted-foreground", className)}><span>{label}</span>{children}</label>
}
export function Check({ label, className, ...p }: { label: ReactNode } & ComponentProps<"input">) {
  return <label className={cn("flex cursor-pointer items-center gap-2 text-[0.95rem]", className)}><input type="checkbox" {...p} className="size-3.5 accent-primary" />{label}</label>
}
export function Note({ tone = "warn", children }: { tone?: "warn" | "bad" | "ok" | "info"; children: ReactNode }) {
  const c = { warn: "bg-amber-500/10 text-amber-700 dark:text-amber-200", bad: "bg-red-500/10 text-red-700 dark:text-red-200", ok: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-200", info: "bg-muted text-muted-foreground" }[tone]
  return <div className={cn("my-1.5 rounded-lg px-3 py-2 text-sm leading-relaxed", c)}>{children}</div>
}
export function Reasons({ guard, warnings = true }: { guard: any; warnings?: boolean }) {
  if (!guard || (!guard.reasons.length && !(warnings && guard.warnings.length))) return null
  return <ul className="my-2 list-disc space-y-0.5 pl-5 text-sm">
    {guard.reasons.map((x: string, i: number) => <li key={"r" + i} className="text-red-600 dark:text-red-400">{x}</li>)}
    {warnings && guard.warnings.map((x: string, i: number) => <li key={"w" + i} className="text-amber-600 dark:text-amber-400">{x}</li>)}
  </ul>
}
