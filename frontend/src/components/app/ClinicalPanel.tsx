// Summary for clinical judgment: one-line verdict, margin bars, allowed dose per fraction, per-channel changes, voxel reference values, reporting metrics
/* eslint-disable @typescript-eslint/no-explicit-any */
import type { ReactNode } from "react"
import { cn } from "@/lib/utils"
import { VERDICT, fmt } from "@/lib/store"
import { Pill } from "./common"

const th = "bg-muted px-2 py-1.5 text-right font-medium text-muted-foreground first:text-left"
const td = "px-2 py-1.5 text-right whitespace-nowrap tabular-nums first:text-left"
const SHORT: Record<string, string> = { D90_Gy: "D90", D98_Gy: "D98", D50_Gy: "D50", D2cm3_Gy: "D2cm³", D01cm3_Gy: "D0.1cm³", point_Gy: "point" }
export const mname = (r: any) => `${r.structure.replace("_", "-")} ${SHORT[r.metric] || r.metric}`
const eqd2 = (d: number, ab: number) => (d * (d + ab)) / (2 + ab)
const TEXT: Record<string, string> = { ok: "text-foreground", warn_aim: "text-amber-600 dark:text-amber-400", reject_limit: "text-red-600 dark:text-red-400" }

const evaluated = (g: any): any[] => (g?.rows || []).filter((r: any) => r.total_eqd2 != null)
/** Margin left to the limit [Gy]. Positive = met. Upper bound (OAR): limit − value; lower bound (target): value − limit */
const margin = (r: any, bound: number | null) => (bound == null ? null : r.kind === "min" ? r.total_eqd2 - bound : bound - r.total_eqd2)

/**
 * Predicted total EQD2 when all dwell times are scaled by the same factor s.
 * Only this plan's physical dose is multiplied by s; EBRT and the completed fractions stay the same.
 */
const scaled = (r: any, s: number) => r.ebrt_eqd2 + r.delivered_eqd2 + r.n_remaining * eqd2(s * r.current_fraction_physical_gy, r.kind === "min" || /CTV|GTV/.test(r.structure) ? 10 : 3)
/** Scale factor s at which the total EQD2 equals bound (bisection) */
function scaleFor(r: any, bound: number) {
  let lo = 0, hi = 5
  for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (scaled(r, m) < bound) lo = m; else hi = m }
  return (lo + hi) / 2
}

// ---------------------------------------------------------------- 1) Verdict summary: one-line recommendation + caution items
const SAFETY_SHORT: Record<string, (n: number) => string> = {
  valid: () => "dwell time 값 이상", total_time: () => "총 시간 변화 큼", channel_time: () => "카테터별 시간 변화 큼", empty_channel: () => "빈 카테터 발생",
  dwell_change: (n) => `급변 위치 ${n}개`, dwell_max: () => "최장 dwell 크게 증가", activated: (n) => `켜지거나 꺼진 위치 ${n}개`, short_dwell: (n) => `짧은 dwell ${n}개`,
}
/** If an OAR D2cm³ is closer to its limit than this value, it is reported as "near limit" [Gy] */
const NEAR_LIMIT_GY = 5
type Flag = { bad?: boolean; text: string }
/**
 * The numbers are in the table and graph below, so only the recommendation and caution items are shown briefly here.
 * plan: cautions outside the dose verdict (time-change safety check, TPS dose verification, registration, overall treatment time, adjustment failure).
 */
export function Headline({ guard, which, plan }: { guard: any; which: string; plan?: { safety?: any; tps?: any; flagged?: string[]; regUnreviewed?: boolean; days?: number | null; ottMax?: number | null; infeasible?: boolean } }) {
  const rows = evaluated(guard)
  if (!guard || !rows.length) return null
  const names = (list: any[]) => list.map((r) => (r.kind === "min" ? mname(r) : r.structure.replace("_", "-"))).join(", ")
  const rej = rows.filter((r) => r.status === "reject_limit"), warn = rows.filter((r) => r.status === "warn_aim")
  const over = (r: any) => r.aim_upper != null && r.total_eqd2 > r.aim_upper
  const tLow = warn.filter((r) => r.kind === "min" && !over(r)), tHigh = warn.filter((r) => r.kind === "min" && over(r)), oHigh = warn.filter((r) => r.kind !== "min")
  const near = rows.filter((r) => r.kind !== "min" && r.limit != null && r.metric === "D2cm3_Gy" && r.status !== "reject_limit" && r.limit - r.total_eqd2 < NEAR_LIMIT_GY)
  const dose: Flag[] = [
    ...(rej.length ? [{ bad: true, text: `limit 위반 · ${names(rej)}` }] : []),
    ...(tLow.length ? [{ text: `표적 aim 미달 · ${names(tLow)}` }] : []),
    ...(tHigh.length ? [{ text: `aim 상한 초과 · ${names(tHigh)}` }] : []),
    ...(oHigh.length ? [{ text: `장기 aim 초과 · ${names(oHigh)}` }] : []),
    ...(near.length ? [{ text: `limit 근접 · ${names(near)}` }] : []),
  ]
  const p = plan || {}
  const plans: Flag[] = [
    ...(p.infeasible ? [{ bad: true, text: "조정 실패 · 선택지 확인" }] : []),
    ...((p.safety?.items || []).filter((i: any) => i.level !== "ok").map((i: any) => ({ bad: i.level === "block", text: (SAFETY_SHORT[i.check] || (() => i.check))((i.positions || []).length) }))),
    ...(p.tps?.status === "fail" ? [{ bad: true, text: "TPS 선량과 차이" }] : []),
    ...(p.regUnreviewed ? [{ text: "정합 미확인 · 정합 평가에서 확인" }] : []),
    ...(p.flagged?.length ? [{ text: `정합 어긋남 · ${p.flagged.join(", ")}` }] : []),
    ...(p.days != null && p.ottMax && p.days > p.ottMax ? [{ text: `치료기간 초과 · ${p.days}일` }] : []),
  ]
  const advice = rej.length ? "확정 전 재조정 필요" : plans.some((f) => f.bad) ? "계획 주의점 확인 필요" : dose.length || plans.length ? "아래 항목 확인 후 확정" : "특이사항 없음"
  const tone = guard.verdict === "reject" ? "border-red-500/50 bg-red-500/[0.07]" : guard.verdict === "pass_with_warnings" ? "border-amber-500/50 bg-amber-500/[0.07]" : "border-emerald-500/40 bg-emerald-500/[0.07]"
  const line = (label: string, flags: Flag[]) => !flags.length ? null : <div className="mt-2 flex items-start gap-2.5">
    <span className="w-8 shrink-0 pt-1 text-[0.8rem] text-muted-foreground">{label}</span>
    <div className="flex flex-wrap gap-1.5">{flags.map((f) => <span key={f.text} className={cn("rounded-md px-2 py-1 text-[0.85rem] leading-tight font-medium",
      f.bad ? "bg-red-500/15 text-red-600 dark:text-red-400" : "bg-amber-500/15 text-amber-700 dark:text-amber-300")}>{f.text}</span>)}</div>
  </div>
  return <section className={cn("panel mb-3 px-5 py-4", tone)}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <Pill tone={guard.verdict}>{which} {VERDICT[guard.verdict] || guard.verdict}</Pill>
      <span className="text-[1.05rem] leading-snug font-semibold">{advice}</span>
    </div>
    {line("선량", dose)}
    {line("계획", plans)}
  </section>
}

// ---------------------------------------------------------------- 2) Zone graph + target / OAR trade-off
const DOT: Record<string, string> = { ok: "bg-emerald-500", warn_aim: "bg-amber-500", reject_limit: "bg-red-500" }
const ZONE = { good: "bg-emerald-500/30", warn: "bg-amber-500/30", bad: "bg-red-500/35" }
type Zone = [number, number, keyof typeof ZONE]
/** Boundaries are fixed at limit 25 % · aim 50 % · aim upper bound 80 % for targets and aim 55 % · limit 80 % for organs (the zones land in the same place on every row) */
const T_POS = { limit: 25, aim: 50, upper: 80 }, O_POS = { aim: 55, limit: 80 }

/** Scale (value → %) and color zones of one metric. The boundary positions are fixed, so the Gy spacing differs per segment. */
function layout(r: any): { pts: [number, number][]; zones: Zone[] } {
  const aim: number | null = r.aim ?? null, lim: number | null = r.limit ?? null, up: number | null = r.aim_upper ?? null
  if (r.kind === "min") {
    if (aim == null) return { pts: [[0.85 * lim!, 0], [lim!, T_POS.aim], [1.15 * lim!, 100]], zones: [[0, T_POS.aim, "bad"], [T_POS.aim, 100, "good"]] }
    const step = lim != null && aim > lim ? aim - lim : 0.1 * aim
    const pts: [number, number][] = lim != null ? [[lim - step, 0], [lim, T_POS.limit], [aim, T_POS.aim]] : [[aim - 2 * step, 0], [aim, T_POS.aim]]
    const zones: Zone[] = lim != null ? [[0, T_POS.limit, "bad"], [T_POS.limit, T_POS.aim, "warn"]] : [[0, T_POS.aim, "warn"]]
    if (up != null && up > aim) { pts.push([up, T_POS.upper], [up + 0.7 * (up - aim), 100]); zones.push([T_POS.aim, T_POS.upper, "good"], [T_POS.upper, 100, "warn"]) }
    else { pts.push([aim + 2 * step, 100]); zones.push([T_POS.aim, 100, "good"]) }
    return { pts, zones }
  }
  if (aim != null && lim != null && lim > aim) return { pts: [[0.5 * aim, 0], [aim, O_POS.aim], [lim, O_POS.limit], [lim + 0.8 * (lim - aim), 100]], zones: [[0, O_POS.aim, "good"], [O_POS.aim, O_POS.limit, "warn"], [O_POS.limit, 100, "bad"]] }
  if (lim != null) return { pts: [[0.5 * lim, 0], [lim, O_POS.limit], [1.125 * lim, 100]], zones: [[0, O_POS.limit, "good"], [O_POS.limit, 100, "bad"]] }
  return { pts: [[0.5 * aim!, 0], [aim!, O_POS.aim], [1.4 * aim!, 100]], zones: [[0, O_POS.aim, "good"], [O_POS.aim, 100, "warn"]] }
}
function place(pts: [number, number][], v: number) {
  let x = v <= pts[0][0] ? 0 : 100
  for (let i = 1; i < pts.length; i++) if (v >= pts[i - 1][0] && v <= pts[i][0]) { x = pts[i - 1][1] + ((v - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0])) * (pts[i][1] - pts[i - 1][1]); break }
  return `${Math.max(1.5, Math.min(98.5, x))}%`
}
/** Short note next to the value: how many Gy to which boundary */
function remark(r: any) {
  const v = r.total_eqd2, g = (x: number) => fmt(Math.abs(x))
  if (r.kind === "min") {
    if (r.limit != null && v < r.limit) return `limit 미달 −${g(r.limit - v)}`
    if (r.aim != null && v < r.aim) return `aim까지 −${g(r.aim - v)}`
    if (r.aim_upper != null && v > r.aim_upper) return `상한 초과 +${g(v - r.aim_upper)}`
    return r.aim != null ? "aim 충족" : "limit 충족"
  }
  if (r.limit != null) return v > r.limit ? `limit 초과 +${g(v - r.limit)}` : `limit까지 ${g(r.limit - v)}`
  return v > r.aim ? `aim 초과 +${g(v - r.aim)}` : `aim까지 ${g(r.aim - v)}`
}
const ROW = "grid grid-cols-[7.5rem_1fr_3.6rem_6.6rem] items-center gap-x-3"
function ZoneRow({ r, b }: { r: any; b?: any }) {
  const { pts, zones } = layout(r)
  const bounds = [r.limit != null ? `limit ${r.limit}` : "", r.aim != null ? `aim ${r.aim}${r.aim_upper ? `–${r.aim_upper}` : ""}` : ""].filter(Boolean).join(", ")
  const moved = b && b.total_eqd2 != null && Math.abs(b.total_eqd2 - r.total_eqd2) >= 0.05
  return <div className={cn(ROW, "py-[0.3rem]")} title={`${mname(r)}: ${fmt(r.total_eqd2)} Gy (${bounds} Gy)${moved ? `, 초기안 ${fmt(b.total_eqd2)} Gy` : ""}`}>
    <span className="truncate text-[0.9rem]">{mname(r)}</span>
    <div className="relative h-3">
      <div className="absolute inset-0 flex gap-px overflow-hidden rounded-full">{zones.map(([x0, x1, z]) => <span key={x0} className={ZONE[z]} style={{ width: `${x1 - x0}%` }} />)}</div>
      {moved && <span className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-foreground/55 bg-background" style={{ left: place(pts, b.total_eqd2) }} />}
      <span className={cn("absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-background", DOT[r.status] || "bg-primary")} style={{ left: place(pts, r.total_eqd2) }} />
    </div>
    <span className={cn("text-right text-[0.95rem] font-semibold tabular-nums", TEXT[r.status])}>{fmt(r.total_eqd2)}</span>
    <span className={cn("truncate text-[0.8rem] tabular-nums", r.status === "ok" ? "text-muted-foreground" : TEXT[r.status])}>{remark(r)}</span>
  </div>
}
function ZoneGroup({ title, hint, marks, rows, base }: { title: string; hint: string; marks: [number, string][]; rows: any[]; base?: Map<string, any> }) {
  if (!rows.length) return null
  return <div className="mt-3">
    <div className={cn(ROW, "mb-1 items-end text-[0.75rem] text-muted-foreground")}>
      <span className="text-[0.85rem] font-semibold text-foreground">{title}</span>
      <div className="relative h-4">{marks.map(([x, t]) => <span key={t} className="absolute bottom-0 -translate-x-1/2 whitespace-nowrap" style={{ left: `${x}%` }}>{t}</span>)}</div>
      <span className="text-right">Gy</span><span>{hint}</span>
    </div>
    {rows.map((r) => <ZoneRow key={mname(r)} r={r} b={base?.get(`${r.structure}.${r.metric}`)} />)}
  </div>
}
export function MarginBars({ guard, base, which }: { guard: any; base?: any; which?: string }) {
  const rows = evaluated(guard).filter((r) => r.aim != null || r.limit != null)
  if (!rows.length) return null
  const baseMap = base && base !== guard ? new Map<string, any>(evaluated(base).map((r) => [`${r.structure}.${r.metric}`, r])) : undefined
  const d90 = rows.find((r) => r.structure === "HR_CTV" && r.metric === "D90_Gy")
  const oars = rows.filter((r) => r.kind !== "min" && r.limit != null && r.metric === "D2cm3_Gy" && r.current_fraction_physical_gy > 0)
  // When the total time is scaled by the same factor: which organ reaches its limit first, and what D90 is at that point
  const reach = d90 ? oars.map((r) => { const s = scaleFor(r, r.limit); return { r, s, d90: scaled(d90, s) } }).sort((a, b) => a.s - b.s) : []
  const slope = (r: any) => (scaled(r, 1.01) - scaled(r, 1)) / (scaled(d90, 1.01) - scaled(d90, 1))
  const first = reach[0], pct = first ? fmt(Math.abs(100 * (first.s - 1)), 0) : ""
  const slopes = d90 ? oars.map((r) => ({ r, k: slope(r) })).sort((a, b) => b.k - a.k) : []
  const key = (c: string, t: string) => <span className="flex items-center gap-1.5"><span className={cn("h-2 w-4 rounded-full", c)} />{t}</span>
  return <div className="mt-4">
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1"><h4 className="text-[0.95rem] font-semibold text-primary">aim · limit 대비 위치{which ? ` (${which})` : ""}</h4>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.75rem] text-muted-foreground">
        {key(ZONE.good, "aim 충족")}{key(ZONE.warn, "aim 벗어남")}{key(ZONE.bad, "limit 위반")}
        {baseMap && <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full border-2 border-foreground/55" />초기안</span>}
      </div></div>
    <ZoneGroup title="표적" hint="높을수록 좋음 →" marks={[[T_POS.limit, "limit"], [T_POS.aim, "aim"]]} rows={rows.filter((r) => r.kind === "min")} base={baseMap} />
    <ZoneGroup title="장기" hint="← 낮을수록 좋음" marks={[[O_POS.aim, "aim"], [O_POS.limit, "limit"]]} rows={rows.filter((r) => r.kind !== "min")} base={baseMap} />
    <p className="mt-1.5 text-[0.75rem] text-muted-foreground">점이 지금 값입니다 (총 EQD2). 줄마다 aim·limit 자리를 맞춰 그렸으므로 간격은 Gy에 비례하지 않습니다. 정확한 값은 오른쪽 숫자를 보십시오.</p>
    {d90 && first && <div className="mt-3 rounded-xl border border-primary/30 bg-primary/[0.07] px-4 py-3 text-[0.9rem] leading-relaxed">
      <div className="mb-1 font-medium text-primary">선량을 더 올릴 여유</div>
      {first.s >= 1
        ? <>전체 dwell time을 <b className="tabular-nums">{pct} %</b> 늘리면 <b>{first.r.structure}</b>이(가) 먼저 limit {first.r.limit} Gy에 닿습니다. 그때 HR-CTV D90은 <b className="tabular-nums">{fmt(d90.total_eqd2)} → {fmt(first.d90)} Gy</b>.</>
        : <><b className="text-red-600 dark:text-red-400">{first.r.structure}</b>이(가) 이미 limit {first.r.limit} Gy를 넘었습니다. 전체 dwell time을 <b className="tabular-nums">{pct} %</b> 줄여야 limit에 맞고, 그때 HR-CTV D90은 <b className="tabular-nums">{fmt(d90.total_eqd2)} → {fmt(first.d90)} Gy</b>.</>}
      <div className="mt-2 text-[0.8rem] text-muted-foreground">D90을 1 Gy 올릴 때 장기 D2cm³ 증가</div>
      <div className="mt-1 flex flex-wrap gap-1.5 tabular-nums">{slopes.map(({ r, k }) => <span key={r.structure} className="rounded-md bg-background/60 px-2 py-0.5 text-[0.85rem]">{r.structure} <b className="font-semibold">+{fmt(k, 2)} Gy</b></span>)}</div>
      <div className="mt-2 text-[0.8rem] text-muted-foreground">모든 dwell을 같은 비율로 바꿨을 때의 값입니다. 위치별로 다시 배분하면 더 유리해질 수 있습니다.</div>
    </div>}
  </div>
}

// ---------------------------------------------------------------- 3) Allowed dose per fraction
export function FractionBudget({ budget, guard }: { budget: any[]; guard: any }) {
  if (!budget?.length) return null
  const cur = new Map<string, any>(evaluated(guard).map((r) => [`${r.structure}.${r.metric}`, r]))
  return <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
    <thead><tr><th className={th}>이번 회차의 물리선량 [Gy/fx]</th><th className={th}>남은 fx</th><th className={th}>aim</th><th className={th}>limit</th><th className={th}>이번 계획</th><th className={th}>limit까지</th></tr></thead>
    <tbody>{budget.map((b: any) => {
      const r = cur.get(`${b.structure}.${b.metric}`), now = r?.current_fraction_physical_gy, lim = b.limit_per_fraction_gy
      const m = now == null || lim == null ? null : b.kind === "min" ? now - lim : lim - now
      const op = b.kind === "min" ? ">" : "<"
      return <tr key={b.structure + b.metric} className="border-t"><td className={td}>{mname(b)}</td><td className={td}>{b.n_fractions_left}</td>
        <td className={cn(td, "text-muted-foreground")}>{b.aim_per_fraction_gy != null ? `${op}${fmt(b.aim_per_fraction_gy, 2)}` : "–"}</td>
        <td className={cn(td, "text-muted-foreground")}>{lim != null ? `${op}${fmt(lim, 2)}` : "–"}</td>
        <td className={cn(td, "font-medium", r && TEXT[r.status])}>{fmt(now, 2)}</td>
        <td className={cn(td, m != null && m < 0 && "bg-red-500/12 font-semibold text-red-600 dark:text-red-400")}>{m == null ? "–" : `${m >= 0 ? "+" : "−"}${fmt(Math.abs(m), 2)}`}</td></tr>
    })}</tbody></table>
    <p className="px-2.5 py-2 text-[0.8rem] leading-relaxed text-muted-foreground">남은 회차를 모두 같은 선량으로 준다고 보고, 총 EQD2의 aim·limit에서 EBRT와 완료한 BT를 뺀 나머지를 회당 물리선량으로 바꾼 값입니다.</p>
  </div>
}

// ---------------------------------------------------------------- 5) Per-channel changes
export function ChannelTable({ channelOf, t0, t1, sk, labels, protocol }: { channelOf: number[]; t0: number[]; t1?: number[] | null; sk: number; labels?: any[]; protocol?: any }) {
  const sum = (t: number[]) => { const by = new Map<number, number>(); t.forEach((v, i) => by.set(channelOf[i], (by.get(channelOf[i]) || 0) + v)); return by }
  const a = sum(t0), b = t1 ? sum(t1) : null, ta = t0.reduce((x, y) => x + y, 0) || 1, tb = t1 ? t1.reduce((x, y) => x + y, 0) || 1 : 0
  const n = new Map<number, number>(); channelOf.forEach((c) => n.set(c, (n.get(c) || 0) + 1))
  const name = (c: number) => { const l = (labels || []).find((x: any) => x.number === c); return l && (l.name || l.type) ? ` ${[l.name, l.type].filter(Boolean).join(" / ")}` : "" }
  const trak = (s: number) => (sk * s) / 3600 * 1e-4
  return <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
    <thead><tr><th className={th}>카테터</th><th className={th}>dwell</th><th className={th}>초기안 s</th><th className={th}>비율</th>{b && <><th className={th}>조정안 s</th><th className={th}>비율</th><th className={th}>변화</th></>}<th className={th}>TRAK cGy·m²</th></tr></thead>
    <tbody>
      {[...a.keys()].sort((x, y) => x - y).map((c) => { const va = a.get(c) || 0, vb = b?.get(c) || 0, ch = va > 0 ? (100 * (vb - va)) / va : 0
        return <tr key={c} className="border-t"><td className={td}>{c}번{name(c)}</td><td className={td}>{n.get(c)}</td><td className={td}>{fmt(va)}</td><td className={td}>{fmt((100 * va) / ta, 0)} %</td>
          {b && <><td className={cn(td, "font-medium")}>{fmt(vb)}</td><td className={td}>{fmt((100 * vb) / tb, 0)} %</td><td className={cn(td, Math.abs(ch) >= 20 && "font-semibold text-primary")}>{ch >= 0 ? "+" : "−"}{fmt(Math.abs(ch), 0)} %</td></>}
          <td className={td}>{fmt(trak(b ? vb : va), 3)}</td></tr> })}
      <tr className="border-t bg-muted/50 font-medium"><td className={td}>합계</td><td className={td}>{channelOf.length}</td><td className={td}>{fmt(ta)}</td><td className={td}>100 %</td>
        {b && <><td className={td}>{fmt(tb)}</td><td className={td}>100 %</td><td className={td}>{tb >= ta ? "+" : "−"}{fmt(Math.abs((100 * (tb - ta)) / ta), 0)} %</td></>}<td className={td}>{fmt(trak(b ? tb : ta), 3)}</td></tr>
    </tbody></table>
    {protocol?.vaginal_trak_ratio_max != null && <p className="px-2.5 py-2 text-[0.8rem] leading-relaxed text-muted-foreground">프로토콜의 질 선량 관리: 질 쪽 선원(ovoid·ring)의 TRAK 비율은 {Math.round(100 * protocol.vaginal_trak_ratio_aim)} % 안팎, 최대 {Math.round(100 * protocol.vaginal_trak_ratio_max)} %입니다. RTPLAN에 카테터 종류가 적혀 있지 않으면 어느 번호가 질 쪽 선원인지는 직접 확인하십시오.</p>}
  </div>
}

// ---------------------------------------------------------------- 6) Voxel accumulation reference values
export function VoxelReference({ guard }: { guard: any }) {
  const v = guard?.reference?.voxel, m = v?.metrics_eqd2
  if (!m) return null
  const rows = evaluated(guard).filter((r) => m[r.structure]?.[r.metric] != null)
  if (!rows.length) return null
  return <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
    <thead><tr><th className={th}>지표 (총 EQD2 Gy)</th><th className={th}>DVH 합산 (판정)</th><th className={th}>voxel 누적 (참고)</th><th className={th}>범위</th><th className={th}>차이</th></tr></thead>
    <tbody>{rows.map((r) => { const x = m[r.structure], val = x[r.metric], d = val - r.total_eqd2
      return <tr key={mname(r)} className="border-t"><td className={td}>{mname(r)}</td><td className={cn(td, "font-medium")}>{fmt(r.total_eqd2)}</td><td className={td}>{fmt(val)}</td>
        <td className={cn(td, "text-muted-foreground")}>{x[r.metric + "_lo"] != null ? `${fmt(x[r.metric + "_lo"])}–${fmt(x[r.metric + "_hi"])}` : "–"}</td>
        <td className={cn(td, Math.abs(d) >= 3 && "font-semibold text-amber-600 dark:text-amber-400")}>{d >= 0 ? "+" : "−"}{fmt(Math.abs(d))}</td></tr> })}</tbody></table>
    <p className="px-2.5 py-2 text-[0.8rem] leading-relaxed text-muted-foreground">판정은 DVH 합산(EMBRACE 표준)으로 합니다. 같은 부위가 매번 최고 선량을 받는다고 보는 방식이라 장기 선량을 높게 잡는 쪽입니다. voxel 누적은 정합으로 선량을 겹친 값이라 정합이 어긋나면 틀립니다{v.uncertainty_sigma_mm ? `. 범위는 위치 오차 ±${v.uncertainty_sigma_mm} mm를 가정한 것입니다` : ""}. 차이가 3 Gy 이상이면 정합과 윤곽을 확인하십시오.</p>
  </div>
}

// ---------------------------------------------------------------- 7) Reporting metrics (D0.1cm³, D50, etc.) + treatment duration
const REPORT: [string, string, number][] = [
  ["HR_CTV", "D50_Gy", 10], ["HR_CTV", "D90_Gy", 10], ["HR_CTV", "D98_Gy", 10], ["GTV", "D98_Gy", 10], ["IR_CTV", "D98_Gy", 10],
  ["Bladder", "D01cm3_Gy", 3], ["Bladder", "D2cm3_Gy", 3], ["Rectum", "D01cm3_Gy", 3], ["Rectum", "D2cm3_Gy", 3],
  ["Sigmoid", "D01cm3_Gy", 3], ["Sigmoid", "D2cm3_Gy", 3], ["Bowel", "D01cm3_Gy", 3], ["Bowel", "D2cm3_Gy", 3],
]
export function Reporting({ o, initial, proposed, nRemaining }: { o: any; initial: any; proposed?: any; nRemaining: number }) {
  const phases: any[] = o.course?.ebrt?.phases || []
  const ebrt = (ab: number) => phases.reduce((a: number, p: any) => a + (p.dose_gy * (p.dose_gy / p.fractions + ab)) / (2 + ab), 0)
  const total = (metrics: any, s: string, k: string, ab: number) => {
    const cur = metrics?.[s]?.[k]; if (cur == null) return null
    const done = (o.delivered || []).reduce((a: number, r: any) => a + eqd2(r.metrics?.[s]?.[k] ?? cur, ab), 0)
    return ebrt(ab) + done + nRemaining * eqd2(cur, ab)
  }
  const rows = REPORT.filter(([s, k]) => initial?.[s]?.[k] != null)
  if (!rows.length) return null
  const cell = (v: ReactNode) => <td className={td}>{v}</td>
  return <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
    <thead><tr><th className={th}>보고 지표</th><th className={th}>초기안 Gy/fx</th><th className={th}>총 EQD2</th>{proposed && <><th className={th}>조정안 Gy/fx</th><th className={th}>총 EQD2</th></>}</tr></thead>
    <tbody>{rows.map(([s, k, ab]) => <tr key={s + k} className="border-t"><td className={td}>{mname({ structure: s, metric: k })}</td>
      {cell(fmt(initial[s][k], 2))}{cell(<b className="font-medium">{fmt(total(initial, s, k, ab))}</b>)}
      {proposed && <>{cell(fmt(proposed?.[s]?.[k], 2))}{cell(<b className="font-medium">{fmt(total(proposed, s, k, ab))}</b>)}</>}</tr>)}</tbody></table>
    <p className="px-2.5 py-2 text-[0.8rem] leading-relaxed text-muted-foreground">총 EQD2 = EBRT 처방(균일 가정) + 완료 BT + 이번 계획 × 남은 {nRemaining} fx. 표적 α/β 10, 장기 α/β 3. D50이 보이지 않으면 "정합부터 다시 계산"을 한 번 누르십시오.</p>
  </div>
}

/** Number of days from the EBRT plan date to the BT plan date. These are the plan dates written in the RTPLAN, not the actual treatment start / end dates. */
export function planDays(pi: any): number | null {
  const a = pi?.ebrt?.map((e: any) => e.date).filter(Boolean).sort()[0], b = pi?.bt?.date
  if (!a || !b) return null
  const d = Math.round((Date.parse(b) - Date.parse(a)) / 86400000)
  return Number.isFinite(d) ? d : null
}
