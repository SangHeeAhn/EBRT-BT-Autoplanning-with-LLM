// Plan work sheet (brachytherapy plan work sheet): places the prescription, the 1 fx dose summary and EQD2 including EBRT
// side by side for the initial, proposed and edited plans, and checks them against the EMBRACE aim and limit.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { Fragment, useEffect, useRef, useState, type ReactNode } from "react"
import { Printer, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { S as Store, api, fmt, fxPath } from "@/lib/store"

const PLAN: Record<string, string> = { initial: "초기안", proposed: "조정안", edited: "편집안" }
const TARGETS = ["GTV", "HR_CTV", "IR_CTV"], OARS = ["Rectum", "Sigmoid", "Bladder", "Bowel"]
const NAME: Record<string, string> = { HR_CTV: "CTV-HR", IR_CTV: "CTV-IR", GTV: "GTV-res" }
const eqd2 = (d: number, ab: number) => (d * (d + ab)) / (2 + ab)
const th = "border bg-muted px-2.5 py-1.5 text-center text-[0.85rem] font-semibold"
const td = "border px-2.5 py-1.5 text-center tabular-nums"
const STATUS: Record<string, string> = { ok: "", warn_aim: "bg-amber-500/15 text-amber-700 dark:text-amber-400 font-semibold", reject_limit: "bg-red-500/15 text-red-600 dark:text-red-400 font-semibold" }

function classify(c: any, v: number): string {
  if (!c || v == null) return "ok"
  if (c.kind === "min") {
    if (c.limit != null && !(v > c.limit)) return "reject_limit"
    if (c.aim != null && !(v > c.aim)) return "warn_aim"
    if (c.aim_upper != null && !(v < c.aim_upper)) return "warn_aim"
    return "ok"
  }
  if (c.limit != null && !(v < c.limit)) return "reject_limit"
  if (c.aim != null && !(v < c.aim)) return "warn_aim"
  return "ok"
}
const aimText = (c: any) => (!c || c.aim == null ? "" : c.kind === "min" ? `> ${c.aim}${c.aim_upper ? `, < ${c.aim_upper}` : ""}` : `< ${c.aim}`)
const limText = (c: any) => (!c || c.limit == null ? "" : `${c.kind === "min" ? ">" : "<"} ${c.limit}`)

/** Show the change relative to the initial plan */
function Delta({ v, base, n = 2 }: { v: number | null | undefined; base: number | null | undefined; n?: number }) {
  if (v == null || base == null || Math.abs(v - base) < 0.5 * 10 ** -n) return null
  return <span className={cn("ml-1.5 text-[0.75rem] font-normal", v > base ? "text-orange-500" : "text-sky-500")}>{v > base ? "+" : "−"}{Math.abs(v - base).toFixed(n)}</span>
}

export function WorkSheet({ d, onClose }: { d: any; onClose: () => void }) {
  const [w, setW] = useState<any>(null), [err, setErr] = useState("")
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { api(fxPath("/worksheet"), { body: { dwell_times: Store.edited } }).then(setW).catch((e: any) => setErr(e.message)) }, [])
  const o = d.overview, phases: any[] = o.course?.ebrt?.phases || []
  const cons = new Map<string, any>((d.initial.guard.rows || []).map((r: any) => [`${r.structure}.${r.metric}`, r]))
  const nRem = d.initial.guard.rows.find((r: any) => r.n_remaining != null)?.n_remaining ?? 1, nDone = (o.delivered || []).length
  const bt = d.plan_info?.bt || {}, rx = o.bt.prescription_gy, nfx = bt.fractions_planned || nDone + nRem
  const ebrtEqd2 = (ab: number) => phases.reduce((a: number, p: any) => a + (p.dose_gy * (p.dose_gy / p.fractions + ab)) / (2 + ab), 0)
  const keys: string[] = w ? Object.keys(w.plans) : []
  /** Total EQD2 = EBRT (uniform prescription) + completed BT + this value × remaining fx. If a completed fraction has no value, this value is used instead */
  const total = (cur: number | null | undefined, ab: number, done: (r: any) => number | undefined) =>
    cur == null ? null : ebrtEqd2(ab) + (o.delivered || []).reduce((a: number, r: any) => a + eqd2(done(r) ?? cur, ab), 0) + nRem * eqd2(cur, ab)
  const M = (k: string, s: string, m: string) => w?.plans[k]?.metrics?.[s]?.[m]
  const has = (s: string) => keys.some((k) => w.plans[k].metrics[s])
  const tg = TARGETS.filter((s) => w && has(s)), oa = OARS.filter((s) => w && has(s))
  const pointNames: string[] = w ? Object.keys(w.plans.initial.points || {}) : []
  const pointAb = (n: string) => (/^(a[ _-]?[rl]?|[rl][ _-]?a|(point|pt) ?a.*)$/i.test(n.trim()) ? 10 : 3)
  // Reference points used by the guard (Point A mean, recto-vaginal reference point)
  const guardOf = (k: string) => (k === "initial" ? d.initial.guard : k === "proposed" ? d.plan?.proposed?.guard : Store.editedGuard?.guard)
  const guardPoints = (d.initial.guard.rows || []).filter((r: any) => r.metric === "point_Gy")

  const print = () => {
    const el = ref.current; if (!el) return
    const css = [...document.querySelectorAll('link[rel="stylesheet"], style')].map((e: any) => (e.tagName === "LINK" ? `<link rel="stylesheet" href="${e.href}">` : e.outerHTML)).join("")
    const win = window.open("", "_blank"); if (!win) { alert("팝업이 차단되었습니다. 이 주소의 팝업을 허용하십시오."); return }
    win.document.write(`<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Brachytherapy plan work sheet</title>${css}<style>@page{size:A4 landscape;margin:10mm}body{background:#fff;padding:0;font-size:11px}.no-print{display:none!important}</style></head><body>${el.outerHTML}</body></html>`)
    win.document.close(); win.focus(); setTimeout(() => win.print(), 600)
  }

  /** Draw one metric as one row per plan */
  const group = (label: ReactNode, cols: string[], cell: (k: string, s: string) => ReactNode, extra?: ReactNode) => <Fragment>
    {keys.map((k, i) => <tr key={k}>
      {i === 0 && <td className={cn(td, "bg-muted/50 text-left font-medium")} rowSpan={keys.length + (extra ? 2 : 0)}>{label}</td>}
      <td className={cn(td, "text-left text-[0.85rem]", k === "initial" ? "text-muted-foreground" : "font-medium text-primary")}>{PLAN[k]}</td>
      {cols.map((s) => <Fragment key={s}>{cell(k, s)}</Fragment>)}</tr>)}
    {extra}
  </Fragment>
  const phys = (m: string, n = 2) => (k: string, s: string) => { const v = M(k, s, m)
    return <td className={cn(td, k !== "initial" && "font-semibold")}>{fmt(v, n)}{k !== "initial" && <Delta v={v} base={M("initial", s, m)} n={n} />}</td> }
  const tot = (m: string, ab: number) => (k: string, s: string) => {
    const c = cons.get(`${s}.${m}`), gr = guardOf(k)?.rows?.find((r: any) => r.structure === s && r.metric === m)
    const v = gr?.total_eqd2 ?? total(M(k, s, m), ab, (r) => r.metrics?.[s]?.[m]), b = d.initial.guard.rows.find((r: any) => r.structure === s && r.metric === m)?.total_eqd2 ?? total(M("initial", s, m), ab, (r) => r.metrics?.[s]?.[m])
    return <td className={cn(td, k !== "initial" && "font-semibold", STATUS[classify(c, v)])}>{fmt(v, 2)}{k !== "initial" && <Delta v={v} base={b} />}</td> }
  const bounds = (m: string, cols: string[]) => <>
    <tr><td className={cn(td, "text-left text-[0.8rem] text-muted-foreground")}>aim *</td>{cols.map((s) => <td key={s} className={cn(td, "text-[0.85rem] text-muted-foreground")}>{aimText(cons.get(`${s}.${m}`))}</td>)}</tr>
    <tr><td className={cn(td, "text-left text-[0.8rem] text-muted-foreground")}>limit #</td>{cols.map((s) => <td key={s} className={cn(td, "text-[0.85rem] text-muted-foreground")}>{limText(cons.get(`${s}.${m}`))}</td>)}</tr></>
  const head = (first: string, cols: string[]) => <thead><tr><th className={cn(th, "text-left")}>{first}</th><th className={cn(th, "text-left")}>계획</th>{cols.map((s) => <th key={s} className={th}>{NAME[s] || s}</th>)}</tr></thead>
  const Title = ({ children, tone }: { children: ReactNode; tone?: boolean }) => <h3 className={cn("mb-2 rounded-lg px-3 py-1.5 text-[1.05rem] font-semibold", tone ? "bg-primary/15 text-primary" : "bg-muted")}>{children}</h3>

  return <div className="fixed inset-0 z-50 flex items-start justify-center overflow-auto bg-black/55 p-5" onClick={onClose}>
    <div ref={ref} className="panel w-full max-w-[110rem] bg-background p-6 text-[0.95rem]" onClick={(e) => e.stopPropagation()}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="text-2xl font-semibold tracking-tight">Brachytherapy plan work sheet</h2>
          <p className="mt-1 text-muted-foreground">{d.case} / BT 계획 {d.fraction}{d.overview?.course?.planned_fractions ? ` (${d.overview.course.planned_fractions} fx)` : ""} / 연구용, 미승인 계획{keys.length > 0 && <> / 비교: {keys.map((k) => PLAN[k]).join(", ")}</>}</p></div>
        <div className="no-print flex items-center gap-2"><Button size="sm" variant="outline" onClick={print}><Printer />인쇄</Button><Button size="sm" variant="ghost" onClick={onClose} aria-label="닫기"><X /></Button></div>
      </div>
      {err && <p className="mt-4 text-red-500">작업표를 계산하지 못했습니다: {err}</p>}
      {!w && !err && <p className="mt-4 text-muted-foreground">계산 중…</p>}
      {w && <div className="mt-4 grid gap-5 xl:grid-cols-[19rem_1fr]">
        <div className="space-y-5">
          <div><Title>Prescription</Title>
            <table className="w-full border-collapse"><thead><tr><th className={th}></th><th className={th}>Dose (Gy)</th><th className={th}>Fractions</th><th className={th}>Total (Gy)</th></tr></thead>
              <tbody>{phases.map((p: any, i: number) => <tr key={i}><td className={cn(td, "text-left font-medium")}>EBRT{phases.length > 1 ? ` ${p.label || i + 1}` : ""}</td><td className={td}>{fmt(p.dose_gy / p.fractions, 2)}</td><td className={td}>{p.fractions}</td><td className={td}>{fmt(p.dose_gy, 1)}</td></tr>)}
                <tr><td className={cn(td, "text-left font-medium")}>BT</td><td className={td}>{fmt(rx, 2)}</td><td className={td}>{nfx}</td><td className={td}>{fmt(rx * nfx, 1)}</td></tr></tbody></table></div>
          <div><Title>Plan</Title>
            <table className="w-full border-collapse"><tbody>
              <tr><td className={cn(td, "bg-muted/50 text-left")}>Imaging</td><td className={td} colSpan={2}>CT</td></tr>
              <tr><td className={cn(td, "bg-muted/50 text-left")}>진행</td><td className={td} colSpan={2}>{nDone} fx 완료, 남은 {nRem} fx</td></tr>
              <tr><td className={cn(td, "bg-muted/50 text-left")}>dwell / 카테터</td><td className={td} colSpan={2}>{o.bt.channel_of.length}개 / {new Set(o.bt.channel_of).size}개</td></tr>
              {keys.map((k) => <tr key={k}><td className={cn(td, "bg-muted/50 text-left")}>{PLAN[k]}</td><td className={td}>{fmt(w.plans[k].total_time_s, 1)} s</td><td className={td}>TRAK {fmt(w.plans[k].trak_cgy_m2, 3)}</td></tr>)}
            </tbody></table>
            <p className="mt-1.5 text-[0.75rem] leading-relaxed text-muted-foreground">TRAK: 1 fx의 total reference air kerma [cGy·m²]. 어플리케이터 각도·길이는 DICOM에 없어 표시하지 않습니다.</p></div>
        </div>

        <div className="space-y-5">
          <div><Title>Plan summary (1 fx 물리선량 Gy)</Title>
            <div className="grid gap-4 2xl:grid-cols-2">
              <table className="w-full border-collapse">{head("표적", tg)}<tbody>
                <tr><td className={cn(td, "bg-muted/50 text-left font-medium")} colSpan={2}>Volume (cc)</td>{tg.map((s) => <td key={s} className={td}>{fmt(M("initial", s, "volume_cm3"), 2)}</td>)}</tr>
                {group("D98", tg, phys("D98_Gy"))}{group("D90", tg, phys("D90_Gy"))}{group("D50", tg, phys("D50_Gy"))}</tbody></table>
              <table className="w-full border-collapse">{head("OAR", oa)}<tbody>
                <tr><td className={cn(td, "bg-muted/50 text-left font-medium")} colSpan={2}>Volume (cc)</td>{oa.map((s) => <td key={s} className={td}>{fmt(M("initial", s, "volume_cm3"), 1)}</td>)}</tr>
                {group("D5cc", oa, phys("D5cm3_Gy"))}{group("D2cc", oa, phys("D2cm3_Gy"))}{group("D1cc", oa, phys("D1cm3_Gy"))}{group("D0.1cc", oa, phys("D01cm3_Gy"))}</tbody></table>
            </div></div>

          <div><Title tone>EQD2 including EBRT (Gy)</Title>
            <div className="grid gap-4 2xl:grid-cols-2">
              <table className="w-full border-collapse">{head("표적 (α/β = 10)", tg)}<tbody>
                {group("D98", tg, tot("D98_Gy", 10), bounds("D98_Gy", tg))}{group("D90", tg, tot("D90_Gy", 10), bounds("D90_Gy", tg))}{group("D50", tg, tot("D50_Gy", 10))}</tbody></table>
              <table className="w-full border-collapse">{head("OAR (α/β = 3)", oa)}<tbody>
                {group("D2cc", oa, tot("D2cm3_Gy", 3), bounds("D2cm3_Gy", oa))}{group("D0.1cc", oa, tot("D01cm3_Gy", 3))}</tbody></table>
            </div>
            <p className="mt-1.5 text-[0.8rem] leading-relaxed text-muted-foreground">* Planning aim, # Limit for prescribed dose (EMBRACE II). 노란 칸은 aim 미달, 붉은 칸은 limit 위반. 총 EQD2 = EBRT 처방(균일 가정) + 완료 BT + 이번 계획 × 남은 {nRem} fx. BED = nd(1 + d/(α/β)), EQD2 = BED / (1 + 2/(α/β)).</p></div>

          {(pointNames.length > 0 || guardPoints.length > 0) && <div><Title>Dose at Point A and reference points</Title>
            <table className="w-full border-collapse"><thead><tr><th className={cn(th, "text-left")}>기준점</th><th className={th}>α/β</th>{keys.map((k) => <th key={k} className={th}>{PLAN[k]} Gy/fx</th>)}{keys.map((k) => <th key={k} className={th}>{PLAN[k]} EQD2</th>)}<th className={th}>aim *</th><th className={th}>limit #</th></tr></thead>
              <tbody>
                {guardPoints.map((c: any) => <tr key={c.structure}><td className={cn(td, "text-left font-medium")}>{c.structure === "PointA" ? "Point A (좌우 평균)" : c.structure}</td><td className={td}>{c.kind === "min" ? 10 : 3}</td>
                  {keys.map((k) => { const r = guardOf(k)?.rows?.find((x: any) => x.structure === c.structure && x.metric === "point_Gy"); return <td key={k} className={td}>{fmt(r?.current_fraction_physical_gy, 2)}</td> })}
                  {keys.map((k) => { const r = guardOf(k)?.rows?.find((x: any) => x.structure === c.structure && x.metric === "point_Gy"); return <td key={k} className={cn(td, k !== "initial" && "font-semibold", r?.total_eqd2 != null && STATUS[classify(c, r.total_eqd2)])}>{fmt(r?.total_eqd2, 2)}</td> })}
                  <td className={cn(td, "text-muted-foreground")}>{aimText(c)}</td><td className={cn(td, "text-muted-foreground")}>{limText(c)}</td></tr>)}
                {pointNames.map((n) => { const ab = pointAb(n), b = w.plans.initial.points[n]
                  return <tr key={n}><td className={cn(td, "text-left")}>{n}</td><td className={td}>{ab}</td>
                    {keys.map((k) => <td key={k} className={cn(td, k !== "initial" && "font-semibold")}>{fmt(w.plans[k].points[n], 2)}{k !== "initial" && <Delta v={w.plans[k].points[n]} base={b} />}</td>)}
                    {keys.map((k) => <td key={k} className={cn(td, k !== "initial" && "font-semibold")}>{fmt(total(w.plans[k].points[n], ab, () => undefined), 2)}</td>)}
                    <td className={td}></td><td className={td}></td></tr> })}
              </tbody></table>
            <p className="mt-1.5 text-[0.8rem] leading-relaxed text-muted-foreground">기준점 이름은 TPS에서 붙인 그대로입니다. Point A로 보이는 이름(RA, LA, A_R, A_L 등)은 α/β 10, 나머지는 3으로 계산했습니다. 개별 기준점의 EQD2는 완료한 fraction도 이번 값과 같다고 보고 구한 값입니다.</p></div>}
        </div>
      </div>}
    </div>
  </div>
}
