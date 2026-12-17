/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState, type ReactNode } from "react"
import { ChartLine, ChevronRight, ClipboardList, RefreshCw, Sparkles, Table2, TriangleAlert, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { BUSY, S as Store, VERDICT, api, confirmPlan, emit, fmt, fxPath, planLabel, reprepare, runPlan, setEdited, useStore, validateEdited } from "@/lib/store"
import { Note, Pill, Reasons, VerdictPill } from "./common"
import { WorkSheet } from "./WorkSheet"
import { LevelPill, ManualSheet, SafetyList, type SheetData } from "./SafetyPanel"
import { ChannelTable, FractionBudget, Headline, MarginBars, Reporting, VoxelReference, planDays } from "./ClinicalPanel"

const mlabel = (r: any) => `${r.structure} ${r.metric.replace("_Gy", "").replace("D2cm3", "D2cm³")}`
const bound = (r: any, v: any) => (v === null || v === undefined ? "–" : (r.kind === "min" ? ">" : "<") + v)
const sum = (a: number[]) => a.reduce((x, y) => x + y, 0)
const CELL: Record<string, string> = {
  ok: "text-emerald-600 dark:text-emerald-400", warn_aim: "text-amber-600 dark:text-amber-400",
  reject_limit: "bg-red-500/10 font-semibold text-red-600 dark:text-red-400",
}
const TOOL_NAME: Record<string, string> = {
  try_adjustment: "조정안 미리 돌려 보기", plan_key_points: "중요 지점 조회", weight_sensitivity: "가중치 민감도 조회",
  tradeoff: "표적-장기 맞교환 조회", protocol_guidance: "프로토콜 원칙 조회",
}
const th = "sticky top-0 bg-muted px-2 py-1.5 text-right font-medium text-muted-foreground first:text-left"
const td = "px-2 py-1.5 text-right whitespace-nowrap tabular-nums first:text-left"

/** Expanded state of folded cards. Kept even when the case is switched. */
const OPEN = new Map<string, boolean>()
const OPEN_ALL = new URLSearchParams(location.search).get("open") === "1"
function useFold(key?: string): [boolean, () => void] {
  const [o, setO] = useState(() => !key || OPEN_ALL || !!OPEN.get(key))
  return [o, () => { if (key) OPEN.set(key, !o); setO(!o) }]
}
/** With fold, only the title row is shown, like "Processing log", and clicking it expands in place. The content is kept even while folded (input values preserved). */
function Block({ title, right, children, className, fold }: { title: ReactNode; right?: ReactNode; children: ReactNode; className?: string; fold?: string }) {
  const [o, toggle] = useFold(fold)
  if (!fold) return <section className={cn("panel mb-3 px-5 py-5", className)}>
    <div className="mb-2.5 flex items-center justify-between gap-2"><h3 className="flex items-center gap-2 text-lg font-semibold tracking-tight"><span className="h-4 w-1 rounded-full bg-primary" />{title}</h3>{right}</div>
    {children}
  </section>
  return <section className={cn("panel mb-3 px-5", o ? "py-4" : "py-3", className)}>
    <div className="flex items-center justify-between gap-3">
      <button type="button" onClick={toggle} aria-expanded={o} className={cn("flex min-w-0 flex-1 items-center gap-1.5 text-left tracking-tight transition-colors hover:text-foreground", o ? "text-lg font-semibold" : "text-[0.95rem] font-medium text-muted-foreground")}>
        <ChevronRight className={cn("size-4 shrink-0 transition-transform", o && "rotate-90")} /><span className="flex min-w-0 items-center gap-2">{title}</span></button>
      {right}</div>
    <div hidden={!o} className="mt-3">{children}</div>
  </section>
}
function Fold({ title, children, open = false }: { title: ReactNode; children: ReactNode; open?: boolean }) {
  const [o, setO] = useState(open || new URLSearchParams(location.search).get("open") === "1")
  return <div className="mt-2">
    <button onClick={() => setO(!o)} className="flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground">
      <ChevronRight className={cn("size-3.5 transition-transform", o && "rotate-90")} />{title}</button>
    {o && <div className="mt-2">{children}</div>}
  </div>
}
function KV({ rows }: { rows: [string, ReactNode][] }) {
  return <dl className="grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-1 text-sm">
    {rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-muted-foreground">{k}</dt><dd>{v}</dd></div>)}
  </dl>
}

/** Same layout as the EMBRACE II table: targets (EQD2 α/β 10) and OARs (EQD2 α/β 3) are separated, metrics are the columns, and per-plan values go under aim and limit */
function GuardTable({ cols }: { cols: { title: string; guard: any }[] }) {
  const base = cols.find((c) => c.guard)?.guard
  if (!base) return null
  const SHORT: Record<string, string> = { D90_Gy: "D90", D98_Gy: "D98", D2cm3_Gy: "D2cm³", point_Gy: "" }
  const NAME: Record<string, string> = { HR_CTV: "CTV-HR", IR_CTV: "CTV-IR", GTV: "GTV-res", PointA: "Point A", RV_point: "Recto-vaginal point" }
  const cellB = "border px-1.5 py-1.5 text-center tabular-nums"
  // The α/β actually used for this metric. If it is recorded in the result, that value; for older results, back-calculated from the physical dose per fraction and its EQD2.
  const abOf = (r: any): number => {
    if (r.alpha_beta != null) return r.alpha_beta
    const d = r.current_fraction_physical_gy, e = r.current_fraction_eqd2
    const std = r.kind === "min" ? 10 : 3
    // Stored values are rounded, so the back-calculated value wobbles a little. If it is within 15 % of the standard value (targets 10, organs 3), treat it as the standard value.
    if (d > 0 && e > 0 && Math.abs(e - d) > 0.05) { const ab = (d * d - 2 * e) / (e - d); if (ab > 0.5 && ab < 30 && Math.abs(ab - std) > 0.15 * std) return Math.round(ab * 10) / 10 }
    return std
  }
  const part = (rows: any[], label: string, sub: string, target: boolean) => !rows.length ? null :
    <div className={cn("overflow-hidden rounded-xl border-2", target ? "border-primary/60" : "border-red-500/60")}>
      <table className="w-full table-fixed border-collapse text-[0.9rem]">
        <thead><tr className={target ? "bg-primary text-primary-foreground" : "bg-muted text-foreground"}>
          <th className="w-[5.2rem] px-2 py-2 text-left font-semibold">{label}<div className="text-[0.75rem] font-normal opacity-85">{sub}</div></th>
          {rows.map((r) => <th key={r.structure + r.metric} className="px-1 py-2 text-center leading-tight font-semibold">{SHORT[r.metric] ?? r.metric} {NAME[r.structure] || r.structure}<div className="text-[0.75rem] font-normal opacity-85">EQD2, α/β {abOf(r)}</div></th>)}</tr></thead>
        <tbody>
          <tr><td className={cn(cellB, "bg-muted/60 text-left text-[0.8rem] font-medium")}>Planning aim</td>{rows.map((r) => <td key={r.structure + r.metric} className={cn(cellB, "text-[0.85rem] text-muted-foreground")}>{r.aim != null ? <>{bound(r, r.aim)} Gy{r.aim_upper ? <><br />&lt;{r.aim_upper} Gy</> : null}</> : "–"}</td>)}</tr>
          <tr><td className={cn(cellB, "bg-muted/60 text-left text-[0.8rem] font-medium")}>Limit</td>{rows.map((r) => <td key={r.structure + r.metric} className={cn(cellB, "text-[0.85rem] text-muted-foreground")}>{r.limit != null ? `${bound(r, r.limit)} Gy` : "–"}</td>)}</tr>
          {cols.map((c, ci) => <tr key={c.title} className={cn(ci === cols.length - 1 && cols.length > 1 && "bg-primary/[0.06]")}>
            <td className={cn(cellB, "text-left font-semibold", ci === cols.length - 1 && cols.length > 1 && "text-primary")}>{c.title}</td>
            {rows.map((r) => { const x = c.guard?.rows.find((y: any) => y.structure === r.structure && y.metric === r.metric), b0 = cols[0].guard?.rows.find((y: any) => y.structure === r.structure && y.metric === r.metric)
              return x && x.total_eqd2 != null
                ? <td key={r.structure + r.metric} className={cn(cellB, "text-[1.05rem] font-semibold", CELL[x.status])} title={x.message || ""}>{fmt(x.total_eqd2)}
                  {ci > 0 && b0?.total_eqd2 != null && Math.abs(x.total_eqd2 - b0.total_eqd2) >= 0.05 && <div className="text-[0.72rem] font-normal opacity-80">{x.total_eqd2 > b0.total_eqd2 ? "+" : "−"}{fmt(Math.abs(x.total_eqd2 - b0.total_eqd2))}</div>}</td>
                : <td key={r.structure + r.metric} className={cn(cellB, "text-muted-foreground")}>–</td> })}
          </tr>)}
        </tbody></table></div>
  const tg = base.rows.filter((r: any) => r.kind === "min"), oa = base.rows.filter((r: any) => r.kind !== "min")
  const ab = (rows: any[]) => { const u = [...new Set(rows.map(abOf))]; return u.length === 1 ? `α/β = ${u[0]} Gy` : "α/β 지표별" }
  return <div className="space-y-3">
    {part(tg, "Target", ab(tg), true)}
    {part(oa, "OAR", ab(oa), false)}
    <p className="text-[0.8rem] text-muted-foreground">EMBRACE II 표와 같은 순서입니다. 값은 EBRT를 포함한 예측 총 EQD2 [Gy]이고, 각 열 제목 아래의 α/β로 변환했습니다. 작은 숫자는 초기안 대비 변화. 초록은 aim 충족, 노랑은 aim 미달, 붉은 칸은 limit 위반.</p>
  </div>
}
function ConfirmBlock({ d, busy }: { d: any; busy: boolean }) {
  const hasProposed = !!d.plan?.proposed
  const [choice, setChoice] = useState(hasProposed ? "proposed" : "edited")
  const [reviewer, setReviewer] = useState(""), [comment, setComment] = useState(""), [reason, setReason] = useState("")
  const [needReason, setNeedReason] = useState(false), [msg, setMsg] = useState<ReactNode>("")
  useEffect(() => { if (!hasProposed && choice === "proposed") setChoice("edited") }, [hasProposed, choice])
  const LABEL: Record<string, string> = { proposed: "LLM 조정안", edited: "편집안", initial: "초기안 유지" }
  const c = d.confirmation?.current
  const [reviewed, setReviewed] = useState(false), [sheet, setSheet] = useState<SheetData | null>(null)
  const S = useStore()
  const t0: number[] = d.initial.dwell_times_s, sk = d.overview.bt.air_kerma_strength_U
  const tSel: number[] = choice === "proposed" && hasProposed ? d.plan.proposed.dwell_times_s : choice === "edited" && S.edited ? S.edited : t0
  const saf = choice === "proposed" ? d.safety?.proposed : choice === "edited" ? S.editedGuard?.safety : null
  const flagged = (s: any) => new Set<number>((s?.items || []).filter((i: any) => i.level !== "ok").flatMap((i: any) => i.positions || []))
  const tot = (t: number[]) => t.reduce((a, b) => a + (t === t0 ? b : Math.round(b * 10) / 10), 0)   // based on the stored values (rounded to 0.1 s)
  const dlt = tSel.map((v, i) => Math.round(v * 10) / 10 - t0[i]), nChanged = dlt.filter((v) => Math.abs(v) >= 0.05).length
  useEffect(() => { setReviewed(false); setNeedReason(false); setMsg("") }, [choice, S.editedRev, S.editSeq, S.editedGuard])
  const openSheet = () => setSheet({ title: "Dwell time 수동 입력·대조표", caseId: d.case, fx: d.fraction, label: `${LABEL[choice]} (확정 전)`, positions: d.safety?.positions || [], t0, t1: tSel, sk, flagged: flagged(saf) })
  const openConfirmed = () => c && setSheet({ title: "Dwell time 수동 입력·대조표", caseId: d.case, fx: d.fraction, label: `${c.time} ${c.reviewer} 확정, ${LABEL[c.choice]}`, positions: d.safety?.positions || [],
    t0: c.initial_dwell_times_s || t0, t1: c.dwell_times_s, readback: c.export?.readback?.times_s, sk, flagged: flagged(c.safety),
    meta: c.export ? [`파일 ${c.export.file}`, ...(c.export.readback ? [`SHA-256 ${c.export.readback.sha256}`] : [])] : [] })
  useEffect(() => { if (new URLSearchParams(location.search).get("sheet") === "1") openSheet() }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const go = async () => {
    if (!reviewer.trim()) { setMsg("확인자 이름을 입력하십시오."); return }
    if (choice === "edited" && !S.editedGuard) { setMsg("편집안을 먼저 검증하십시오. 검증한 뒤에 확정할 수 있습니다."); return }
    if (choice !== "initial" && !reviewed) { setMsg("변경 내용을 확인했다는 표시를 먼저 하십시오."); return }
    setMsg("확정 중…")
    try {
      const r = await confirmPlan({ choice, reviewer: reviewer.trim(), comment, override_reason: needReason ? reason : "", changes_reviewed: reviewed })
      if (r.ok) { setMsg(""); setReason(""); setNeedReason(false); setReviewed(false); return }
      if (r.needs_override) { setNeedReason(true); setMsg(<><span className="text-red-500">{r.error}</span><Reasons guard={r.guard} /></>); return }
      setMsg(r.error || "확정 실패")
    } catch (e: any) { setMsg("확정 실패: " + e.message) }
  }
  return <Block fold="confirm" title="계획 확정" right={c ? <Pill tone="pass">확정됨 · {LABEL[c.choice]}</Pill> : <span className="text-[0.85rem] text-muted-foreground">미확정</span>}>
    {c && <Note tone="ok">{c.time}, {c.reviewer} 확정: {LABEL[c.choice]}, 가드 {VERDICT[c.guard_verdict]}{c.override_reason ? ` (사유: ${c.override_reason})` : ""}<br />
      {c.export ? <><a className="text-primary underline underline-offset-2" href={`${fxPath("/file/" + encodeURIComponent(c.export.file))}?token=${encodeURIComponent(Store.token)}`}>{c.export.file}</a> (총 {fmt(c.export.total_time_s)} s, 원본 {fmt(c.export.total_time_original_s)} s)</> : "RTPLAN을 새로 만들지 않았습니다 (원본 유지)."}
      {c.export?.readback && <div className="mt-1.5"><span className="font-medium">저장 파일 재확인:</span> {c.export.readback.messages.join(" / ")}<br /><span className="font-mono text-[0.75rem] break-all text-muted-foreground">SHA-256 {c.export.readback.sha256}</span></div>}
      {c.export && !c.export.readback && <div className="mt-1.5 text-amber-700 dark:text-amber-400">이 파일은 저장 파일 재확인 기능이 생기기 전에 내보낸 것입니다.</div>}
      {c.choice !== "initial" && <div className="mt-2"><Button size="sm" variant="outline" onClick={openConfirmed}><ClipboardList />확정한 값의 수동 입력·대조표</Button></div>}</Note>}
    <div className="space-y-1.5">
      {([["proposed", "LLM 조정안으로 확정", !hasProposed], ["edited", "편집안으로 확정 (Dwell time 표의 편집안 칸)", false], ["initial", "초기안 유지 (조정안 기각)", false]] as const).map(([v, t, dis]) =>
        <label key={v} className={cn("flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2 text-[0.95rem] transition-colors",
          choice === v ? "border-primary bg-primary/8" : "hover:bg-accent", dis && "cursor-default opacity-45")}>
          <input type="radio" name="choice" className="accent-primary" disabled={dis} checked={choice === v} onChange={() => setChoice(v)} />{t}</label>)}
    </div>
    <Input className="mt-2.5" placeholder="확인자 이름 (필수)" maxLength={60} value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
    <Textarea className="mt-2" rows={2} placeholder="의견 (선택)" value={comment} onChange={(e) => setComment(e.target.value)} />
    {choice !== "initial" && <div className="mt-3 rounded-xl border border-primary/30 bg-primary/[0.07] px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2"><span className="font-medium text-primary">저장될 dwell time 변경</span>
        <span className="flex items-center gap-2">{saf ? <LevelPill level={saf.level} /> : choice === "edited" && <span className="text-[0.8rem] text-amber-700 dark:text-amber-400">편집안 검증을 누르면 점검 결과가 나옵니다</span>}
          <Button size="sm" variant="outline" onClick={openSheet}><ClipboardList />수동 입력·대조표</Button></span></div>
      <div className="mt-2 grid grid-cols-2 gap-x-6 gap-y-1 text-[0.9rem] tabular-nums">
        <span>총 시간 <b>{fmt(tot(t0))} → {fmt(tot(tSel))} s</b> ({tot(tSel) >= tot(t0) ? "+" : "−"}{fmt(Math.abs(100 * (tot(tSel) - tot(t0)) / (tot(t0) || 1)))} %)</span>
        <span>바뀐 위치 <b>{nChanged} / {t0.length}개</b></span>
        <span>가장 크게 늘어난 위치 <b>+{fmt(Math.max(0, ...dlt))} s</b></span>
        <span>가장 크게 줄어든 위치 <b>−{fmt(Math.abs(Math.min(0, ...dlt)))} s</b></span></div>
      {saf && saf.level !== "ok" && <div className="mt-2"><SafetyList safety={{ items: saf.items.filter((i: any) => i.level !== "ok") }} /></div>}
      <label className="mt-2.5 flex cursor-pointer items-start gap-2.5 text-[0.95rem]"><input type="checkbox" className="mt-1 accent-primary" checked={reviewed} onChange={(e) => setReviewed(e.target.checked)} />
        위치별 변경 시간과 총 시간을 확인했습니다.</label>
    </div>}
    {sheet && <ManualSheet data={sheet} onClose={() => setSheet(null)} />}
    {needReason && <Textarea className="mt-2" rows={2} placeholder="거절되었거나 안전 기준을 넘은 계획을 확정하는 사유" value={reason} onChange={(e) => setReason(e.target.value)} autoFocus />}
    <div className="mt-2.5 flex items-start gap-3"><Button disabled={busy} onClick={go}>확정</Button><div className="text-[0.85rem]">{msg}</div></div>
    <p className="mt-2.5 text-[0.8rem] leading-relaxed text-muted-foreground">확정하면 dwell time만 바꾼 RTPLAN이 출력 폴더에 저장됩니다. 저장한 파일은 곧바로 다시 읽어 확정한 값과 같은지, 위치와 선원 세기가 원본과 같은지 확인하고, 다르면 내보내지 않습니다. ApprovalStatus는 UNAPPROVED이며, TPS 재계산과 독립 검증 뒤에만 치료에 쓸 수 있습니다.</p>
  </Block>
}

export function DetailPanel() {
  const S = useStore()
  const [sheetOpen, setSheetOpen] = useState(new URLSearchParams(location.search).get("worksheet") === "1")
  const [dvhOpen, setDvhOpen] = useState(new URLSearchParams(location.search).get("dvh") === "1")
  if (!S.sel) return <Empty>fraction을 고르면 누적 EQD2 검증표, dwell time, 확정 화면이 여기에 나옵니다.</Empty>
  if (S.detailError) return <div className="panel p-4"><Note tone="bad">{S.detailError}</Note></div>
  const d = S.detail
  if (!d) return <Empty>불러오는 중…</Empty>
  const st = d.state, o = d.overview, P = d.plan, busy = BUSY.includes(st.stage)
  const gi = d.initial?.guard, gp = P?.proposed?.guard, ge = S.editedGuard?.guard
  const reg = o?.registration?.qa?.structures || {}
  const t0: number[] | undefined = d.initial?.dwell_times_s, tp: number[] | undefined = P?.proposed?.dwell_times_s

  return <div>
    <section className="panel mb-3 px-5 py-5">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0"><h2 className="truncate text-2xl font-semibold tracking-tight">{o?.label || d.case}</h2>
          <div className="text-[0.85rem] text-muted-foreground">{planLabel(d.fraction, d.plan_info?.bt?.fractions_planned || o?.course?.planned_fractions)}{st.message ? ` / ${st.message}` : ""}</div></div>
        <Pill tone={busy ? "busy" : "none"}>{st.stage_text}</Pill>
      </div>
      {st.error && <Note tone="bad">{st.error}</Note>}
      <div className="mt-3 flex flex-wrap gap-2">
        <Button disabled={busy || !o} onClick={runPlan} size="lg"><Sparkles />LLM dwell time 조정 실행</Button>
        <Button variant="outline" size="lg" disabled={busy} onClick={reprepare}><RefreshCw />정합부터 다시 계산</Button>
        <Button variant="outline" size="lg" disabled={busy || !d.initial} onClick={() => setSheetOpen(true)}><Table2 />계획 작업표</Button>
        <Button variant="outline" size="lg" disabled={!d.initial || !o} onClick={() => setDvhOpen(true)}><ChartLine />DVH</Button>
      </div>
      {dvhOpen && d.initial && o && <DvhSheet d={d} onClose={() => setDvhOpen(false)} />}
      {sheetOpen && d.initial && o && <WorkSheet d={d} onClose={() => setSheetOpen(false)} />}
    </section>

    {d.initial && <Headline guard={ge || gp || gi} which={ge ? "편집안" : gp ? "조정안" : "초기안"}
      plan={{ safety: ge ? S.editedGuard?.safety : gp ? d.safety?.proposed : null, tps: d.tps_check, flagged: o?.registration?.flagged, regUnreviewed: !!o?.registration?.mode && o.registration.mode !== "identity" && !d.registration_review,
        days: planDays(d.plan_info), ottMax: d.protocol?.ott_max_days, infeasible: !ge && P?.status === "infeasible" }} />}

    {d.initial && <Block className="border-primary/45 bg-primary/[0.05]" title="누적 EQD2 검증 (EMBRACE II)" right={<div className="flex flex-wrap items-center justify-end gap-x-2.5 gap-y-1 text-[0.85rem] text-muted-foreground">
        <span className="flex items-center gap-1">초기안 <VerdictPill guard={gi} /></span>
        {gp && <span className="flex items-center gap-1">조정안 <VerdictPill guard={gp} /></span>}
        {ge && <span className="flex items-center gap-1">편집안 <VerdictPill guard={ge} /></span>}</div>}>
      <GuardTable cols={[{ title: "초기안", guard: gi }, ...(gp ? [{ title: "조정안", guard: gp }] : []), ...(ge ? [{ title: "편집안", guard: ge }] : [])]} />
      <Reasons guard={gp || gi} warnings={false} />
      <MarginBars guard={ge || gp || gi} base={ge || gp ? gi : undefined} which={ge ? "편집안" : gp ? "조정안" : "초기안"} />
      <Fold title="이번 회차에 줄 수 있는 선량 (Gy/fx)"><FractionBudget budget={o?.budget} guard={ge || gp || gi} /></Fold>
      <Fold title="voxel 누적과 비교 (참고)"><VoxelReference guard={gp || gi} /></Fold>
      <Fold title="보고 지표 (D0.1cm³, D50 등)">{o && <Reporting o={o} initial={d.initial.metrics} proposed={P?.proposed?.metrics} nRemaining={gi.rows.find((r: any) => r.n_remaining != null)?.n_remaining ?? 1} />}</Fold>
      <p className="mt-2 text-[0.8rem] text-muted-foreground">예측 총량 = EBRT + 완료 BT + 이번 계획 × 남은 횟수. EBRT 기준: {gi.basis === "prescription" ? "처방 균일 가정" : gi.basis}.</p>
    </Block>}

    {o && <Block fold="course" title="치료 과정" right={<span className="truncate text-[0.85rem] text-muted-foreground tabular-nums">EBRT {o.ebrt.prescription} · BT {o.course.planned_fractions} fx × {fmt(o.bt.prescription_gy)} Gy</span>}>
      <KV rows={[
        ["EBRT", <><b className="font-semibold text-primary">{o.ebrt.prescription}</b>{o.ebrt.present ? "" : " (선량 격자 없음, 처방 균일 가정)"}{o.ebrt.phases.map((p: any) => p.technique || p.position ? `, ${p.technique || "기법 미상"}${p.n_beams ? ` ${p.n_beams}문` : ""}, 자세 ${p.position || "미상"}${/^..P$/.test(p.position) ? " (엎드림)" : ""}` : "").join("")}</>],
        ["BT", <BtCourse key="bt" o={o} rp={d.plan_info?.bt} />],
        ["이번 계획", `${o.bt.isotope}, dwell ${o.bt.n_dwells}개 / 카테터 ${o.bt.channels.length}개, 처방 ${fmt(o.bt.prescription_gy)} Gy`],
        ...(t0 ? [["채널별 시간", <ChannelShare key="cs" channelOf={o.bt.channel_of} t0={t0} t1={tp} sk={o.bt.air_kerma_strength_U} />] as [string, ReactNode]] : []),
        ...(planDays(d.plan_info) != null ? [["계획 간격", <>EBRT 계획일부터 BT 계획일까지 <b className={cn("font-semibold", d.protocol?.ott_max_days && planDays(d.plan_info)! > d.protocol.ott_max_days && "text-red-600 dark:text-red-400")}>{planDays(d.plan_info)}일</b>{d.protocol?.ott_max_days ? ` (프로토콜: 전체 치료기간 ${d.protocol.ott_max_days}일 이내)` : ""}</>] as [string, ReactNode]] : []),
        ["판정 기준", `${o.config_version} #${o.config_hash}`],
      ]} />
      {t0 && <Fold title="카테터별 시간과 TRAK"><ChannelTable channelOf={o.bt.channel_of} t0={t0} t1={tp} sk={o.bt.air_kerma_strength_U} labels={d.plan_info?.bt?.channels} protocol={d.protocol} /></Fold>}
      {o.registration?.mode && (() => {
        const used = o.registration.mode === "rigid" ? "rigid" : o.registration.mode === "identity" || o.registration.mode === "manual" ? "" : "deformable", want = S.health?.settings?.registration || "rigid"
        return used && used !== want ? <Note tone="info">이 케이스는 {used === "rigid" ? "강체" : "변형"} 정합으로 계산돼 있습니다. 지금 설정({want === "rigid" ? "강체" : "변형"})을 적용하려면 "정합부터 다시 계산"을 누르십시오.</Note> : null
      })()}
      {Object.keys(reg).length > 0 && <Fold title={`정합 품질 (${o.registration?.mode || ""})${(o.registration?.flagged || []).length ? ` · 어긋남 큰 구조물 ${o.registration.flagged.length}개` : ""}`}>
        <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
          <thead><tr><th className={th}>구조물</th><th className={th}>DSC 강체</th><th className={th}>DSC 변형</th><th className={th}>HD95 mm</th></tr></thead>
          <tbody>{Object.entries(reg).map(([n, q]: [string, any]) => <tr key={n} className={cn("border-t", (o.registration?.flagged || []).includes(n) && "bg-amber-500/10")}><td className={td}>{n}{q.role === "holdout" ? " (검증용)" : ""}{(o.registration?.flagged || []).includes(n) ? " — 어긋남 큼" : ""}</td><td className={td}>{fmt(q.dsc_rigid, 2)}</td><td className={td}>{fmt(q.dsc, 2)}</td><td className={td}>{fmt(q.hd95_mm)}</td></tr>)}</tbody>
        </table></div>
        <div className="mt-2 text-[0.8rem] leading-relaxed text-muted-foreground">{(o.registration?.summary || []).map((x: string, i: number) => <div key={i}>{x}</div>)}</div>
      </Fold>}
    </Block>}

    {o && <TpsCheck key={`${d.case}/${d.fraction}/${o.prepared_at}`} r={d.tps_check} />}


    {P && <Block fold="llm"
      title={<span className="flex items-center gap-2"><Sparkles className="size-4 text-primary" />LLM 조정 결과</span>}
      right={P.status === "proposed" ? <Pill tone="pass">조정안 있음</Pill> : P.status === "infeasible" ? <Pill tone="reject">해를 찾지 못함</Pill> : <Pill>초기안만</Pill>}>
      {P.status === "proposed" && <Note tone="ok">가드를 통과한 조정안이 있습니다. 아래에서 검토한 뒤 확정하십시오.</Note>}
      {P.status === "infeasible" && <Note tone="bad">모든 제약을 동시에 만족하는 dwell time을 찾지 못했습니다. 아래 선택지를 보고 판단하십시오.</Note>}
      {P.status === "initial_only" && <Note>가드를 통과한 조정안을 만들지 못했습니다. 초기안만 있습니다.</Note>}
      <KV rows={[
        ["방식 / 모델", `${P.arm} / ${P.model}`],
        ["소요", `${fmt(P.timing?.total_s)} s, LLM 호출 ${P.attempts.reduce((a: number, x: any) => a + (x.llm_calls || 0), 0)}회, 영상 ${P.timing?.n_images_sent ?? 0}장`],
        ...(P.tools?.enabled ? [["계획 조회 도구", P.tools.unsupported ? "미리 조회한 결과만 사용 (이 모델·서버는 도구 호출을 받지 않음)" : `미리 조회한 결과 사용, 모델이 직접 부른 도구 ${P.tools.n_calls}회`] as [string, ReactNode]] : []),
        ...(P.audit && P.audit.n_numbers != null ? [["수치 대조", `모델이 언급한 수치 ${P.audit.n_numbers}개 중 근거 없는 것 ${P.audit.n_unmatched ?? 0}개`] as [string, ReactNode]] : []),
      ]} />
      {P.arm !== "rule" && !P.attempts.some((x: any) => x.llm_calls) && <Note tone="info">첫 최적화 결과가 모든 목표를 충족해 모델을 호출하지 않았습니다. 이 조정안은 누적 EQD2 목표에 맞춘 최적화기 결과입니다.</Note>}
      {(P.feasibility?.options || []).length > 0 && <div className="mt-2 space-y-2">{P.feasibility.options.map((x: any, i: number) =>
        <div key={i} className="rounded-lg border p-3 text-sm">
          <div className="flex items-center justify-between gap-2"><span className="font-medium">{x.name}</span><span className="flex items-center gap-2"><VerdictPill guard={x.guard} />
            <Button size="sm" variant="outline" onClick={() => { setEdited(x.dwell_times); validateEdited() }}>편집안으로</Button></span></div>
          <p className="mt-1 text-muted-foreground">{x.description}</p><Reasons guard={x.guard} />
        </div>)}</div>}
      <ChangeSummary gi={gi} gp={gp} reasoning={P.reasoning} />
      {(P.tools?.calls || []).length > 0 && <Fold title={`모델이 부른 도구 (${P.tools.calls.length}회)`}>
        <div className="space-y-2">{P.tools.calls.map((c: any, i: number) => <div key={i} className="rounded-lg border p-3 text-[0.85rem]">
          <div className="font-medium">{i + 1}. {TOOL_NAME[c.tool] || c.tool}</div>
          {(c.arguments?.adjustments || []).length > 0 && <div className="mt-1 tabular-nums text-muted-foreground">{c.arguments.adjustments.map((a: any) => `${a.structure}.${a.field} = ${a.value}`).join(", ")}</div>}
          <pre className="mt-1.5 whitespace-pre-wrap break-words font-sans leading-relaxed text-muted-foreground">{c.result}</pre>
        </div>)}</div>
        <p className="mt-2 text-[0.8rem] leading-relaxed text-muted-foreground">도구는 계산과 미리 돌려 보기만 합니다. 여기서 본 결과는 확정이 아니며, 최종 조정안은 가드가 dwell time에서 다시 계산해 판정합니다.</p>
      </Fold>}
      {P.arm === "vlm" && (P.sent_images || []).length > 0 &&
        <Fold title={`모델이 본 영상 (호출 ${P.sent_images.length}회, ${P.sent_images.length * 2}장)`}>
          <SentImages key={P.created} rows={P.sent_images} version={P.created || ""} />
        </Fold>}
      {P.arm === "vlm" && !(P.sent_images || []).length && P.attempts.some((x: any) => x.llm_calls) &&
        <p className="mt-2 text-[0.8rem] text-muted-foreground">이 조정안은 영상 기록 기능이 생기기 전에 계산돼, 모델이 본 영상이 저장돼 있지 않습니다. "LLM dwell time 조정 실행"을 다시 누르면 저장됩니다.</p>}
    </Block>}

    <WarningBox groups={[
      ["계획 검증", (gp || gi)?.warnings || []],
      ["데이터 · 정합", o?.notes || []],
      ["LLM 처리", (P?.notes || []).filter((x: string) => !(o?.notes || []).includes(x))],   // lines that duplicate the data/registration cautions appear only once
    ]} />

    {t0 && o && (d.safety?.proposed || S.editedGuard?.safety) && <Block fold="safety" title="Dwell time 변경 안전 점검"
      right={<span className="flex items-center gap-2 text-[0.85rem] text-muted-foreground">{S.editedGuard?.safety ? "편집안" : "조정안"}<LevelPill level={(S.editedGuard?.safety || d.safety.proposed).level} /></span>}>
      <SafetyList safety={S.editedGuard?.safety || d.safety.proposed} />
      <p className="mt-2 text-[0.8rem] leading-relaxed text-muted-foreground">선량 판정과 별개로, 초기안에 견주어 시간이 지나치게 바뀌지 않았는지 봅니다. "기준 초과"이면 확정할 때 사유를 적어야 합니다. 기준값은 설정 파일의 safety 절에서 바꿉니다.</p>
    </Block>}

    {t0 && o && S.edited && <Block fold="edit" title="Dwell time (초) · 편집" right={ge ? <span className="flex items-center gap-2 text-[0.85rem] text-muted-foreground">편집안<VerdictPill guard={ge} /></span> : undefined}>
      <p className="mb-2 text-[0.8rem] text-muted-foreground">위치와 카테터는 원본 그대로이고 시간만 바뀝니다. 편집안 칸을 고쳐 직접 계획을 만들 수 있습니다. 노란 줄은 안전 점검에서 표시된 위치, 굵은 테두리는 초기안과 다른 편집값입니다.</p>
      <div className="max-h-72 overflow-auto rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
        <thead><tr>{["#", "카테터", "초기안", "조정안", "변화", "편집안"].map((x) => <th key={x} className={th}>{x}</th>)}</tr></thead>
        <tbody>
          {t0.map((t, i) => { const dv = tp ? tp[i] - t : null
            const fl = ((S.editedGuard?.safety || d.safety?.proposed)?.items || []).some((it: any) => it.level !== "ok" && (it.positions || []).includes(i + 1))
            return <tr key={i} className={cn("border-t", fl && "bg-amber-500/10")}><td className={td}>{i + 1}</td><td className={td}>{o.bt.channel_of[i]}</td><td className={td}>{fmt(t)}</td><td className={td}>{tp ? fmt(tp[i]) : "–"}</td>
              <td className={cn(td, dv === null || Math.abs(dv) <= 0.05 ? "text-muted-foreground" : dv > 0 ? "text-orange-500" : "text-sky-500")}>{dv === null ? "–" : (dv > 0 ? "+" : "") + fmt(dv)}</td>
              <td className={td}><input type="number" min={0} step={0.1} key={`${S.editedRev}`} defaultValue={fmt(S.edited![i])}
                onChange={(e) => { Store.edited![i] = Math.max(0, parseFloat(e.target.value) || 0); Store.editSeq++; Store.editedGuard = null; Store.editedMsg = "편집안이 바뀌었습니다. 검증을 다시 누르십시오."; emit() }}
                className={cn("h-6 w-16 rounded-md border bg-background px-1 text-right outline-none focus-visible:border-ring dark:bg-input/30", Math.abs(S.edited![i] - t) >= 0.05 ? "border-2 border-primary font-semibold" : "border-input")} /></td></tr> })}
          <tr className="border-t bg-muted/50 font-medium"><td className={td} colSpan={2}>합계</td><td className={td}>{fmt(sum(t0))}</td><td className={td}>{tp ? fmt(sum(tp)) : "–"}</td><td className={td}>{tp ? fmt(sum(tp) - sum(t0)) : "–"}</td><td className={td}>{fmt(sum(S.edited))}</td></tr>
        </tbody></table></div>
      <div className="mt-2.5 flex flex-wrap gap-2">
        <Button size="sm" variant="outline" disabled={!tp} onClick={() => tp && setEdited(tp)}>조정안으로 채우기</Button>
        <Button size="sm" variant="outline" onClick={() => setEdited(t0)}>초기안으로 채우기</Button>
        <Button size="sm" disabled={busy} onClick={validateEdited}>편집안 검증, 선량 갱신</Button>
      </div>
      {S.editedMsg && <div className="mt-1.5 text-[0.8rem] text-muted-foreground">{S.editedMsg}</div>}
    </Block>}



    {t0 && o && <ConfirmBlock key={`${d.case}/${d.fraction}`} d={d} busy={busy} />}

    <Block fold="log" title="처리 기록"><pre className="max-h-56 overflow-auto rounded-lg bg-muted p-2.5 font-mono text-[0.85rem] leading-relaxed whitespace-pre-wrap">{(st.log || []).join("\n")}</pre></Block>
  </div>
}

/** Dwell time share per channel and TRAK. Used to check the vaginal-side source share (30~40% or less) of protocol Table 10.2. */
function ChannelShare({ channelOf, t0, t1, sk }: { channelOf: number[]; t0: number[]; t1?: number[] | null; sk: number }) {
  const share = (t: number[]) => { const by = new Map<number, number>(); t.forEach((v, i) => by.set(channelOf[i], (by.get(channelOf[i]) || 0) + v)); const tot = t.reduce((a, b) => a + b, 0) || 1
    return { tot, text: [...by.entries()].sort((a, b) => a[0] - b[0]).map(([c, v]) => `${c}번 ${Math.round(100 * v / tot)}%`).join(", ") } }
  const trak = (tot: number) => (sk * tot / 3600 * 1e-4).toFixed(3)
  const a = share(t0), b = t1 ? share(t1) : null
  return <span>초기안 {a.text} (TRAK {trak(a.tot)} cGy·m²){b && <><br />조정안 {b.text} (TRAK {trak(b.tot)} cGy·m²)</>}</span>
}

const METRIC = (r: any) => `${r.structure} ${String(r.metric).replace("_Gy", "").replace("cm3", "cm³")}`
const STATUS: Record<string, string> = { ok: "충족", warn_aim: "aim 미충족", reject_limit: "limit 위반" }

/** What changed through the adjustment and why. A summary built from the table figures (always in Korean) + the model's last explanation. */
function ChangeSummary({ gi, gp, reasoning }: { gi: any; gp: any; reasoning: string[] }) {
  const before = new Map<string, any>((gi?.rows || []).map((r: any) => [`${r.structure}.${r.metric}`, r]))
  const changes = (gp?.rows || []).map((r: any) => ({ r, b: before.get(`${r.structure}.${r.metric}`) }))
    .filter(({ r, b }: any) => b && r.total_eqd2 != null && b.total_eqd2 != null && (r.status !== b.status || b.status !== "ok" || Math.abs(r.total_eqd2 - b.total_eqd2) >= 3))
  const cause = (gi?.rows || []).filter((r: any) => r.status === "reject_limit").map(METRIC)
  const korean = (s: string) => (s.match(/[가-힣]/g) || []).length >= s.replace(/\s/g, "").length * 0.3
  const last = [...reasoning].reverse().find((x) => x && korean(x)), nOther = reasoning.length - (last ? 1 : 0)
  if (!changes.length && !reasoning.length) return null
  return <div className="mt-3">
    <h4 className="mb-2 text-[0.95rem] font-semibold text-primary">변경 이유</h4>
    {gp && <p className="mb-2 text-[0.95rem] leading-relaxed">
      {cause.length ? <>초기안이 <b className="text-red-600 dark:text-red-400">{cause.join(", ")}</b>의 limit을 지키지 못해 dwell time을 다시 배분했습니다.</>
        : <>초기안은 limit을 모두 지켰고, aim에 더 가깝게 맞추려고 dwell time을 다시 배분했습니다.</>}
    </p>}
    {changes.length > 0 && <ul className="space-y-1 text-[0.95rem]">{changes.map(({ r, b }: any) =>
      <li key={METRIC(r)} className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-medium">{METRIC(r)}</span>
        <span>{fmt(b.total_eqd2)} → {fmt(r.total_eqd2)} Gy</span>
        <span className={cn("text-sm", r.status === "ok" ? "text-emerald-600 dark:text-emerald-400" : r.status === "warn_aim" ? "text-amber-600 dark:text-amber-400" : "text-red-600 dark:text-red-400")}>
          {b.status === r.status ? STATUS[r.status] || r.status : `${STATUS[b.status] || b.status} → ${STATUS[r.status] || r.status}`}</span>
      </li>)}</ul>}
    {last && <div className="mt-3 rounded-xl border border-primary/30 bg-primary/[0.07] px-4 py-3 text-[0.95rem] leading-relaxed"><div className="mb-1 text-sm font-medium text-primary">모델의 설명</div>{last}</div>}
    {nOther > 0 && <Fold title={`${last ? "이전 반복의 설명" : "모델 원문 (한글이 아닌 응답)"} ${nOther}개`}>
      <div className="space-y-1.5">{reasoning.filter((x) => x !== last).map((x, i) => <div key={i} className="rounded-lg bg-muted/60 px-3 py-2 text-sm leading-relaxed text-muted-foreground">{x}</div>)}</div>
    </Fold>}
  </div>
}

/** Box that collects warnings only. limit violations (red text) stay below the validation table as they are. */
function WarningBox({ groups }: { groups: [string, string[]][] }) {
  const g = groups.filter(([, list]) => list.length), n = g.reduce((a, [, list]) => a + list.length, 0)
  const [o, toggle] = useFold("warn")
  if (!n) return null
  return <section className="panel mb-3 border-amber-500/50 bg-amber-500/[0.06] px-5 py-3">
    <button type="button" onClick={toggle} aria-expanded={o} className="flex w-full items-center gap-1.5 text-left text-[0.95rem] font-semibold tracking-tight text-amber-700 dark:text-amber-300">
      <ChevronRight className={cn("size-4 shrink-0 transition-transform", o && "rotate-90")} /><TriangleAlert className="size-4" />경고 {n}건
      <span className="ml-auto text-[0.85rem] font-normal opacity-80">{g.map(([title, list]) => `${title} ${list.length}`).join(" · ")}</span></button>
    {o && g.map(([title, list]) => <div key={title} className="mt-3">
      <div className="mb-1 text-sm font-medium text-muted-foreground">{title}</div>
      <ul className="list-disc space-y-1 pl-5 text-[0.95rem] leading-relaxed text-amber-700 dark:text-amber-200">{list.map((x, i) => <li key={i}>{x}</li>)}</ul>
    </div>)}
  </section>
}

/** Full-screen DVH. Appears only when the "DVH" button is pressed (not shown by default). */
function DvhSheet({ d, onClose }: { d: any; onClose: () => void }) {
  const P = d.plan, o = d.overview, has = !!P?.proposed
  const [show, setShow] = useState<"initial" | "proposed" | "both">(has ? "proposed" : "initial")
  useEffect(() => { const k = (e: KeyboardEvent) => { if (e.key === "Escape") onClose() }; window.addEventListener("keydown", k); return () => window.removeEventListener("keydown", k) }, [onClose])
  const version = P?.created || o.prepared_at
  const tabs: ["initial" | "proposed" | "both", string][] = [["initial", "초기안"], ["proposed", "LLM 조정안"], ["both", "나란히"]]
  const plans = ([["initial", "초기안"], ["proposed", "LLM 조정안"]] as const).filter(([k]) => show === "both" || show === k)
  return <div className="fixed inset-0 z-50 flex items-start justify-center overflow-auto bg-black/55 p-6" onClick={onClose}>
    <div className="panel w-full max-w-[min(96vw,120rem)] bg-background p-6" onClick={(e) => e.stopPropagation()}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div><h2 className="text-xl font-semibold tracking-tight">DVH</h2>
          <p className="mt-1 text-sm text-muted-foreground">{planLabel(d.fraction, d.plan_info?.bt?.fractions_planned || o?.course?.planned_fractions)} / 1 fx 선량의 DVH. 점선은 planning aim, 실선은 limit을 fraction 선량으로 바꾼 값입니다.</p></div>
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg bg-muted p-1">
            {tabs.map(([k, t]) => <button key={k} disabled={k !== "initial" && !has} onClick={() => setShow(k)}
              className={cn("rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors disabled:opacity-40", show === k ? "bg-background text-foreground shadow-sm dark:bg-white/12" : "text-muted-foreground hover:text-foreground")}>{t}</button>)}
          </div>
          <Button size="sm" variant="ghost" onClick={onClose} aria-label="닫기"><X /></Button></div>
      </div>
      {!has && <p className="mt-3 text-sm text-muted-foreground">LLM 조정안이 계산되면 조정안과 나란히 볼 수 있습니다.</p>}
      <div className={cn("mt-4 grid gap-4", show === "both" && "xl:grid-cols-2")}>
        {plans.map(([k, t]) => <figure key={k} className="min-w-0">
          <figcaption className="mb-1.5 text-sm font-medium text-muted-foreground">{t}</figcaption>
          <DvhImage key={`${d.case}/${d.fraction}/${version}/${k}`} plan={k} label={t} version={version} />
        </figure>)}
      </div>
    </div>
  </div>
}

/** In vlm mode, page through the images actually sent to the model in call order (1 dose map + 1 DVH per call) */
function SentImages({ rows, version }: { rows: any[]; version: string }) {
  const [i, setI] = useState(0), [zoom, setZoom] = useState("")
  const r = rows[Math.min(i, rows.length - 1)]
  const url = (name: string) => `${fxPath("/sent/" + name)}?token=${encodeURIComponent(Store.token)}&v=${encodeURIComponent(version)}`
  const shots: [string, string][] = [["예상 총 EQD2 지도 (표적을 지나는 단면)", r.slices], ["이번 fraction의 DVH", r.dvh]]
  return <div>
    <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
      <Button size="sm" variant="outline" disabled={i <= 0} onClick={() => setI(i - 1)}>이전</Button>
      <span className="tabular-nums">호출 {r.call} / {rows.length}</span>
      <Button size="sm" variant="outline" disabled={i >= rows.length - 1} onClick={() => setI(i + 1)}>다음</Button>
      <span className="text-muted-foreground">가드 시도 {r.attempt}번째{r.call === 1 ? " · 첫 최적화 결과" : " · 직전 제안을 반영한 계획"}</span>
    </div>
    <div className="space-y-2">{shots.map(([t, name]) => <figure key={name} className="min-w-0">
      <figcaption className="mb-1 text-[0.8rem] text-muted-foreground">{t}</figcaption>
      <button type="button" className="block w-full cursor-zoom-in" onClick={() => setZoom(name)} title="크게 보기">
        <img className="mx-auto w-full rounded-lg border bg-white" src={url(name)} alt={`호출 ${r.call} ${t}`} loading="lazy" /></button>
    </figure>)}</div>
    <p className="mt-2 text-[0.8rem] leading-relaxed text-muted-foreground">모델에 보낸 그림 그대로입니다. 호출할 때마다 그 시점 계획으로 다시 그려 보냅니다. 모델은 이 그림을 공간적 판단에만 쓰고, 수치는 함께 받은 표를 쓰도록 지시받습니다. 그림을 누르면 크게 보입니다.</p>
    {zoom && <div className="fixed inset-0 z-50 flex cursor-zoom-out items-center justify-center bg-black/80 p-6" onClick={() => setZoom("")}>
      <img className="max-h-full max-w-full rounded-lg bg-white" src={url(zoom)} alt="모델이 본 영상 (확대)" /></div>}
  </div>
}

function DvhImage({ plan, label, version }: { plan: string; label: string; version: string }) {
  const [failed, setFailed] = useState(false)
  const src = `${fxPath("/dvh.png")}?plan=${plan}&token=${encodeURIComponent(Store.token)}&v=${encodeURIComponent(version)}`
  return failed
    ? <Note tone="bad">{label} DVH 그림을 불러오지 못했습니다. "정합부터 다시 계산"을 누르면 다시 만들어집니다.</Note>
    : <img className="mx-auto max-h-[80vh] w-full rounded-lg bg-white object-contain" src={src} alt={`${label} DVH`} onError={() => setFailed(true)} />
}
/** Number of fractions and total dose of the BT plan. Also shows whether they match the values written in the RTPLAN (RP). */
function BtCourse({ o, rp }: { o: any; rp: any }) {
  const n = o.course.planned_fractions, rx = o.bt.prescription_gy, done = o.delivered?.length || 0
  const same = rp && rp.fractions_planned === n && (rp.fraction_dose_gy == null || Math.abs(rp.fraction_dose_gy - rx) < 0.01)
  return <><b className="font-semibold text-primary">BT 계획 {n} fx × {fmt(rx)} Gy = 총 {fmt(n * rx)} Gy</b>{done > 0 ? `, ${done} fx 완료` : ""}
    {rp?.fractions_planned ? same
      ? <span className="ml-2 text-[0.85em] text-emerald-600 dark:text-emerald-400">RTPLAN과 일치</span>
      : <span className="ml-2 text-[0.85em] text-amber-600 dark:text-amber-400">RTPLAN에는 {rp.fractions_planned} fx{rp.fraction_dose_gy ? ` × ${fmt(rp.fraction_dose_gy)} Gy` : ""}</span> : null}</>
}

/** Result of recomputing the TPS-calculated dose with the in-house TG-43 engine and comparing */
function TpsCheck({ r }: { r: any }) {
  const [data, setData] = useState<any>(r), [err, setErr] = useState("")
  useEffect(() => {
    if (r) { setData(r); return }
    let live = true
    api(fxPath("/tps-check")).then((x) => { if (live) setData(x) }).catch((e) => { if (live) setErr(e.message) })
    return () => { live = false }
  }, [r])
  if (err) return <Block fold="tps" title="TPS 선량 검증 (TG-43)"><Note tone="bad">{err}</Note></Block>
  if (!data) return <Block fold="tps" title="TPS 선량 검증 (TG-43)"><p className="text-sm text-muted-foreground">TG-43으로 다시 계산하는 중…</p></Block>
  const tol = data.tolerance || {}, dist = data.distribution
  const tone = data.status === "pass" ? "pass" : data.status === "none" ? "none" : "reject"
  const diff = (x: number, ok: boolean, gated = true) => <td className={cn(td, !ok && gated && "bg-red-500/12 font-semibold text-red-600 dark:text-red-400", !gated && "text-muted-foreground")}>{x > 0 ? "+" : ""}{fmt(x, 2)} %</td>
  const worst = Math.max(0, ...(data.points || []).map((p: any) => Math.abs(p.diff_pct)), ...(data.structures || []).flatMap((s: any) => s.metrics.filter((m: any) => m.gated).map((m: any) => Math.abs(m.diff_pct))))
  return <Block fold="tps" title="TPS 선량 검증 (TG-43)" right={<Pill tone={tone}>{data.status === "pass" ? "TPS와 일치" : data.status === "none" ? "비교할 TPS 선량 없음" : "차이 있음"}</Pill>}>
    {data.status !== "none" && data.status !== "error" && <p className="text-sm leading-relaxed text-muted-foreground">
      같은 RTPLAN을 선원 자료 {data.source_model || "–"}로 다시 계산했습니다 (S<sub>K</sub> {fmt(data.sk_u, 0)} U). 가장 큰 차이 {fmt(worst, 2)} %{dist ? `, 선량 분포 평균 ${dist.mean_diff_pct > 0 ? "+" : ""}${fmt(dist.mean_diff_pct, 2)} %` : ""}.</p>}
    {dist && <KV rows={[["선량 분포", <>{fmt(dist.range_gy[0])}–{fmt(dist.range_gy[1])} Gy 범위 {dist.n_points.toLocaleString()}점 중 ±{tol.local_tolerance_pct} % 안 <b className={cn(!dist.ok && "text-red-500")}>{fmt(dist.within_tolerance)} %</b> (±2 % 안 {fmt(dist.within_2pct)} %, 95 % 지점 차이 {fmt(dist.p95_abs_diff_pct, 2)} %)</>]]} />}
    {(data.points?.length > 0 || data.structures?.length > 0) && <Fold title={`점 선량 ${data.points.length}개 · DVH 지표 (허용 ±${tol.point_tolerance_pct} % / ±${tol.dvh_tolerance_pct} %)`} open={data.status === "fail"}>
      <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
        <thead><tr><th className={th}>항목</th><th className={th}>TPS Gy</th><th className={th}>TG-43 Gy</th><th className={th}>차이</th></tr></thead>
        <tbody>
          {data.points.map((p: any) => <tr key={p.name} className="border-t"><td className={td}>점 {p.name}</td><td className={td}>{fmt(p.tps_gy, 2)}</td><td className={td}>{fmt(p.calc_gy, 2)}</td>{diff(p.diff_pct, p.ok)}</tr>)}
          {data.structures.flatMap((s: any) => s.skipped
            ? [<tr key={s.name} className="border-t"><td className={td}>{s.name}</td><td className={cn(td, "text-left text-muted-foreground")} colSpan={3}>{s.skipped}</td></tr>]
            : s.metrics.map((m: any) => <tr key={s.name + m.metric} className="border-t"><td className={td}>{s.name} {m.metric}{s.partial ? " *" : ""}{m.gated ? "" : " (참고)"}</td><td className={td}>{fmt(m.tps_gy, 2)}</td><td className={td}>{fmt(m.calc_gy, 2)}</td>{diff(m.diff_pct, m.ok, m.gated)}</tr>))}
        </tbody></table></div>
      {data.volumes?.length > 0 && <div className="mt-2 overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
        <thead><tr><th className={th}>구조물 부피</th><th className={th}>윤곽 cm³</th><th className={th}>계산 격자 cm³</th><th className={th}>차이</th></tr></thead>
        <tbody>{data.volumes.map((v: any) => <tr key={v.name} className="border-t"><td className={td}>{v.name}{v.gated ? "" : " (참고)"}</td><td className={td}>{fmt(v.contour_cm3, 1)}</td><td className={td}>{fmt(v.grid_cm3, 1)}</td>{diff(v.diff_pct, v.ok, v.gated)}</tr>)}</tbody></table></div>}
      {data.structures.some((s: any) => s.partial) && <p className="mt-2 text-[0.8rem] text-muted-foreground">* TPS 선량 격자가 장기 전체를 덮지 않아, 격자 밖(저선량) 부분은 TG-43 값으로 채워 비교했습니다. 가장 선량이 높은 2 cm³는 격자 안에 있습니다.</p>}
    </Fold>}
    {(data.notes || []).map((n: string, i: number) => <p key={i} className="mt-2 text-sm text-muted-foreground">{n}</p>)}
  </Block>
}

function Empty({ children }: { children: ReactNode }) {
  return <p className="panel p-6 text-base leading-relaxed text-muted-foreground">{children}</p>
}
