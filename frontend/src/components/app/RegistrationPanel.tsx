// Registration review: visually check the automatic registration (BT CT ↔ EBRT CT) and, if needed, add a rigid translation/rotation by hand and save it.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Check as CheckIcon, Minus, Plus, RotateCcw, Save, Trash2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { cn } from "@/lib/utils"
import { S, api, fmt, planLabel, refreshCases, useStore } from "@/lib/store"
import { Check, Note, Pill } from "./common"

type Params = { t: number[]; r: number[] }
type Plane = "ax" | "co" | "sa"
const ZERO: Params = { t: [0, 0, 0], r: [0, 0, 0] }
const isZero = (p: Params) => [...p.t, ...p.r].every((v) => Math.abs(v) < 1e-6)
const WINDOWS: Record<string, [number, number, string]> = { soft: [40, 400, "연부조직"], bone: [400, 1800, "뼈"] }
const MODES: [string, string][] = [["blend", "섞기"], ["checker", "바둑판"], ["color", "색 구분"], ["bt", "BT CT만"], ["ebrt", "EBRT CT만"]]
const REVIEW: Record<string, [string, string]> = { approved: ["자동 승인", "pass"], manual: ["수동 정합", "busy"] }
// Tolerance levels recommended by TG-132 (on the order of contour/voxel size): DSC of about 0.8 or more, mean surface distance within about 3 mm
const DSC_OK = 0.8, MDA_OK = 3

function ReviewPill({ status }: { status?: string | null }) {
  const r = status ? REVIEW[status] : null
  return r ? <Pill tone={r[1]} className={status === "manual" ? "animate-none" : ""}>{r[0]}</Pill> : <Pill tone="pass_with_warnings">미확인</Pill>
}

/** A single plane. Draws the BT CT and EBRT CT overlaid. Dragging moves the EBRT image within that plane; clicking moves the crosshair to that point. */
function Slice({ title, bt, eb, nu, nv, aspect, widthMm, flip, mode, alpha, win, cross, shift, onDrag, onWL, onPick, onWheel }: {
  title: string; bt: Int16Array | null; eb: Int16Array | null; nu: number; nv: number; aspect: number; widthMm: number; flip: boolean
  mode: string; alpha: number; win: [number, number]; cross: [number, number]
  shift: [number, number]            // amount (pixels) by which the EBRT image is drawn pre-shifted while waiting for the server response
  onWL: (dLevel: number, dWidth: number) => void
  onDrag: (du_mm: number, dv_mm: number) => void; onPick: (fu: number, fv: number) => void; onWheel: (d: number) => void
}) {
  const cv = useRef<HTMLCanvasElement>(null), drag = useRef<{ x: number; y: number; moved: boolean; wl: boolean } | null>(null)
  const acc = useRef({ x: 0, y: 0, raf: 0 }), cb = useRef({ onDrag, onWL }); cb.current = { onDrag, onWL }
  const su = shift[0], sv = shift[1]
  useEffect(() => {
    const c = cv.current
    if (!c || !bt || !eb || bt.length !== nu * nv) return
    c.width = nu; c.height = nv
    const g = c.getContext("2d")!, im = g.createImageData(nu, nv), q = im.data
    const lo = win[0] - win[1] / 2, sc = 255 / win[1], B = Math.max(8, Math.round(nu / 10))
    const lv = (v: number) => { const x = (v - lo) * sc; return x < 0 ? 0 : x > 255 ? 255 : x }
    for (let w = 0, n = 0; w < nv; w++) {
      const row = (flip ? nv - 1 - w : w) * nu, we = w - sv, rowE = we < 0 || we >= nv ? -1 : (flip ? nv - 1 - we : we) * nu
      for (let u = 0; u < nu; u++, n++) {
        const ue = u - su
        const a = lv(bt[row + u]), b = rowE < 0 || ue < 0 || ue >= nu ? 0 : lv(eb[rowE + ue])
        let r: number, gg: number, bl: number
        if (mode === "color") { r = b; gg = a; bl = b }                       // BT green, EBRT magenta: grey where they match
        else {
          const x = mode === "bt" ? a : mode === "ebrt" ? b : mode === "checker" ? (((u / B) | 0) + ((w / B) | 0)) % 2 ? b : a : (1 - alpha) * a + alpha * b
          r = gg = bl = x
        }
        q[4 * n] = r; q[4 * n + 1] = gg; q[4 * n + 2] = bl; q[4 * n + 3] = 255
      }
    }
    g.putImageData(im, 0, 0)
  }, [bt, eb, nu, nv, flip, mode, alpha, win, su, sv])
  useEffect(() => {   // scroll through slices with the wheel (passive: false so the page does not scroll along)
    const c = cv.current; if (!c) return
    const h = (e: WheelEvent) => { e.preventDefault(); onWheel(e.deltaY > 0 ? -1 : 1) }
    c.addEventListener("wheel", h, { passive: false }); return () => c.removeEventListener("wheel", h)
  }, [onWheel])
  return <figure className="min-w-0">
    <figcaption className="mb-1.5 flex items-center justify-between text-[0.85rem] text-muted-foreground"><span className="font-medium text-foreground">{title}</span></figcaption>
    {/* All three planes get square cells of the same size. The image is centred inside, keeping its aspect ratio */}
    <div className="flex aspect-square items-center justify-center overflow-hidden rounded-lg bg-black">
    <div className="relative" style={{ aspectRatio: String(aspect), ...(aspect >= 1 ? { width: "100%" } : { height: "100%" }) }}>
      <canvas ref={cv} className="absolute inset-0 size-full cursor-move touch-none select-none"
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, moved: false, wl: e.button === 2 }; e.currentTarget.setPointerCapture(e.pointerId) }}
        onPointerMove={(e) => {
          const d = drag.current; if (!d) return
          const dx = e.clientX - d.x, dy = e.clientY - d.y
          if (!d.moved && Math.hypot(dx, dy) < 3) return
          d.moved = true; d.x = e.clientX; d.y = e.clientY
          const mm = d.wl ? 1 : widthMm / e.currentTarget.getBoundingClientRect().width      // how many mm one screen px is (same horizontally and vertically)
          const A = acc.current, wl = d.wl
          A.x += dx * mm; A.y += dy * mm
          if (!A.raf) A.raf = requestAnimationFrame(() => {       // apply only once per screen refresh
            const { x, y } = A; A.x = A.y = A.raf = 0
            if (wl) cb.current.onWL(-y * 2, x * 4); else cb.current.onDrag(x, y)
          })
        }}
        onPointerUp={(e) => {
          const d = drag.current; drag.current = null
          if (d && !d.moved && !d.wl) { const r = e.currentTarget.getBoundingClientRect(); onPick((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height) }
        }}
        />
      {(!bt || !eb) && <div className="absolute inset-0 flex items-center justify-center text-sm text-neutral-400">불러오는 중…</div>}
      <span className="pointer-events-none absolute inset-y-0 w-px bg-sky-400/60" style={{ left: `${cross[0] * 100}%` }} />
      <span className="pointer-events-none absolute inset-x-0 h-px bg-sky-400/60" style={{ top: `${cross[1] * 100}%` }} />
    </div>
    </div>
  </figure>
}

function Stepper({ label, hint, value, step, unit, onChange }: { label: string; hint: string; value: number; step: number; unit: string; onChange: (v: number) => void }) {
  const [draft, setDraft] = useState<string | null>(null)
  const btn = "flex size-8 shrink-0 items-center justify-center rounded-md border transition-colors hover:bg-accent"
  return <div className="grid grid-cols-[1fr_auto] items-center gap-x-2 py-1">
    <div className="min-w-0"><div className="text-[0.9rem]">{label}</div><div className="truncate text-[0.75rem] text-muted-foreground">{hint}</div></div>
    <div className="flex items-center gap-1">
      <button type="button" className={btn} onClick={() => onChange(+(value - step).toFixed(2))} aria-label={`${label} 줄이기`}><Minus className="size-3.5" /></button>
      <input type="number" step={step} value={draft ?? String(value)} onFocus={(e) => { setDraft(String(value)); e.target.select() }} onBlur={() => setDraft(null)}
        onChange={(e) => { setDraft(e.target.value); const n = parseFloat(e.target.value); if (Number.isFinite(n)) onChange(n) }}
        className={cn("h-8 w-[4.5rem] rounded-md border bg-background px-1.5 text-right tabular-nums outline-none focus-visible:border-ring dark:bg-input/30", Math.abs(value) > 1e-6 ? "border-primary font-semibold text-primary" : "border-input")} />
      <button type="button" className={btn} onClick={() => onChange(+(value + step).toFixed(2))} aria-label={`${label} 늘리기`}><Plus className="size-3.5" /></button>
      <span className="w-7 text-[0.8rem] text-muted-foreground">{unit}</span>
    </div>
  </div>
}

/** Registration evaluation metrics. These are the values of the (saved) registration currently used for calculation. */
function Metrics({ m, error }: { m: any; error: string }) {
  const th = "bg-muted px-2 py-1.5 text-right font-medium text-muted-foreground first:text-left", td = "px-2 py-1.5 text-right whitespace-nowrap tabular-nums first:text-left"
  const good = "text-emerald-600 dark:text-emerald-400", warn = "text-amber-600 dark:text-amber-400"
  if (error) return <Note tone="info">{error}</Note>
  if (!m) return <p className="text-sm text-muted-foreground">지표 계산 중…</p>
  const names = Object.keys(m.structures || {}), mobile = new Set<string>(m.mobile || [])
  return <div>
    <div className="overflow-hidden rounded-lg border"><table className="w-full border-collapse text-[0.85rem]">
      <thead><tr><th className={th}>대상</th><th className={th}>DSC</th><th className={th}>MDA mm</th><th className={th}>HD95 mm</th><th className={th}>중심 거리 mm</th></tr></thead>
      <tbody>
        {m.bone_dsc != null && <tr className="border-t"><td className={td}>뼈 (골반)</td><td className={cn(td, "font-semibold", m.bone_dsc >= DSC_OK ? good : warn)}>{fmt(m.bone_dsc, 2)}</td>
          <td className={cn(td, "font-semibold", m.bone_mda_mm <= MDA_OK ? good : warn)}>{fmt(m.bone_mda_mm)}</td><td className={cn(td, "text-muted-foreground")}>–</td><td className={cn(td, "text-muted-foreground")}>–</td></tr>}
        {names.map((n) => { const v = m.structures[n], mob = mobile.has(n)
          return <tr key={n} className="border-t"><td className={td}>{n}{mob && <span className="ml-1 text-[0.75rem] text-muted-foreground">움직이는 장기</span>}{(m.holdout || []).includes(n) && <span className="ml-1 text-[0.75rem] text-muted-foreground">검증용</span>}</td>
            <td className={cn(td, v.dsc >= DSC_OK ? good : mob ? "text-muted-foreground" : warn)}>{fmt(v.dsc, 2)}</td>
            <td className={cn(td, v.mda_mm <= MDA_OK ? good : mob ? "text-muted-foreground" : warn)}>{fmt(v.mda_mm)}</td>
            <td className={td}>{fmt(v.hd95_mm)}</td><td className={td}>{v.centroid_mm == null ? "–" : fmt(v.centroid_mm)}</td></tr> })}
        {!names.length && m.bone_dsc == null && <tr className="border-t"><td className={cn(td, "text-muted-foreground")} colSpan={5}>EBRT와 BT에 공통으로 그린 구조물이 없어 계산할 지표가 없습니다.</td></tr>}
      </tbody></table></div>
    {m.jacobian && <p className="mt-2 text-[0.85rem]">변형 정합의 야코비 행렬식: 최소 <b className={cn("tabular-nums", m.jacobian.min > 0 ? good : "text-red-600 dark:text-red-400")}>{fmt(m.jacobian.min, 2)}</b>, 접힘(0 이하) <b className="tabular-nums">{fmt(m.jacobian.folding_pct, 2)} %</b> — 0 이하가 없어야 합니다.</p>}
    <div className="mt-2 space-y-1 text-[0.8rem] leading-relaxed text-muted-foreground">
      <p><b className="font-medium text-foreground">읽는 법.</b> DSC는 두 윤곽이 겹치는 비율(1이 완전 일치), MDA는 두 윤곽 표면 사이의 평균 거리, HD95는 그 거리의 95 백분위, 중심 거리는 두 윤곽 중심 사이의 거리입니다. 초록은 허용 수준 안입니다.</p>
      <p><b className="font-medium text-foreground">허용 수준 (AAPM TG-132).</b> DSC 약 0.8 이상, MDA 약 2–3 mm 이내(복셀·윤곽 불확실성 수준). 해부학적 표지점 오차(TRE)도 권고 지표이지만 표지점 입력이 없어 계산하지 않습니다. 방광·직장·장은 채워진 정도가 촬영마다 달라 강체 정합으로는 이 수준에 들지 않는 것이 흔하므로, <b className="font-medium text-foreground">뼈 지표와 영상</b>을 먼저 보십시오.</p>
      <p>지표는 {fmt(m.work_spacing_mm ?? 3, 0)} mm 격자에서 계산했습니다. 그보다 작은 차이는 구분되지 않습니다.</p>
      <p className="pt-1"><b className="font-medium text-foreground">근거.</b> ① Brock KK 외, AAPM TG-132 보고서, <i>Med Phys</i> 2017 (정합 검증 지표와 허용 수준). ② Latifi K 외, <i>J Appl Clin Med Phys</i> 2018 (TG-132 지표의 실제 적용). ③ Swamidas J 외, <i>Radiother Oncol</i> 2020;143:1–11 (자궁경부암 EBRT+BT: 강체 정합은 윤곽 대응에 충분하나, 변형 정합으로 선량을 누적하는 것은 아직 권하기 어렵다).</p>
    </div>
  </div>
}

export function RegistrationPanel({ onOpen }: { onOpen: (c: string, fx: number) => void }) {
  useStore()
  const cases: any[] = S.cases.filter((c: any) => c.fractions.length && (!S.only || c.id === S.only))
  const [sel, setSel] = useState<{ c: string; fx: number } | null>(() => S.sel ? { c: S.sel.case, fx: S.sel.fx } : null)
  const [info, setInfo] = useState<any>(null), [err, setErr] = useState(""), [metrics, setMetrics] = useState<any>(null), [mErr, setMErr] = useState("")
  const [p, setP] = useState<Params>(ZERO), [idx, setIdx] = useState({ k: 0, j: 0, i: 0 })
  const [mode, setMode] = useState("blend"), [alpha, setAlpha] = useState(0.5), [wl, setWl] = useState<[number, number]>([40, 400])
  const [buf, setBuf] = useState<{ b: ArrayBuffer; p: Params; idx: { k: number; j: number; i: number } } | null>(null)
  const want = useRef<{ base: string; p: Params; idx: { k: number; j: number; i: number } } | null>(null), flying = useRef(false), sent = useRef("")
  const [reviewer, setReviewer] = useState(""), [comment, setComment] = useState(""), [msg, setMsg] = useState(""), [saving, setSaving] = useState(false)
  const [thenPlan, setThenPlan] = useState<boolean>(!!S.health?.settings?.auto_plan)
  useEffect(() => { if (!sel && cases.length) setSel({ c: cases[0].id, fx: Math.max(...cases[0].fractions.map((f: any) => f.fx)) }) }, [sel, cases])
  const base = sel ? `/api/cases/${sel.c}/fx/${sel.fx}/registration` : ""

  const load = useCallback(async (keep = false) => {
    if (!base) return
    try {
      const d = await api(base); setErr(""); setInfo(d)
      if (!keep) {
        setP(d.review?.status === "manual" && d.review.params ? { t: [...d.review.params.t], r: [...d.review.params.r] } : ZERO)
        if (d.meta) { const [i, j, k] = d.meta.pivot_index; setIdx({ k: Math.round(k), j: Math.round(j), i: Math.round(i) }) }
      }
      if (d.meta && !d.busy) api(base + "/metrics").then((x) => { setMetrics(x); setMErr("") }).catch((e) => { setMetrics(null); setMErr(e.message) })
    } catch (e: any) { setErr(e.message) }
  }, [base])
  useEffect(() => { setInfo(null); setBuf(null); sent.current = ""; setMetrics(null); setMErr(""); setMsg(""); load() }, [load])
  // while recomputing, poll periodically until it finishes
  useEffect(() => { if (!info?.busy) return; const t = setInterval(() => load(true), 3000); return () => clearInterval(t) }, [info?.busy, load])

  const meta = info?.meta
  useEffect(() => {
    if (!meta || info?.busy) return
    // Keep fetching while dragging: send only one request at a time and, when it finishes, immediately resend with the latest value from the meantime
    want.current = { base, p, idx }
    const pump = () => {
      const w = want.current
      if (!w || flying.current) return
      const key = JSON.stringify(w)
      if (key === sent.current) return
      flying.current = true; sent.current = key
      api(w.base + "/slices", { body: { params: w.p, ...w.idx }, binary: true })
        .then((b) => { if (b instanceof ArrayBuffer && want.current?.base === w.base) setBuf({ b, p: w.p, idx: w.idx }) })
        .catch((e) => { sent.current = ""; setErr(e.message) })
        .finally(() => { flying.current = false; pump() })
    }
    pump()
  }, [base, meta, info?.busy, p, idx])

  const setT = (a: number, v: number) => setP((q) => ({ ...q, t: q.t.map((x, n) => (n === a ? Math.max(-150, Math.min(150, +v.toFixed(2))) : x)) }))
  const setR = (a: number, v: number) => setP((q) => ({ ...q, r: q.r.map((x, n) => (n === a ? Math.max(-45, Math.min(45, +v.toFixed(2))) : x)) }))
  const save = async (action: "approve" | "manual" | "reset") => {
    if (action !== "reset" && !reviewer.trim()) { setMsg("확인자 이름을 입력하십시오."); return }
    setSaving(true); setMsg(action === "manual" ? "저장하고 지표를 계산하는 중…" : "저장 중…")
    try {
      const r = await api(base + "/save", { body: { action, params: p, reviewer: reviewer.trim(), comment, then_plan: thenPlan } })
      setMsg(r.recompute ? "저장했습니다. 누적 EQD2부터 다시 계산합니다." : action === "reset" ? "평가 기록을 지웠습니다." : "저장했습니다.")
      setComment(""); await refreshCases(); await load(action === "approve")
    } catch (e: any) { setMsg("저장 실패: " + e.message) }
    setSaving(false)
  }

  // split the plane arrays (server order: BT ax·co·sa, EBRT ax·co·sa)
  const planes = useMemo(() => {
    if (!meta) return null
    const [nz, ny, nx] = meta.shape, f = meta.factor, [sx, sy, sz] = meta.spacing
    const dim: Record<Plane, [number, number, number]> = { ax: [nx * f, ny * f, (nx * sx) / (ny * sy)], co: [nx * f, nz, (nx * sx) / (nz * sz)], sa: [ny * f, nz, (ny * sy) / (nz * sz)] }
    const per = dim.ax[0] * dim.ax[1] + dim.co[0] * dim.co[1] + dim.sa[0] * dim.sa[1]
    const ok = buf && buf.b.byteLength === per * 4
    let off = 0
    const out = {} as Record<Plane, { bt: Int16Array | null; eb: Int16Array | null; nu: number; nv: number; aspect: number; widthMm: number }>
    for (const pl of ["ax", "co", "sa"] as Plane[]) {
      const n = dim[pl][0] * dim[pl][1]
      out[pl] = { nu: dim[pl][0], nv: dim[pl][1], aspect: dim[pl][2], widthMm: pl === "sa" ? ny * sy : nx * sx,
        bt: ok ? new Int16Array(buf!.b, off * 2, n) : null, eb: ok ? new Int16Array(buf!.b, (per + off) * 2, n) : null }
      off += n
    }
    return out
  }, [meta, buf])
  // Draw the EBRT image pre-shifted by the difference between the fetched image and the current values (translation only; if rotation or slice differs, wait for the new image)
  const shifts = useMemo(() => {
    const z: Record<Plane, [number, number]> = { ax: [0, 0], co: [0, 0], sa: [0, 0] }
    if (!meta || !buf || buf.p.r.some((v, n) => v !== p.r[n]) || buf.idx.k !== idx.k || buf.idx.j !== idx.j || buf.idx.i !== idx.i) return z
    const f = meta.factor, [sx, sy, sz] = meta.spacing, d = p.t.map((v, n) => v - buf.p.t[n])
    const X = Math.round(d[0] / (sx / f)), Y = Math.round(d[1] / (sy / f)), Z = Math.round(d[2] / sz)
    return { ax: [X, Y], co: [X, -Z], sa: [Y, -Z] } as Record<Plane, [number, number]>
  }, [meta, buf, p, idx])
  const onWL = useCallback((dl: number, dw: number) => setWl(([l, w]) => [Math.round(Math.max(-1000, Math.min(3000, l + dl))), Math.round(Math.max(20, Math.min(4000, w + dw)))]), [])
  const rv = info?.review, reg = info?.registration || {}, dirty = rv?.status === "manual" ? JSON.stringify(rv.params) !== JSON.stringify(p) : !isZero(p)
  const clampI = (v: number, n: number) => Math.max(0, Math.min(n - 1, Math.round(v)))
  const selCase = cases.find((c) => c.id === sel?.c), selFx = selCase?.fractions.find((f: any) => f.fx === sel?.fx)

  return <div className="flex min-h-0 flex-1 gap-3 max-xl:flex-col max-xl:overflow-auto">
    {/* Case */}
    <aside className="panel flex w-[clamp(15rem,14vw,20rem)] shrink-0 flex-col p-4 max-xl:w-full">
      <h1 className="text-lg font-semibold tracking-tight">정합 평가</h1>
      <p className="mt-1 text-[0.8rem] leading-relaxed text-muted-foreground">자동 정합을 확인하고, 어긋나 있으면 손으로 맞춰 저장합니다.</p>
      <div className="mt-3 min-h-0 flex-1 space-y-1 overflow-auto">
        {!cases.length && <p className="text-[0.85rem] text-muted-foreground">케이스가 없습니다.</p>}
        {cases.flatMap((c) => c.fractions.map((f: any) => { const on = sel?.c === c.id && sel?.fx === f.fx
          return <button key={c.id + f.fx} onClick={() => setSel({ c: c.id, fx: f.fx })}
            className={cn("flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-left transition-colors", on ? "bg-primary/10 ring-1 ring-primary/50" : "hover:bg-accent")}>
            <span className="min-w-0"><span className="block truncate text-[0.9rem] font-medium">{c.label}</span><span className="text-[0.8rem] text-muted-foreground">{planLabel(f.fx, f.planned)}</span></span>
            <ReviewPill status={f.reg_review} /></button> }))}
      </div>
    </aside>

    {/* Images */}
    <section className="panel flex min-h-0 min-w-0 flex-1 flex-col gap-3 p-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="inline-flex rounded-lg bg-muted p-1">{MODES.map(([k, t]) => <button key={k} onClick={() => setMode(k)}
          className={cn("rounded-md px-3 py-1.5 text-sm font-medium transition-colors", mode === k ? "bg-background text-foreground shadow-sm dark:bg-white/12" : "text-muted-foreground hover:text-foreground")}>{t}</button>)}</div>
        {mode === "blend" && <label className="flex items-center gap-2 text-[0.85rem] text-muted-foreground">BT<input type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(+e.target.value)} className="w-28 accent-primary" />EBRT</label>}
        <div className="inline-flex rounded-lg bg-muted p-1">{Object.entries(WINDOWS).map(([k, w]) => <button key={k} onClick={() => setWl([w[0], w[1]])}
          className={cn("rounded-md px-3 py-1.5 text-sm font-medium transition-colors", wl[0] === w[0] && wl[1] === w[1] ? "bg-background text-foreground shadow-sm dark:bg-white/12" : "text-muted-foreground hover:text-foreground")}>{w[2]}</button>)}</div>
        <label className="flex items-center gap-1.5 text-[0.85rem] text-muted-foreground">Level
          <input type="number" step={10} value={wl[0]} onChange={(e) => { const n = parseFloat(e.target.value); if (Number.isFinite(n)) onWL(n - wl[0], 0) }}
            className="h-8 w-[4.5rem] rounded-md border border-input bg-background px-1.5 text-right text-foreground tabular-nums outline-none focus-visible:border-ring dark:bg-input/30" /></label>
        <label className="flex items-center gap-1.5 text-[0.85rem] text-muted-foreground">Width
          <input type="number" step={50} value={wl[1]} onChange={(e) => { const n = parseFloat(e.target.value); if (Number.isFinite(n)) onWL(0, n - wl[1]) }}
            className="h-8 w-[4.5rem] rounded-md border border-input bg-background px-1.5 text-right text-foreground tabular-nums outline-none focus-visible:border-ring dark:bg-input/30" /></label>
        {mode === "color" && <span className="text-[0.8rem] text-muted-foreground"><span className="text-emerald-500">초록</span> = BT CT, <span className="text-fuchsia-400">자홍</span> = EBRT CT, 맞는 곳은 회색</span>}
      </div>
      {err && <Note tone="bad">{err}</Note>}
      {info && !info.ready && <Note tone="info">아직 준비되지 않은 케이스입니다. 계획 검토 화면에서 계산이 끝난 뒤 다시 여십시오.</Note>}
      {info?.busy && <Note tone="info">이 케이스는 지금 계산 중입니다. 끝나면 자동으로 다시 불러옵니다.</Note>}
      {info?.error && <Note tone="warn">{info.error}</Note>}
      {meta && planes && !info?.busy && <>
        <div className="grid min-h-0 flex-1 grid-cols-3 content-start gap-3 overflow-auto">
          <Slice title={`Axial · ${idx.k + 1} / ${meta.shape[0]}`} {...planes.ax} shift={shifts.ax} onWL={onWL} flip={false} mode={mode} alpha={alpha} win={wl}
            cross={[(idx.i + 0.5) / meta.shape[2], (idx.j + 0.5) / meta.shape[1]]}
            onDrag={(du, dv) => setP((q) => ({ ...q, t: [+(q.t[0] + du).toFixed(2), +(q.t[1] + dv).toFixed(2), q.t[2]] }))}
            onPick={(fu, fv) => setIdx((x) => ({ ...x, i: clampI(fu * meta.shape[2] - 0.5, meta.shape[2]), j: clampI(fv * meta.shape[1] - 0.5, meta.shape[1]) }))}
            onWheel={(d) => setIdx((x) => ({ ...x, k: clampI(x.k + d, meta.shape[0]) }))} />
          <Slice title={`Coronal · ${idx.j + 1} / ${meta.shape[1]}`} {...planes.co} shift={shifts.co} onWL={onWL} flip mode={mode} alpha={alpha} win={wl}
            cross={[(idx.i + 0.5) / meta.shape[2], 1 - (idx.k + 0.5) / meta.shape[0]]}
            onDrag={(du, dv) => setP((q) => ({ ...q, t: [+(q.t[0] + du).toFixed(2), q.t[1], +(q.t[2] - dv).toFixed(2)] }))}
            onPick={(fu, fv) => setIdx((x) => ({ ...x, i: clampI(fu * meta.shape[2] - 0.5, meta.shape[2]), k: clampI((1 - fv) * meta.shape[0] - 0.5, meta.shape[0]) }))}
            onWheel={(d) => setIdx((x) => ({ ...x, j: clampI(x.j + d, meta.shape[1]) }))} />
          <Slice title={`Sagittal · ${idx.i + 1} / ${meta.shape[2]}`} {...planes.sa} shift={shifts.sa} onWL={onWL} flip mode={mode} alpha={alpha} win={wl}
            cross={[(idx.j + 0.5) / meta.shape[1], 1 - (idx.k + 0.5) / meta.shape[0]]}
            onDrag={(du, dv) => setP((q) => ({ ...q, t: [q.t[0], +(q.t[1] + du).toFixed(2), +(q.t[2] - dv).toFixed(2)] }))}
            onPick={(fu, fv) => setIdx((x) => ({ ...x, j: clampI(fu * meta.shape[1] - 0.5, meta.shape[1]), k: clampI((1 - fv) * meta.shape[0] - 0.5, meta.shape[0]) }))}
            onWheel={(d) => setIdx((x) => ({ ...x, i: clampI(x.i + d, meta.shape[2]) }))} />
        </div>
        <p className="text-[0.8rem] text-muted-foreground">영상을 끌면 EBRT CT가 그 면 안에서 움직입니다. 누르면 십자선이 그 점으로 가고, 휠은 슬라이스를 넘깁니다. 오른쪽 버튼으로 끌면 밝기(위아래 = Level, 좌우 = Width)가 바뀝니다. BT CT는 고정입니다.</p>
      </>}
    </section>

    {/* Adjustment, metrics, save */}
    <aside className="w-[clamp(26rem,27vw,40rem)] shrink-0 space-y-3 overflow-auto max-xl:w-full max-xl:overflow-visible">
      <section className="panel px-5 py-4">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0"><h2 className="truncate text-xl font-semibold tracking-tight">{info?.label || selCase?.label || "–"}</h2>
            <div className="text-[0.85rem] text-muted-foreground">{sel ? planLabel(sel.fx, selFx?.planned) : ""}{reg.mode ? ` · 계산에 쓰는 정합: ${reg.mode === "manual" ? "수동(강체)" : reg.mode === "rigid" ? "자동 강체" : reg.mode === "identity" ? "없음" : "자동 변형"}` : ""}</div></div>
          <ReviewPill status={rv?.status} /></div>
        {rv && <p className="mt-2 text-[0.85rem] text-muted-foreground">{rv.time}, {rv.reviewer} {rv.status === "manual" ? "수동 정합 저장" : "자동 정합 승인"}{rv.comment ? ` — ${rv.comment}` : ""}</p>}
        {(info?.flagged || []).length > 0 && <Note tone="warn">겹침이 낮은 구조물: {info.flagged.join(", ")}</Note>}
        {sel && <Button variant="outline" size="sm" className="mt-2" onClick={() => onOpen(sel.c, sel.fx)}>계획 검토 화면에서 열기</Button>}
      </section>

      <section className="panel px-5 py-4">
        <div className="mb-1 flex items-center justify-between gap-2"><h3 className="text-lg font-semibold tracking-tight">수동 조정 (강체)</h3>
          <Button size="sm" variant="outline" disabled={isZero(p)} onClick={() => setP(ZERO)}><RotateCcw />자동 정합 값으로</Button></div>
        <p className="mb-2 text-[0.8rem] leading-relaxed text-muted-foreground">자동 강체 결과에서 EBRT CT를 더 옮기는 양입니다. 회전축은 applicator 중심을 지납니다.</p>
        <div className="text-[0.8rem] font-medium text-muted-foreground">이동</div>
        <Stepper label="좌우" hint="+ 환자 왼쪽 (화면 오른쪽)" unit="mm" step={0.5} value={p.t[0]} onChange={(v) => setT(0, v)} />
        <Stepper label="앞뒤" hint="+ 등 쪽 (Axial에서 아래)" unit="mm" step={0.5} value={p.t[1]} onChange={(v) => setT(1, v)} />
        <Stepper label="상하" hint="+ 머리 쪽" unit="mm" step={0.5} value={p.t[2]} onChange={(v) => setT(2, v)} />
        <div className="mt-2 text-[0.8rem] font-medium text-muted-foreground">회전</div>
        <Stepper label="Axial 면에서" hint="슬라이스 방향 축" unit="도" step={0.5} value={p.r[2]} onChange={(v) => setR(2, v)} />
        <Stepper label="Coronal 면에서" hint="앞뒤 방향 축" unit="도" step={0.5} value={p.r[1]} onChange={(v) => setR(1, v)} />
        <Stepper label="Sagittal 면에서" hint="좌우 방향 축 (골반 기울기)" unit="도" step={0.5} value={p.r[0]} onChange={(v) => setR(0, v)} />
      </section>

      <section className="panel px-5 py-4">
        <h3 className="mb-2 text-lg font-semibold tracking-tight">정합 평가 지표</h3>
        {dirty && <Note tone="info">아래 값은 저장된 정합의 지표입니다. 지금 화면에서 조정 중인 값의 지표는 저장한 뒤에 계산됩니다.</Note>}
        <Metrics m={info?.busy ? null : metrics} error={mErr} />
      </section>

      <section className="panel px-5 py-4">
        <h3 className="mb-2 text-lg font-semibold tracking-tight">평가 저장</h3>
        <Input placeholder="확인자 이름 (필수)" maxLength={60} value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
        <Input className="mt-2" placeholder="의견 (선택)" maxLength={500} value={comment} onChange={(e) => setComment(e.target.value)} />
        <Check className="mt-2.5" label="다시 계산한 뒤 LLM 조정까지 실행" checked={thenPlan} onChange={(e) => setThenPlan(e.target.checked)} />
        <div className="mt-3 flex flex-wrap gap-2">
          <Button disabled={saving || !meta || info?.busy || isZero(p)} onClick={() => save("manual")}><Save />수동 정합 저장 · 다시 계산</Button>
          <Button variant="outline" disabled={saving || !meta || info?.busy || !isZero(p)} onClick={() => save("approve")}><CheckIcon />자동 정합 승인</Button>
          {rv && <Button variant="ghost" disabled={saving || info?.busy} onClick={() => save("reset")}><Trash2 />평가 기록 지우기</Button>}
        </div>
        {msg && <div className="mt-2 text-[0.85rem]">{msg}</div>}
        <p className="mt-2.5 text-[0.8rem] leading-relaxed text-muted-foreground">수동 정합을 저장하면 그 값으로 EBRT 선량을 다시 옮겨 누적 EQD2 지도와 voxel 누적 참고값을 다시 계산합니다. 기존 조정안은 지워집니다. 판정(가드)은 DVH 합산 경로라 정합에 따라 달라지지 않습니다. 수동 정합은 강체이며, 저장하면 변형 정합 대신 쓰입니다.</p>
      </section>
    </aside>
  </div>
}
