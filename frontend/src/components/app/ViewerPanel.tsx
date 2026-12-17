/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useRef, useState } from "react"
import { Box, Maximize, ZoomIn, ZoomOut } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { BUSY, S as Store, emit, fmt, rebuildView, useStore } from "@/lib/store"
import { EDGE, ISO_COLORS, PLANES, currentRange, jetCss, defaultWindow, draw, drawMini, layerSpec, layersFor, pickMini, planeAspect, probe, setSlice, sliceCount, sliceIndex, sliceSpacing, type Plane } from "@/lib/viewer"
import { Volume3D } from "./Volume3D"
import { Check, Field, NativeSelect, NumInput } from "./common"

const set = (patch: Partial<typeof Store>) => { Object.assign(Store, patch); emit() }
const numCls = "h-9 w-16 rounded-lg border border-input bg-background px-2 text-right text-sm tabular-nums outline-none focus-visible:border-ring dark:bg-input/30"
const PRESETS: [string, [number, number]][] = [["연부조직", [40, 400]], ["골반 (좁게)", [40, 250]], ["복부", [50, 350]], ["방광·직장 대비", [20, 150]], ["넓게", [40, 1000]], ["뼈", [300, 1500]], ["어플리케이터·금속", [1500, 4000]], ["지방·공기", [-150, 700]], ["폐", [-600, 1500]], ["전체 범위", [1000, 4000]]]
const FUSION: [typeof Store.fusion, string][] = [["bt", "BT CT"], ["ebrt", "EBRT CT"], ["blend", "섞기"], ["checker", "바둑판"], ["color", "색 구분"]]

const zoomBy = (f: number) => { const z = Math.max(0.4, Math.min(8, Store.zoom * f)); set({ zoom: z, pan: [Store.pan[0] * z / Store.zoom, Store.pan[1] * z / Store.zoom] }) }
const zoomBtn = "flex size-8 items-center justify-center rounded-md text-neutral-200 transition-colors hover:bg-white/15"

function Segmented<T extends string>({ items, value, onChange }: { items: readonly (readonly [T, string])[]; value: T; onChange: (v: T) => void }) {
  return <div className="inline-flex rounded-lg bg-muted p-1">
    {items.map(([k, t]) => <button key={k} onClick={() => onChange(k)}
      className={cn("rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors", value === k ? "bg-background text-foreground shadow-sm dark:bg-white/12" : "text-muted-foreground hover:text-foreground")}>{t}</button>)}
  </div>
}

/** Brightness window (level / width) of one image. Preset values or manual entry. */
function WindowLevel({ label, value, onChange }: { label: string; value: [number, number]; onChange: (v: [number, number]) => void }) {
  const hit = PRESETS.find(([, p]) => p[0] === value[0] && p[1] === value[1])
  return <Field label={label}>
    <NativeSelect value={hit ? hit[0] : "직접"} onChange={(e) => { const p = PRESETS.find(([n]) => n === e.target.value); if (p) onChange(p[1]) }}>
      {PRESETS.map(([n]) => <option key={n}>{n}</option>)}{!hit && <option>직접</option>}
    </NativeSelect>
    <span>L</span><NumInput step={10} className={numCls} value={Math.round(value[0])} onCommit={(n) => onChange([n, value[1]])} />
    <span>W</span><NumInput step={10} min={1} className={numCls} value={Math.round(value[1])} onCommit={(n) => onChange([value[0], Math.max(1, n)])} />
  </Field>
}

/** Dose colour bar at the right inside the image. Drag the top/bottom handles to change the dose range painted in colour.
 *  Dragging the middle band moves the whole range; double-clicking restores the default range. */
function DoseBar({ vmin, vmax, base, levels, unit, diff, isoOn, isoOff, dim, onChange, onReset }: {
  vmin: number; vmax: number; base: number[]; levels: number[]; unit: string; diff: boolean
  isoOn: boolean; isoOff: Set<number>; dim: boolean; onChange: (r: [number, number]) => void; onReset: () => void
}) {
  const track = useRef<HTMLDivElement>(null)
  const drag = useRef<null | { which: "min" | "max" | "both"; y: number; start: [number, number]; top: number }>(null)
  const [held, setHeld] = useState<number | null>(null)          // while dragging, keep the full scale range fixed
  const top = held ?? Math.max(base[1] * 1.3, vmax)
  const step = top < 5 ? 0.05 : top < 30 ? 0.5 : 1
  const show = (x: number) => (top < 5 ? x.toFixed(2) : top < 30 ? x.toFixed(1) : String(Math.round(x)))
  const pct = (x: number) => Math.max(0, Math.min(100, (x / top) * 100))
  const snap = (x: number) => +(Math.round(x / step) * step).toFixed(4)
  const move = (which: "min" | "max" | "both", start: [number, number], dv: number, t: number) => {
    if (which === "min") onChange([Math.max(0, Math.min(start[1] - step, snap(start[0] + dv))), start[1]])
    else if (which === "max") onChange([start[0], Math.min(t, Math.max(start[0] + step, snap(start[1] + dv)))])
    else { const d = snap(Math.max(-start[0], Math.min(t - start[1], dv))); onChange([+(start[0] + d).toFixed(4), +(start[1] + d).toFixed(4)]) }
  }
  const grab = (which: "min" | "max" | "both") => ({
    onPointerDown: (e: React.PointerEvent) => { e.preventDefault(); e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId); drag.current = { which, y: e.clientY, start: [vmin, vmax], top }; setHeld(top) },
    onPointerMove: (e: React.PointerEvent) => { const d = drag.current, h = track.current?.clientHeight; if (!d || !h) return; move(d.which, d.start, (-(e.clientY - d.y) / h) * d.top, d.top) },
    onPointerUp: () => { drag.current = null; setHeld(null) },
    onPointerCancel: () => { drag.current = null; setHeld(null) },
  })
  const keys = (which: "min" | "max") => (e: React.KeyboardEvent) => {
    const k = e.key === "ArrowUp" || e.key === "ArrowRight" ? 1 : e.key === "ArrowDown" || e.key === "ArrowLeft" ? -1 : 0
    if (!k) return
    e.preventDefault(); move(which, [vmin, vmax], k * step * (e.shiftKey ? 5 : 1), top)
  }
  const lo = pct(vmin), hi = pct(vmax)
  const ticks = levels.map((l, i) => ({ l, i })).filter(({ l, i }) => l > 0 && l <= top && isoOn && !isoOff.has(i) && Math.abs(pct(l) - lo) > 4.5 && Math.abs(pct(l) - hi) > 4.5)
  const handle = "absolute right-0 z-10 flex h-5 w-full translate-y-1/2 cursor-ns-resize touch-none items-center justify-end outline-none"
  const pill = "mr-1 rounded-md bg-black/80 px-1.5 py-0.5 text-xs font-semibold text-white tabular-nums ring-1 ring-white/20"
  const grip = "h-[3px] w-5 rounded-full bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.7)]"
  return <div className={cn("absolute top-16 right-3 bottom-12 flex w-[4.75rem] flex-col select-none", dim && "opacity-60")} title="손잡이를 끌어 색으로 칠할 선량 범위를 바꿉니다. 두 번 누르면 기본 범위">
    <div className="mb-2 text-right text-[0.7rem] leading-none text-neutral-300">{unit}</div>
    <div ref={track} className="relative min-h-0 flex-1" onDoubleClick={onReset}>
      <div className="absolute inset-y-0 right-0 w-3.5 overflow-hidden rounded-[4px] bg-neutral-800 ring-1 ring-white/30">
        {/* above the range is painted with the end colour of the colour map */}
        {!diff && <div className="absolute inset-x-0 top-0" style={{ bottom: `${hi}%`, background: "rgb(128,0,0)" }} />}
        {diff && <div className="absolute inset-x-0 top-0 flex" style={{ bottom: `${hi}%` }}><div className="flex-1 bg-[rgb(40,130,255)]" /><div className="flex-1 bg-[rgb(255,70,60)]" /></div>}
        <div className="absolute inset-x-0 cursor-grab touch-none active:cursor-grabbing" {...grab("both")}
          style={{ bottom: `${lo}%`, top: `${100 - hi}%`, background: diff ? undefined : jetCss() }}>
          {diff && <div className="flex h-full"><div className="flex-1" style={{ background: "linear-gradient(to top, rgba(40,130,255,0.43), rgb(40,130,255))" }} /><div className="flex-1" style={{ background: "linear-gradient(to top, rgba(255,70,60,0.43), rgb(255,70,60))" }} /></div>}
        </div>
      </div>
      {ticks.map(({ l, i }) => <div key={l} className="pointer-events-none absolute right-0 flex translate-y-1/2 items-center" style={{ bottom: `${pct(l)}%` }}>
        <span className="mr-1 text-[0.7rem] leading-none text-neutral-200 tabular-nums [text-shadow:0_0_3px_#000,0_0_3px_#000]">{l}</span>
        <span className="h-[2px] w-5 rounded-full" style={{ background: ISO_COLORS[i % 6] }} />
      </div>)}
      <div role="slider" tabIndex={0} aria-label="선량 범위 최대" aria-orientation="vertical" aria-valuemin={0} aria-valuemax={top} aria-valuenow={vmax}
        className={handle} style={{ bottom: `${hi}%` }} {...grab("max")} onKeyDown={keys("max")}>
        <span className={pill}>{show(vmax)}</span><span className={grip} />
      </div>
      <div role="slider" tabIndex={0} aria-label="선량 범위 최소" aria-orientation="vertical" aria-valuemin={0} aria-valuemax={top} aria-valuenow={vmin}
        className={handle} style={{ bottom: `${lo}%` }} {...grab("min")} onKeyDown={keys("min")}>
        <span className={pill}>{show(vmin)}</span><span className={grip} />
      </div>
    </div>
    {diff && <div className="mt-1.5 flex justify-end gap-1.5 text-[0.65rem] leading-none text-neutral-300"><span>감소</span><span>증가</span></div>}
  </div>
}

/** Auxiliary plane (small window). A yellow line shows where the enlarged plane passes through.
 *  Clicking moves the plane position to that point; clicking the title enlarges that plane. */
function MiniPlane({ plane }: { plane: Plane }) {
  const S = useStore()
  const cv = useRef<HTMLCanvasElement>(null), down = useRef(false)
  useEffect(() => { if (cv.current) drawMini(cv.current, plane) })
  const pick = (e: React.PointerEvent<HTMLCanvasElement>) => { const r = e.currentTarget.getBoundingClientRect(); pickMini(plane, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); emit() }
  const a = planeAspect(plane), c = Store.cut[S.view], n = plane === "ax" ? S.k[S.view] : plane === "co" ? c.j : c.i
  return <div className="w-[clamp(9rem,11vw,15rem)] overflow-hidden rounded-lg bg-black/80 ring-1 ring-white/25 backdrop-blur-sm">
    <button className="flex w-full items-center justify-between px-2 py-1 text-xs text-neutral-200 transition-colors hover:bg-white/15" title="이 단면을 크게 보기"
      onClick={() => set({ plane, zoom: 1, pan: [0, 0] })}><span className="font-semibold">{PLANES.find(([k]) => k === plane)![1]}</span><span className="tabular-nums text-neutral-400">{n + 1}</span></button>
    {/* placed inside a square cell, keeping the aspect ratio */}
    <div className="flex aspect-square items-center justify-center">
      <canvas ref={cv} className="cursor-crosshair touch-none" style={{ aspectRatio: String(a), ...(a >= 1 ? { width: "100%" } : { height: "100%" }) }}
        onPointerDown={(e) => { down.current = true; e.currentTarget.setPointerCapture(e.pointerId); pick(e) }}
        onPointerMove={(e) => { if (down.current) pick(e) }} onPointerUp={() => { down.current = false }} onPointerCancel={() => { down.current = false }} />
    </div>
  </div>
}

export function ViewerPanel() {
  const S = useStore()
  const box = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null)
  const drag = useRef<null | { x: number; y: number; which: "winA" | "winB"; start: [number, number] }>(null)
  const panDrag = useRef<null | { x: number; y: number; start: [number, number] }>(null)
  const [read, setRead] = useState<any>(null), [mini, setMini] = useState(true)
  const [show3d, setShow3d] = useState(() => new URLSearchParams(location.search).get("v3d") === "1")   // ?v3d=1 in the URL: start with the 3D window open (for screenshots)
  const v = S.vol[S.view]
  const fused = S.view === "bt" && !!v?.arr.ebrt_image
  const winA = S.winA || defaultWindow(S.view)

  useEffect(() => { if (cv.current && box.current) draw(cv.current, box.current) })
  useEffect(() => {
    const el = box.current!
    const ro = new ResizeObserver(() => cv.current && draw(cv.current, el)); ro.observe(el)
    const wheel = (e: WheelEvent) => {
      const vv = Store.vol[Store.view]; if (!vv) return
      e.preventDefault()
      if (e.ctrlKey) { zoomBy(e.deltaY > 0 ? 1 / 1.15 : 1.15); return }     // Ctrl + wheel: zoom in/out
      setSlice(sliceIndex() + (e.deltaY > 0 ? 1 : -1)); emit()
    }
    el.addEventListener("wheel", wheel, { passive: false })
    return () => { ro.disconnect(); el.removeEventListener("wheel", wheel) }
  }, [])

  // Dragging on the image changes the brightness window: horizontal = width, vertical = level. With Shift held, the overlaid EBRT CT.
  const onDown = (e: React.MouseEvent) => {
    if (!v) return
    if (e.button === 1 || (e.button === 0 && e.altKey)) { e.preventDefault(); panDrag.current = { x: e.clientX, y: e.clientY, start: Store.pan }; return }
    if (e.button !== 0) return
    const which = fused && (e.shiftKey || S.fusion === "ebrt") ? "winB" : "winA"
    drag.current = { x: e.clientX, y: e.clientY, which, start: which === "winB" ? Store.winB : winA }
  }
  const onMove = (e: React.MouseEvent) => {
    const d = drag.current, pd = panDrag.current
    if (pd && e.buttons) { set({ pan: [pd.start[0] + e.clientX - pd.x, pd.start[1] + e.clientY - pd.y] }); return }
    panDrag.current = null
    if (d && e.buttons === 1) {
      set({ [d.which]: [Math.round(d.start[0] + (e.clientY - d.y) * 2), Math.max(1, Math.round(d.start[1] + (e.clientX - d.x) * 4))] } as any)
    } else { drag.current = null; setRead(cv.current ? probe(cv.current, e) : null) }
  }

  const sp = layerSpec(), [vmin, vmax] = currentRange()
  const emptyText = !S.sel ? "왼쪽에서 케이스의 fraction을 고르거나 DICOM을 올리십시오."
    : S.detail && BUSY.includes(S.detail.state.stage) && !v ? "정합과 EQD2를 계산하고 있습니다…"
    : S.view === "ebrt" ? "EBRT 선량(RTDOSE)이 없어 표시할 수 없습니다." : "표시할 데이터가 아직 없습니다."
  const m = v?.meta
  const note = !m ? "" : S.view === "bt"
    ? [`지도: ${m.total_text}`, m.ebrt_source, m.tilt_deg > 0.5 ? `윤곽 평면 기울기 ${m.tilt_deg}°` : "", ...m.notes].filter(Boolean).join(" / ")
    : "EBRT CT 좌표. " + (m.phases || []).map((p: any) => `${p.label || "plan"} ${p.fractions} fx, 최대 ${p.max_gy} Gy`).join(" / ")

  return <section className="flex min-h-0 min-w-0 flex-1 flex-col gap-3 p-4">
    {/* Dose */}
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5">
      <Segmented items={[["bt", "BT 누적 EQD2"], ["ebrt", "EBRT"]] as const} value={S.view} onChange={(k) => set({ view: k, range: null, winA: null })} />
      <Segmented items={PLANES} value={S.plane} onChange={(k) => set({ plane: k, zoom: 1, pan: [0, 0] })} />
      <Button size="sm" variant="outline" disabled={!v?.meta.structures.length} onClick={() => setShow3d(true)} title="구조물을 3D로 봅니다"><Box />3D</Button>
      <Field label="선량">
        <NativeSelect value={S.layer[S.view]} onChange={(e) => { Store.layer[Store.view] = e.target.value; Store.isoOff.clear(); set({ range: null }) }}>
          {layersFor(S.view).map(([k, t]) => <option key={k} value={k}>{t}</option>)}
        </NativeSelect>
      </Field>
      {S.view === "bt" && <Field label="계획">
        <NativeSelect value={S.plan} onChange={(e) => set({ plan: e.target.value })}>
          <option value="initial" disabled={!S.dose.initial}>초기안 (TPS)</option>
          <option value="proposed" disabled={!S.dose.proposed}>LLM 조정안</option>
          <option value="edited" disabled={!S.dose.edited}>편집안</option>
        </NativeSelect>
      </Field>}
      <Field label="범위">
        <NumInput className={numCls} step={vmax < 5 ? 0.05 : 1} value={vmax < 5 ? +vmin.toFixed(2) : Math.round(vmin)} onCommit={(n) => set({ range: [n, vmax] })} />
        <span>–</span>
        <NumInput className={numCls} step={vmax < 5 ? 0.05 : 1} value={vmax < 5 ? +vmax.toFixed(2) : Math.round(vmax)} onCommit={(n) => set({ range: [vmin, n] })} />
        <span>Gy</span>
      </Field>
      <Field label="선량 투명도"><input type="range" min={0} max={1} step={0.05} value={S.opacity} onChange={(e) => set({ opacity: +e.target.value })} className="w-28 accent-primary" /></Field>
      <Field label="선 굵기"><input type="range" min={0.5} max={2.5} step={0.25} value={S.lineW} onChange={(e) => set({ lineW: +e.target.value })} className="w-24 accent-primary" /></Field>
    </div>

    {/* Images and registration check */}
    {v && <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5 rounded-xl border px-3 py-2.5">
      {fused && <Segmented items={FUSION} value={S.fusion} onChange={(k) => set({ fusion: k })} />}
      {fused && S.fusion !== "bt" && v.arr.ebrt_image_def && <Check label="변형 정합으로 옮긴 영상" checked={S.fusedDeform} onChange={(e) => set({ fusedDeform: e.target.checked })}
        title="끄면 강체 정합으로 옮긴 EBRT CT를 봅니다. 선량 누적은 항상 변형 정합을 따릅니다." />}
      {fused && S.fusion === "blend" && <Field label="BT"><input type="range" min={0} max={1} step={0.05} value={S.mix} onChange={(e) => set({ mix: +e.target.value })} className="w-32 accent-primary" /><span>EBRT</span></Field>}
      {fused && S.fusion === "checker" && <Field label="칸 크기"><input type="range" min={4} max={48} step={2} value={S.tile} onChange={(e) => set({ tile: +e.target.value })} className="w-28 accent-primary" /><span className="tabular-nums">{Math.round(S.tile * (m?.spacing?.[0] || 2))} mm</span></Field>}
      {fused && S.fusion === "color" && <span className="flex items-center gap-3 text-sm text-muted-foreground"><span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-[#00ff00]" />BT</span><span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-[#ff00ff]" />EBRT</span><span>맞으면 회색</span></span>}
      <WindowLevel label={S.view === "bt" ? "BT CT 창" : "EBRT CT 창"} value={winA} onChange={(w) => set({ winA: w })} />
      {fused && S.fusion !== "bt" && <WindowLevel label="EBRT CT 창" value={S.winB} onChange={(w) => set({ winB: w })} />}
      {(!v.meta.image?.factor || (S.view === "bt" && S.detail?.overview?.ebrt?.present && (!v.arr.ebrt_image || !v.meta.ebrt_image?.source))) && <Button size="sm" variant="outline" onClick={rebuildView} title="정합과 조정안은 그대로 두고 화면용 영상만 다시 만듭니다">고화질 영상으로 다시 만들기</Button>}
    </div>}

    <div className="flex min-h-[320px] flex-1 gap-4">
      <div ref={box} className="relative min-w-0 flex-1 overflow-hidden rounded-xl bg-black ring-1 ring-border">
        <canvas ref={cv} className="absolute top-0 left-0 cursor-crosshair" onMouseDown={onDown} onMouseMove={onMove}
          onMouseUp={() => { drag.current = null; panDrag.current = null }} onMouseLeave={() => { drag.current = null; panDrag.current = null; setRead(null) }} />
        {!v && <div className="absolute inset-0 flex items-center justify-center p-8 text-center text-base text-neutral-400">{emptyText}</div>}
        {v && <>
          <span className="pointer-events-none absolute top-1/2 left-2.5 text-sm font-semibold text-amber-300/80">{EDGE[S.plane][0]}</span>
          <span className="pointer-events-none absolute top-1/2 right-[6.25rem] text-sm font-semibold text-amber-300/80">{EDGE[S.plane][1]}</span>
          <span className="pointer-events-none absolute top-2 left-1/2 text-sm font-semibold text-amber-300/80">{EDGE[S.plane][2]}</span>
          <span className="pointer-events-none absolute bottom-2 left-1/2 text-sm font-semibold text-amber-300/80">{EDGE[S.plane][3]}</span>
          {read && <div className="pointer-events-none absolute top-3 left-3 rounded-xl bg-black/70 px-3 py-2 text-white backdrop-blur-sm">
            <div className="text-xl leading-tight font-semibold tabular-nums">{read.capped ? "≥" : ""}{fmt(read.value)} <span className="text-sm font-normal text-neutral-300">{read.unit}</span></div>
            {read.note && <div className="text-xs text-neutral-200 tabular-nums">{read.note}</div>}
            <div className="text-xs text-neutral-300">{[read.image, read.structures.join(", ") || "구조물 밖"].filter(Boolean).join(" / ")}</div>
          </div>}
          <div className="absolute top-3 right-3 flex items-center gap-0.5 rounded-lg bg-black/65 p-1 backdrop-blur-sm">
            <button className={zoomBtn} onClick={() => zoomBy(1 / 1.25)} aria-label="축소"><ZoomOut className="size-4" /></button>
            <span className="w-12 text-center text-sm text-neutral-200 tabular-nums">{Math.round(S.zoom * 100)}%</span>
            <button className={zoomBtn} onClick={() => zoomBy(1.25)} aria-label="확대"><ZoomIn className="size-4" /></button>
            <button className={zoomBtn} onClick={() => set({ zoom: 1, pan: [0, 0] })} aria-label="창에 맞춤" title="창에 맞춤"><Maximize className="size-4" /></button>
          </div>
          {/* Auxiliary planes: the other two planes */}
          <div className="absolute bottom-11 left-3 flex items-end gap-2">
            {mini && PLANES.filter(([k]) => k !== S.plane).map(([k]) => <MiniPlane key={k} plane={k} />)}
            <button className="rounded-lg bg-black/65 px-2 py-1 text-xs text-neutral-200 backdrop-blur-sm transition-colors hover:bg-white/15" onClick={() => setMini(!mini)}>{mini ? "보조 단면 숨기기" : "보조 단면 보기"}</button>
          </div>
          <DoseBar vmin={vmin} vmax={vmax} base={sp.range} levels={sp.levels} unit={sp.unit} diff={S.view === "bt" && S.layer.bt === "diff"}
            isoOn={S.iso} isoOff={S.isoOff} dim={!S.wash} onChange={(r) => set({ range: r })} onReset={() => set({ range: null })} />
          <div className="pointer-events-none absolute right-3 bottom-3 rounded-lg bg-black/55 px-2 py-1 text-xs text-neutral-300">끌기: 밝기 창{fused ? " (Shift: EBRT CT)" : ""} / 휠: 슬라이스 / Ctrl+휠: 확대·축소 / Alt+끌기: 이동</div>
        </>}
      </div>

      <div className="w-[clamp(12rem,11vw,17rem)] shrink-0 space-y-5 overflow-auto text-sm">
        <div>
          <div className="mb-2 text-sm font-medium text-muted-foreground">등선량선</div>
          {v ? <>
            <Check className="mb-1 py-0.5 text-muted-foreground" label="모두 표시" checked={S.iso && S.isoOff.size === 0}
              onChange={(e) => { Store.isoOff.clear(); if (!e.target.checked) sp.levels.forEach((_, i) => Store.isoOff.add(i)); set({ iso: true }) }} />
            {sp.levels.map((l, i) => <Check key={l} className="py-0.5 tabular-nums" checked={S.iso && !S.isoOff.has(i)}
              onChange={(e) => { if (e.target.checked) Store.isoOff.delete(i); else Store.isoOff.add(i); set({ iso: true }) }}
              label={<><span className="h-1 w-5 rounded-full" style={{ background: ISO_COLORS[i % 6] }} />{l} {sp.unit}</>} />)}
          </> : <span className="text-muted-foreground">–</span>}
        </div>
        <div>
          <div className="mb-2 text-sm font-medium text-muted-foreground">구조물 (cm³)</div>
          {v?.meta.structures.length ? v.meta.structures.map((s: any) =>
            <Check key={s.name} checked={!S.hidden.has(s.name)} className="py-0.5"
              onChange={(e) => { if (e.target.checked) Store.hidden.delete(s.name); else Store.hidden.add(s.name); emit() }}
              label={<><span className="size-3 rounded-[4px]" style={{ background: s.color }} />{s.name}<span className="ml-auto text-muted-foreground tabular-nums">{s.volume_cm3}</span></>} />)
            : <span className="text-muted-foreground">–</span>}
        </div>
        <div className="space-y-1">
          <div className="mb-2 text-sm font-medium text-muted-foreground">겹쳐 보기</div>
          <Check label="선량 색" checked={S.wash} onChange={(e) => set({ wash: e.target.checked })} />
          {S.view === "bt" && <Check label="dwell 위치" checked={S.dwell} onChange={(e) => set({ dwell: e.target.checked })} />}
        </div>
      </div>
    </div>

    <div className="flex items-center gap-4">
      <span className="w-56 text-sm text-muted-foreground tabular-nums">{v ? `${PLANES.find(([k]) => k === S.plane)![1]} ${sliceIndex() + 1} / ${sliceCount()} (${sliceSpacing()} mm)` : "–"}</span>
      <input type="range" className="flex-1 accent-primary" min={0} max={v ? sliceCount() - 1 : 0} value={sliceIndex()}
        onChange={(e) => { setSlice(+e.target.value); emit() }} />
    </div>
    {note && <div className="text-xs leading-relaxed text-muted-foreground">{note}</div>}
    {show3d && v && <Volume3D onClose={() => setShow3d(false)} />}
  </section>
}
