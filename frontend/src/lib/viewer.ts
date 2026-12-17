// Dose viewer drawing (canvas). The calculations were ported as-is from the former webapp/app.js.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { S } from "./store"

export const ISO_COLORS = ["#5aa9ff", "#39d98a", "#ffe14d", "#ff9f1a", "#ff4d4d", "#ff5cf0"]
const CH_COLORS = ["#ffffff", "#7fe0ff", "#ffd27f", "#b6ff8a", "#ff9ec4", "#c9b3ff"]

/** Total number of BT fractions (completed + remaining). Comes from the planned fraction count in the RTPLAN. */
export function btFractions() { return S.detail?.overview?.course?.planned_fractions || S.vol.bt?.meta?.multiplier || 1 }
export function layersFor(view: string): [string, string][] {
  if (view === "ebrt") return [["physical", "EBRT 물리선량"], ["eqd3", "EBRT EQD2 (α/β=3)"], ["eqd10", "EBRT EQD2 (α/β=10)"]]
  const n = btFractions()
  const out: [string, string][] = [
    ["total3", "EBRT + BT 총 EQD2 (α/β=3, OAR)"], ["total10", "EBRT + BT 총 EQD2 (α/β=10, 표적)"],
    ["bteqd3", `BT ${n} fx 합계 EQD2 (α/β=3, OAR)`], ["bteqd10", `BT ${n} fx 합계 EQD2 (α/β=10, 표적)`],
    ["ebrt3", "EBRT EQD2 (α/β=3)"], ["bt", "BT 1 fx 물리선량"],
  ]
  // Before/after adjustment difference: 1 fx physical dose of the adjusted (or edited) plan minus the initial plan. Red = increased, blue = decreased
  if (S.dose.proposed || S.dose.edited) out.push(["diff", "조정 전후 차이 (조정안 − 초기안, 1 fx)"])
  return out
}
export function defaultWindow(view: string): [number, number] {
  const im = S.vol[view as "bt" | "ebrt"]?.meta?.image
  return im && im.present && im.modality !== "CT" ? im.window : [40, 400]
}

function rxEbrt() { const ph = S.detail?.overview?.course?.ebrt?.phases || []; return ph.reduce((a: number, p: any) => a + p.dose_gy, 0) || 45 }
export function layerSpec() {
  const L = S.layer[S.view], rx = S.detail?.overview?.bt?.prescription_gy || 7, e = rxEbrt()
  if (S.view === "bt") {
    if (L === "diff") return { range: [0.02 * rx, 0.3 * rx], levels: [-0.2, -0.1, 0.1, 0.2].map((f) => +(f * rx).toFixed(2)), unit: "Gy/fx 차이" }
    if (L === "bt") return { range: [0.25 * rx, 2.5 * rx], levels: [0.5, 1, 1.5, 2].map((f) => +(f * rx).toFixed(1)), unit: "Gy/fx" }
    // The color range of the EQD2 maps is the range of the physical-dose map (25~250 % of the prescription) converted directly to EQD2.
    // So the same location keeps the same color when the map is switched; only the numbers on the color bar change to the converted values.
    const ab = L.endsWith("10") ? 10 : 3, n = btFractions(), q = (d: number) => (n * d * (d + ab)) / (2 + ab)   // EQD2 of d Gy per fraction given n times
    if (L === "bteqd3" || L === "bteqd10") {
      const t = q(rx)                                                                           // EQD2 of the prescription dose over all fractions
      return { range: [Math.round(q(0.25 * rx)), Math.round(q(2.5 * rx))], levels: [0.25, 0.5, 0.75, 1, 1.5, 2].map((f) => +(f * t).toFixed(1)), unit: "Gy EQD2" }
    }
    if (L === "ebrt3") return { range: [0.5 * e, 1.2 * e], levels: [0.8 * e, 0.95 * e, e, 1.1 * e].map((v) => +v.toFixed(1)), unit: "Gy EQD2" }
    const eu = S.vol.bt?.meta?.ebrt_uniform_eqd2?.[String(ab)] ?? (e * (1.8 + ab)) / (2 + ab)    // EQD2 of the EBRT prescription
    return { range: [Math.round(eu + q(0.25 * rx)), Math.round(eu + q(2.5 * rx))], levels: L === "total3" ? [50, 65, 75, 80, 90, 120] : [60, 75, 85, 90, 95, 140], unit: "Gy EQD2" }
  }
  return { range: [0.3 * e, 1.15 * e], levels: [0.5 * e, 0.9 * e, 0.95 * e, e, 1.07 * e].map((v) => +v.toFixed(1)), unit: L === "physical" ? "Gy" : "Gy EQD2" }
}
export function currentRange(): [number, number] {
  const sp = layerSpec()
  const r = S.range || (sp.range as [number, number])
  return [r[0], Math.max(r[1], r[0] + 1e-3)]
}

// ---------------------------------------------------------------- Planes (axial / coronal / sagittal)
export type Plane = "ax" | "co" | "sa"
export const PLANES: [Plane, string][] = [["ax", "Axial"], ["co", "Coronal"], ["sa", "Sagittal"]]
/** Orientation labels at the screen edges [left, right, top, bottom]. Grid x = patient left, y = posterior, z = cranial. */
export const EDGE: Record<Plane, [string, string, string, string]> = { ax: ["R", "L", "A", "P"], co: ["R", "L", "S", "I"], sa: ["A", "P", "S", "I"] }
const AXIS: Record<Plane, 0 | 1 | 2> = { ax: 0, co: 1, sa: 2 }      // axis that is stepped through in shape [nz, ny, nx]

export function sliceCount() { const v = S.vol[S.view]; return v ? v.meta.shape[AXIS[S.plane]] : 1 }
export function sliceIndex() { const c = S.cut[S.view]; return S.plane === "ax" ? S.k[S.view] : S.plane === "co" ? c.j : c.i }
export function setSlice(n: number) {
  n = Math.max(0, Math.min(sliceCount() - 1, Math.round(n)))
  if (S.plane === "ax") S.k[S.view] = n; else if (S.plane === "co") S.cut[S.view].j = n; else S.cut[S.view].i = n
}
export function sliceSpacing() { const sp = S.vol[S.view]?.meta.spacing || [1, 1, 1]; return S.plane === "ax" ? sp[2] : S.plane === "co" ? sp[1] : sp[0] }

/** Pixel of the current plane -> 3D array index. f = factor by which the image is finer within the plane (x, y). Cranial is up. */
function sliceGeo(f = 1, plane: Plane = S.plane) {
  const v = S.vol[S.view], [nz, ny, nx] = v.meta.shape, sp = v.meta.spacing, fx = nx * f, fy = ny * f, h = f >> 1
  const k = S.k[S.view], c = S.cut[S.view], j = Math.min(c.j, ny - 1), i = Math.min(c.i, nx - 1)
  let nu: number, nv: number, su: number, sv: number, at: (u: number, w: number) => number
  if (plane === "ax") { nu = fx; nv = fy; su = sp[0] / f; sv = sp[1] / f; at = (u, w) => (k * fy + w) * fx + u }
  else if (plane === "co") { nu = fx; nv = nz; su = sp[0] / f; sv = sp[2]; at = (u, w) => ((nz - 1 - w) * fy + j * f + h) * fx + u }
  else { nu = fy; nv = nz; su = sp[1] / f; sv = sp[2]; at = (u, w) => ((nz - 1 - w) * fy + u) * fx + i * f + h }
  const ix = new Int32Array(nu * nv)
  for (let w = 0, n = 0; w < nv; w++) for (let u = 0; u < nu; u++, n++) ix[n] = at(u, w)
  return { nu, nv, su, sv, ix }
}

function sliceField(ix: Int32Array): Float32Array {
  const v = S.vol[S.view], n = ix.length, L = S.layer[S.view]
  const f = new Float32Array(n), a = v.arr, ly = v.meta.layers
  if (S.view === "ebrt") { const sc = ly[L].scale, src = a[L]; for (let i = 0; i < n; i++) f[i] = src[ix[i]] * sc; return f }
  const ab = L === "total10" || L === "bteqd10" ? 10 : 3, m = v.meta
  const e = a["ebrt" + ab], es = e ? ly["ebrt" + ab].scale : 0, eu = m.ebrt_uniform_eqd2[String(ab)]
  if (L === "ebrt3") { for (let i = 0; i < n; i++) f[i] = e ? e[ix[i]] * es : eu; return f }
  const d = S.dose[S.plan] || S.dose.initial; if (!d) return f
  const ds = m.dose_scale
  if (L === "diff") {
    const a1 = S.plan === "edited" && S.dose.edited ? S.dose.edited : S.dose.proposed || S.dose.edited, a0 = S.dose.initial
    if (a1 && a0) for (let i = 0; i < n; i++) f[i] = (a1[ix[i]] - a0[ix[i]]) * ds
    return f
  }
  if (L === "bt") { for (let i = 0; i < n; i++) f[i] = d[ix[i]] * ds; return f }
  const p = a["prev" + ab], ps = p ? ly["prev" + ab].scale : 0, mult = m.multiplier
  // BT only: completed fractions + this plan x remaining fractions (reflects the total fraction count)
  if (L === "bteqd3" || L === "bteqd10") { for (let i = 0; i < n; i++) { const x = d[ix[i]] * ds; f[i] = (p ? p[ix[i]] * ps : 0) + mult * x * (x + ab) / (2 + ab) } return f }
  for (let i = 0; i < n; i++) { const x = d[ix[i]] * ds; f[i] = (e ? e[ix[i]] * es : eu) + (p ? p[ix[i]] * ps : 0) + mult * x * (x + ab) / (2 + ab) }
  return f
}
/** CSS gradient for the dose color bar (bottom = range minimum, top = range maximum). Same color table as the on-screen dose colors. */
export function jetCss() { const st: string[] = []; for (let i = 0; i <= 16; i++) { const c = jet(i / 16); st.push(`rgb(${c[0]},${c[1]},${c[2]}) ${(i / 16 * 100).toFixed(1)}%`) } return `linear-gradient(to top, ${st.join(", ")})` }
function jet(t: number) { t = Math.min(1, Math.max(0, t)); const c = (x: number) => Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - x)))); return [c(3), c(2), c(1)] }

/* marching squares: draws the level isoline of the value grid f(nx x ny) (voxel-center coordinates). sx, sy = on-screen size of one voxel */
function contour(ctx: CanvasRenderingContext2D, f: Float32Array, nx: number, ny: number, level: number, sx: number, sy: number) {
  ctx.beginPath()
  const P = (x: number, y: number) => [(x + 0.5) * sx, (y + 0.5) * sy]
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const a = f[j * nx + i], b = f[j * nx + i + 1], c = f[(j + 1) * nx + i + 1], d = f[(j + 1) * nx + i]
    const idx = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (c > level ? 4 : 0) | (d > level ? 8 : 0)
    if (idx === 0 || idx === 15) continue
    const T = P(i + (level - a) / (b - a), j), R = P(i + 1, j + (level - b) / (c - b))
    const B = P(i + (level - d) / (c - d), j + 1), Lf = P(i, j + (level - a) / (d - a))
    const seg = (p: number[], q: number[]) => { ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]) }
    switch (idx) {
      case 1: case 14: seg(Lf, T); break; case 2: case 13: seg(T, R); break
      case 3: case 12: seg(Lf, R); break; case 4: case 11: seg(R, B); break
      case 6: case 9: seg(T, B); break; case 7: case 8: seg(Lf, B); break
      case 5: seg(Lf, T); seg(R, B); break; case 10: seg(T, R); seg(Lf, B); break
    }
  }
  ctx.stroke()
}

const off1 = document.createElement("canvas"), off2 = document.createElement("canvas")
let field: Float32Array | null = null
let geo: ReturnType<typeof sliceGeo> | null = null

export function draw(cv: HTMLCanvasElement, box: HTMLElement) {
  const v = S.vol[S.view]
  if (!v) { cv.width = cv.height = 0; field = null; geo = null; return }
  const G = (geo = sliceGeo()), { nu, nv } = G, n = nu * nv
  // Screen scale [px/mm]: preserves the real aspect ratio of the plane
  const s = Math.min(box.clientWidth / (nu * G.su), box.clientHeight / (nv * G.sv)) * S.zoom
  const pu = G.su * s, pv = G.sv * s, W = Math.round(nu * pu), H = Math.round(nv * pv)
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H }
  cv.style.left = (box.clientWidth - W) / 2 + S.pan[0] + "px"; cv.style.top = (box.clientHeight - H) / 2 + S.pan[1] + "px"
  const ctx = cv.getContext("2d")!; ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"
  off2.width = nu; off2.height = nv

  // Image: may be a finer array in which one dose-grid cell is split into fa x fa pixels within the plane
  const fa = v.meta.image?.factor || 1, fb = v.meta.ebrt_image?.factor || 1
  const A = sliceGeo(fa), inx = A.nu, iny = A.nv, inn = inx * iny
  off1.width = inx; off1.height = iny
  const g = off1.getContext("2d")!, im = g.createImageData(inx, iny), px = im.data, img = v.arr.image
  const [wc, ww] = S.winA || defaultWindow(S.view)
  const lo = wc - ww / 2
  // Overlay: EBRT CT mapped onto the BT grid by registration (BT view only)
  const img2 = S.view === "bt" ? (S.fusedDeform && v.arr.ebrt_image_def) || v.arr.ebrt_image : null, mode = img2 ? S.fusion : "bt"
  const [wc2, ww2] = S.winB, lo2 = wc2 - ww2 / 2, mix = S.mix
  const tu = Math.max(2, S.tile) * (inx / nu), tv = Math.max(2, S.tile) * (iny / nv)       // one checkerboard tile [image pixels]
  const B = img2 ? (fb === fa ? A : sliceGeo(fb)) : null, same = B === A
  const gray = (x: number, l: number, w: number) => Math.max(0, Math.min(255, ((x - l) / w) * 255))
  for (let i = 0; i < inn; i++) {
    const a = img ? gray(img[A.ix[i]], lo, ww) : 20
    const b = !img2 || !B ? 0 : gray(img2[same ? A.ix[i] : B.ix[(((i / inx | 0) * B.nv / iny) | 0) * B.nu + (((i % inx) * B.nu / inx) | 0)]], lo2, ww2)
    let r = a, gg = a, bb = a
    if (mode === "ebrt") r = gg = bb = b
    else if (mode === "blend") r = gg = bb = (1 - mix) * a + mix * b
    else if (mode === "checker") { if ((((i % inx) / tu | 0) + ((i / inx | 0) / tv | 0)) & 1) r = gg = bb = b }   // checkerboard: alternate BT / EBRT per tile
    else if (mode === "color") { r = bb = b; gg = a }        // BT = green, EBRT = magenta. Gray where they match
    px[4 * i] = r; px[4 * i + 1] = gg; px[4 * i + 2] = bb; px[4 * i + 3] = 255
  }
  g.putImageData(im, 0, 0); ctx.globalAlpha = 1; ctx.drawImage(off1, 0, 0, W, H)

  // Dose
  const f = (field = sliceField(G.ix)), sp = layerSpec(), [vmin, vmax] = currentRange()
  if (S.wash) {
    const g2 = off2.getContext("2d")!, w = g2.createImageData(nu, nv), q = w.data
    if (S.layer[S.view] === "diff" && S.view === "bt") {
      // Difference map: paint only where the magnitude exceeds vmin. Red where increased, blue where decreased, darker when larger
      for (let i = 0; i < n; i++) { const m = Math.abs(f[i]); if (m < vmin) continue
        const a = Math.min(1, (m - vmin) / (vmax - vmin)), up = f[i] > 0
        q[4 * i] = up ? 255 : 40; q[4 * i + 1] = up ? 70 : 130; q[4 * i + 2] = up ? 60 : 255; q[4 * i + 3] = 110 + 145 * a }
    } else
    for (let i = 0; i < n; i++) if (f[i] >= vmin) { const c = jet((f[i] - vmin) / (vmax - vmin)); q[4 * i] = c[0]; q[4 * i + 1] = c[1]; q[4 * i + 2] = c[2]; q[4 * i + 3] = 255 }
    g2.putImageData(w, 0, 0); ctx.globalAlpha = S.opacity; ctx.drawImage(off2, 0, 0, W, H); ctx.globalAlpha = 1
  }
  // Structures
  const mk = v.arr.masks, bin = new Float32Array(n)
  // Lines are drawn twice: a color line on top of a dark outline (halo). Keeps them visible over bright images and dose colors.
  // Targets (CTV, GTV) are thicker than OARs. The thickness is adjusted with the on-screen "line thickness" control.
  const lw = S.lineW || 1
  const stroke = (color: string, width: number, f2: Float32Array, level: number) => {
    ctx.lineJoin = "round"; ctx.lineCap = "round"
    ctx.strokeStyle = "rgba(0,0,0,0.75)"; ctx.lineWidth = width + 2.2; contour(ctx, f2, nu, nv, level, pu, pv)
    ctx.strokeStyle = color; ctx.lineWidth = width; contour(ctx, f2, nu, nv, level, pu, pv)
  }
  for (const st of v.meta.structures) {
    if (S.hidden.has(st.name)) continue
    let any = false; for (let i = 0; i < n; i++) { bin[i] = (mk[G.ix[i]] >> st.bit) & 1; if (bin[i]) any = true }
    if (!any) continue; stroke(st.color, (/CTV|GTV/i.test(st.name) ? 3.2 : 2.2) * lw, bin, 0.5)
  }
  // Isodose lines (each line can be toggled on and off)
  if (S.iso) { ctx.setLineDash([9 * lw, 4 * lw]); sp.levels.forEach((l, i) => { if (S.isoOff.has(i)) return; stroke(ISO_COLORS[i % 6], 2.2 * lw, f, l) }); ctx.setLineDash([]) }
  // dwell
  if (S.view === "bt" && S.dwell && S.detail?.initial) {
    const t = S.plan === "edited" && S.edited ? S.edited : S.plan === "proposed" && S.detail.plan?.proposed ? S.detail.plan.proposed.dwell_times_s : S.detail.initial.dwell_times_s
    const tmax = Math.max(...t, 1e-6), nz = v.meta.shape[0], cur = sliceIndex()
    v.meta.dwells.forEach((p: any, i: number) => {
      const [depth, x, y] = S.plane === "ax" ? [p.k, p.i, p.j] : S.plane === "co" ? [p.j, p.i, nz - 1 - p.k] : [p.i, p.j, nz - 1 - p.k]
      if (Math.abs(depth - cur) > 0.75) return
      ctx.beginPath(); ctx.arc((x + 0.5) * pu, (y + 0.5) * pv, 2 + 5 * Math.sqrt((t[i] || 0) / tmax), 0, 6.2832)
      ctx.strokeStyle = CH_COLORS[(p.channel - 1) % 6]; ctx.lineWidth = 1.5; ctx.stroke()
      if (!t[i]) { ctx.fillStyle = "#000"; ctx.fill() }
    })
  }
}

/** Value at the mouse position. null when outside the canvas. */
export function probe(cv: HTMLCanvasElement, e: { clientX: number; clientY: number }) {
  const v = S.vol[S.view]; if (!v || !field || !geo) return null
  const r = cv.getBoundingClientRect(), fu = (e.clientX - r.left) / r.width, fv = (e.clientY - r.top) / r.height
  if (fu < 0 || fv < 0 || fu >= 1 || fv >= 1) return null
  const o = Math.floor(fv * geo.nv) * geo.nu + Math.floor(fu * geo.nu), bits = v.arr.masks[geo.ix[o]]
  const fine = (f: number) => { const g = f === 1 ? geo! : sliceGeo(f); return g.ix[Math.floor(fv * g.nv) * g.nu + Math.floor(fu * g.nu)] }   // same position in the finer image array
  // The total EQD2 map is EBRT + (this fraction converted to EQD2 x number of fractions), so it reaches hundreds of Gy near the source.
  // To avoid misunderstanding, the physical dose of this fraction at that location is reported as well.
  const L = S.layer[S.view], d = S.view === "bt" ? S.dose[S.plan] || S.dose.initial : null
  let note = "", capped = false
  if (d && L !== "ebrt3" && L !== "diff") {
    const x = d[geo.ix[o]] * v.meta.dose_scale; capped = x >= v.meta.dose_cap - 0.01
    if (L !== "bt") note = `이번 fraction 물리선량 ${capped ? "≥" : ""}${x.toFixed(1)} Gy · ${L.startsWith("bteqd") ? "" : "EBRT + "}BT ${btFractions()}회분을 EQD2(α/β ${L.endsWith("10") ? 10 : 3})로 합산`
    else if (capped) note = `표시 상한 ${v.meta.dose_cap} Gy 이상`
  }
  return {
    value: field[o] as number, unit: layerSpec().unit, note, capped,
    image: (v.arr.image ? `${v.meta.image.modality === "CT" ? "HU" : "신호"} ${v.arr.image[fine(v.meta.image?.factor || 1)]}` : "") + (S.view === "bt" && v.arr.ebrt_image ? `, EBRT CT HU ${((S.fusedDeform && v.arr.ebrt_image_def) || v.arr.ebrt_image)[fine(v.meta.ebrt_image?.factor || 1)]}` : ""),
    structures: v.meta.structures.filter((s: any) => (bits >> s.bit) & 1).map((s: any) => s.name) as string[],
  }
}
// ---------------------------------------------------------------- Auxiliary planes (small windows)
const off3 = document.createElement("canvas"), off4 = document.createElement("canvas")
/** Width / height ratio of the plane's real extent */
export function planeAspect(plane: Plane) {
  const v = S.vol[S.view]; if (!v) return 1
  const [nz, ny, nx] = v.meta.shape, sp = v.meta.spacing
  return plane === "ax" ? (nx * sp[0]) / (ny * sp[1]) : plane === "co" ? (nx * sp[0]) / (nz * sp[2]) : (ny * sp[1]) / (nz * sp[2])
}
/** Positions (0~1) indicated by the vertical and horizontal lines within the plane, and the plane each line represents */
function crossOf(plane: Plane): { u: number; v: number; pu: Plane; pv: Plane } {
  const m = S.vol[S.view].meta, [nz, ny, nx] = m.shape, k = S.k[S.view], c = S.cut[S.view]
  const fi = (Math.min(c.i, nx - 1) + 0.5) / nx, fj = (Math.min(c.j, ny - 1) + 0.5) / ny, fk = 1 - (k + 0.5) / nz
  return plane === "ax" ? { u: fi, v: fj, pu: "sa", pv: "co" } : plane === "co" ? { u: fi, v: fk, pu: "sa", pv: "ax" } : { u: fj, v: fk, pu: "co", pv: "ax" }
}
/** Draws an auxiliary plane: image + dose colors + structure contours, plus lines marking the positions of the other two planes.
 *  The position of the plane shown large is a thick yellow line; the other plane is a thin line. */
export function drawMini(cv: HTMLCanvasElement, plane: Plane) {
  const v = S.vol[S.view]
  if (!v) { cv.width = cv.height = 0; return }
  const G = sliceGeo(1, plane), { nu, nv } = G, n = nu * nv
  const W = Math.max(1, Math.round((cv.clientWidth || 200) * (window.devicePixelRatio || 1))), H = Math.max(1, Math.round(W * (nv * G.sv) / (nu * G.su)))
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H }
  const ctx = cv.getContext("2d")!; ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"
  const fa = v.meta.image?.factor || 1, A = fa === 1 ? G : sliceGeo(fa, plane), img = v.arr.image
  off3.width = A.nu; off3.height = A.nv
  const g = off3.getContext("2d")!, im = g.createImageData(A.nu, A.nv), px = im.data
  const [wc, ww] = S.winA || defaultWindow(S.view), lo = wc - ww / 2
  for (let i = 0, m = A.nu * A.nv; i < m; i++) {
    const a = img ? Math.max(0, Math.min(255, ((img[A.ix[i]] - lo) / ww) * 255)) : 20
    px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = a; px[4 * i + 3] = 255
  }
  g.putImageData(im, 0, 0); ctx.globalAlpha = 1; ctx.drawImage(off3, 0, 0, W, H)
  if (S.wash && !(S.view === "bt" && S.layer.bt === "diff")) {
    const f = sliceField(G.ix), [vmin, vmax] = currentRange()
    off4.width = nu; off4.height = nv
    const g2 = off4.getContext("2d")!, w = g2.createImageData(nu, nv), q = w.data
    for (let i = 0; i < n; i++) if (f[i] >= vmin) { const c = jet((f[i] - vmin) / (vmax - vmin)); q[4 * i] = c[0]; q[4 * i + 1] = c[1]; q[4 * i + 2] = c[2]; q[4 * i + 3] = 255 }
    g2.putImageData(w, 0, 0); ctx.globalAlpha = S.opacity; ctx.drawImage(off4, 0, 0, W, H); ctx.globalAlpha = 1
  }
  const mk = v.arr.masks, bin = new Float32Array(n), dpr = window.devicePixelRatio || 1
  ctx.lineJoin = "round"; ctx.lineWidth = 1.3 * dpr
  for (const st of v.meta.structures) {
    if (S.hidden.has(st.name)) continue
    let any = false; for (let i = 0; i < n; i++) { bin[i] = (mk[G.ix[i]] >> st.bit) & 1; if (bin[i]) any = true }
    if (!any) continue; ctx.strokeStyle = st.color; contour(ctx, bin, nu, nv, 0.5, W / nu, H / nv)
  }
  const c = crossOf(plane)
  const line = (x0: number, y0: number, x1: number, y1: number, main: boolean) => {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1)
    ctx.strokeStyle = main ? "rgba(255,214,10,0.95)" : "rgba(125,211,252,0.6)"; ctx.lineWidth = (main ? 1.8 : 1) * dpr; ctx.stroke()
  }
  line(c.u * W, 0, c.u * W, H, c.pu === S.plane); line(0, c.v * H, W, c.v * H, c.pv === S.plane)
}
/** Moves the positions of the other two planes to the point clicked in an auxiliary plane (fu, fv = 0~1) */
export function pickMini(plane: Plane, fu: number, fv: number) {
  const v = S.vol[S.view]; if (!v) return
  const [nz, ny, nx] = v.meta.shape, cl = (x: number, m: number) => Math.max(0, Math.min(m - 1, Math.floor(x * m)))
  if (plane === "ax") { S.cut[S.view].i = cl(fu, nx); S.cut[S.view].j = cl(fv, ny) }
  else if (plane === "co") { S.cut[S.view].i = cl(fu, nx); S.k[S.view] = cl(1 - fv, nz) }
  else { S.cut[S.view].j = cl(fu, ny); S.k[S.view] = cl(1 - fv, nz) }
}
