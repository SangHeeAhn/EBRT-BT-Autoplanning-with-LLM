// 3D view of structures. Draws with WebGL the surfaces of the structure masks (dose grid) that have already been downloaded to the screen.
// Works without external libraries (offline environment).
/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useRef, useState } from "react"
import { X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { S as Store, emit, useStore } from "@/lib/store"
import { Check } from "./common"

type Part = { name: string; color: [number, number, number]; start: number; count: number }
type Mesh = { data: Float32Array; parts: Part[]; center: [number, number, number]; radius: number; ms: number }

const hex = (c: string): [number, number, number] => {
  const m = /^#?([0-9a-f]{6})$/i.exec(c || ""); if (!m) return [0.8, 0.8, 0.8]
  const n = parseInt(m[1], 16); return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]
}
// Screen coordinates: horizontal = patient left (+x), vertical = toward the head (+z), toward the viewer = anterior (-y)
const toView = (x: number, y: number, z: number): [number, number, number] => [x, z, -y]

/** For each structure, build triangles for the surface (voxel faces touching the outside). Normals are taken from the surrounding 5x5x5 voxels so that it looks smooth. */
function buildMesh(v: any): Mesh {
  const t0 = performance.now()
  const [nz, ny, nx] = v.meta.shape as number[], [sx, sy, sz] = v.meta.spacing as number[], mk: Uint16Array = v.arr.masks
  const sts: any[] = v.meta.structures, out: number[][] = sts.map(() => [])
  const at = (i: number, j: number, k: number) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : mk[(k * ny + j) * nx + i])
  const DIR = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]
  const nrm: (number[] | null)[] = sts.map(() => null)
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const b = mk[(k * ny + j) * nx + i]; if (!b) continue
    nrm.fill(null)
    for (let d = 0; d < 6; d++) {
      const D = DIR[d], open = b & ~at(i + D[0], j + D[1], k + D[2]); if (!open) continue
      for (let s = 0; s < sts.length; s++) {
        const bit = sts[s].bit; if (!((open >> bit) & 1)) continue
        let N = nrm[s]
        if (!N) {                                       // outward direction = opposite to the side where the inside voxels are concentrated
          let gx = 0, gy = 0, gz = 0
          for (let c = -2; c <= 2; c++) for (let bq = -2; bq <= 2; bq++) for (let a = -2; a <= 2; a++)
            if ((at(i + a, j + bq, k + c) >> bit) & 1) { gx -= a * sx; gy -= bq * sy; gz -= c * sz }
          const L = Math.hypot(gx, gy, gz)
          N = nrm[s] = L > 1e-6 ? toView(gx / L, gy / L, gz / L) : toView(D[0], D[1], D[2])
        }
        // Four corners of the face: half a cell along the face-direction axis, ±half a cell along the other two axes
        const ax = d >> 1, b1 = (ax + 1) % 3, b2 = (ax + 2) % 3, c0 = [i, j, k], o = out[s]
        const P = (u: number, w: number) => {
          const q = [c0[0], c0[1], c0[2]]; q[ax] += 0.5 * D[ax]; q[b1] += u; q[b2] += w
          const x = (q[0] + 0.5 - nx / 2) * sx, y = (q[1] + 0.5 - ny / 2) * sy, z = (q[2] + 0.5 - nz / 2) * sz
          if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z
          if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z
          const p = toView(x, y, z); o.push(p[0], p[1], p[2], N![0], N![1], N![2])
        }
        P(-0.5, -0.5); P(0.5, -0.5); P(0.5, 0.5); P(-0.5, -0.5); P(0.5, 0.5); P(-0.5, 0.5)
      }
    }
  }
  const total = out.reduce((a, o) => a + o.length, 0), data = new Float32Array(total), parts: Part[] = []
  let off = 0
  sts.forEach((st, s) => { data.set(out[s], off); parts.push({ name: st.name, color: hex(st.color), start: off / 6, count: out[s].length / 6 }); off += out[s].length })
  const has = total > 0, c = has ? toView((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2) : [0, 0, 0] as [number, number, number]
  const radius = has ? Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 : 100
  return { data, parts, center: c, radius, ms: Math.round(performance.now() - t0) }
}

const VS = `attribute vec3 p; attribute vec3 n; uniform mat3 R; uniform vec3 c0; uniform vec3 sc; uniform float size; varying vec3 vN;
void main(){ vec3 q = R * (p - c0); vN = R * n; gl_Position = vec4(q.x * sc.x, q.y * sc.y, -q.z * sc.z, 1.0); gl_PointSize = size; }`
const FS = `precision mediump float; uniform vec3 col; uniform float alpha; uniform float lit; varying vec3 vN;
void main(){ float d = abs(normalize(vN).z); float l = mix(1.0, 0.28 + 0.72 * d, lit); gl_FragColor = vec4(col * l, alpha); }`

const rot = (yaw: number, pitch: number) => {      // R = Rx(pitch) · Ry(yaw), column-major
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch)
  return [cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy]
}
const VIEWS: [string, [number, number]][] = [["앞", [0, 0]], ["뒤", [Math.PI, 0]], ["왼쪽", [-Math.PI / 2, 0]], ["오른쪽", [Math.PI / 2, 0]], ["위", [0, Math.PI / 2]]]
const AXES: [string, [number, number, number]][] = [["L", [1, 0, 0]], ["R", [-1, 0, 0]], ["P", [0, 1, 0]], ["A", [0, -1, 0]], ["S", [0, 0, 1]], ["I", [0, 0, -1]]]

export function Volume3D({ onClose }: { onClose: () => void }) {
  const S = useStore()
  const v = S.vol[S.view]
  const cv = useRef<HTMLCanvasElement>(null), box = useRef<HTMLDivElement>(null)
  const glr = useRef<{ gl: WebGLRenderingContext; prog: WebGLProgram; buf: WebGLBuffer; extra: WebGLBuffer } | null>(null)
  const [cam, setCam] = useState({ yaw: -0.5, pitch: 0.3, zoom: 1 }), [clear, setClear] = useState(false), [showCut, setShowCut] = useState(true), [size, setSize] = useState([0, 0])
  const [glError, setGlError] = useState("")
  const drag = useRef<{ x: number; y: number } | null>(null)
  const mesh = useMemo(() => (v ? buildMesh(v) : null), [v])

  useEffect(() => { const h = (e: KeyboardEvent) => { if (e.key === "Escape") onClose() }; window.addEventListener("keydown", h); return () => window.removeEventListener("keydown", h) }, [onClose])
  useEffect(() => {
    const el = box.current!; const ro = new ResizeObserver(() => setSize([el.clientWidth, el.clientHeight])); ro.observe(el)
    const wheel = (e: WheelEvent) => { e.preventDefault(); setCam((c) => ({ ...c, zoom: Math.max(0.3, Math.min(8, c.zoom * (e.deltaY > 0 ? 1 / 1.12 : 1.12))) })) }
    el.addEventListener("wheel", wheel, { passive: false })
    return () => { ro.disconnect(); el.removeEventListener("wheel", wheel) }
  }, [])
  useEffect(() => {          // set up WebGL, upload the surfaces
    const c = cv.current; if (!c || !mesh) return
    const gl = c.getContext("webgl", { antialias: true, alpha: false }) as WebGLRenderingContext | null
    if (!gl) { setGlError("이 브라우저에서는 WebGL을 쓸 수 없어 3D를 그릴 수 없습니다."); return }
    const sh = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s }
    const prog = gl.createProgram()!; gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { setGlError("3D 그리기 준비에 실패했습니다."); return }
    const buf = gl.createBuffer()!, extra = gl.createBuffer()!
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, mesh.data, gl.STATIC_DRAW)
    glr.current = { gl, prog, buf, extra }
    setSize((s) => [...s])
    return () => { gl.deleteBuffer(buf); gl.deleteBuffer(extra); gl.deleteProgram(prog); glr.current = null }
  }, [mesh])

  const R = rot(cam.yaw, cam.pitch)
  useEffect(() => {          // draw
    const g = glr.current, c = cv.current
    if (!g || !c || !mesh || !v || !size[0]) return
    const { gl, prog, buf, extra } = g, dpr = window.devicePixelRatio || 1, W = Math.round(size[0] * dpr), H = Math.round(size[1] * dpr)
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
    gl.viewport(0, 0, W, H); gl.clearColor(0.03, 0.03, 0.035, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.useProgram(prog)
    const U = (n: string) => gl.getUniformLocation(prog, n), m = Math.min(W, H), s = (0.88 * cam.zoom) / mesh.radius
    const [nz, ny, nx] = v.meta.shape as number[], [sx, sy, sz] = v.meta.spacing as number[]
    gl.uniformMatrix3fv(U("R"), false, new Float32Array(R)); gl.uniform3fv(U("c0"), mesh.center)
    gl.uniform3f(U("sc"), (s * m) / W, (s * m) / H, 1 / (Math.hypot(nx * sx, ny * sy, nz * sz) + mesh.radius))
    const ap = gl.getAttribLocation(prog, "p"), an = gl.getAttribLocation(prog, "n")
    const bind = (b: WebGLBuffer) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(ap); gl.enableVertexAttribArray(an); gl.vertexAttribPointer(ap, 3, gl.FLOAT, false, 24, 0); gl.vertexAttribPointer(an, 3, gl.FLOAT, false, 24, 12) }
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND)

    // Dwell positions and the outline of the slice being viewed now (opaque, drawn first)
    const ex: number[] = [], P = (x: number, y: number, z: number) => { const p = toView(x, y, z); ex.push(p[0], p[1], p[2], 0, 0, 1) }
    const dw: any[] = Store.view === "bt" && Store.dwell ? v.meta.dwells || [] : []
    dw.forEach((d) => P((d.i + 0.5 - nx / 2) * sx, (d.j + 0.5 - ny / 2) * sy, (d.k + 0.5 - nz / 2) * sz))
    if (showCut) {
      const hx = (nx * sx) / 2, hy = (ny * sy) / 2, hz = (nz * sz) / 2, k = Store.k[Store.view], c2 = Store.cut[Store.view]
      const q: number[][] = Store.plane === "ax" ? (() => { const z = (k + 0.5 - nz / 2) * sz; return [[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]] })()
        : Store.plane === "co" ? (() => { const y = (c2.j + 0.5 - ny / 2) * sy; return [[-hx, y, -hz], [hx, y, -hz], [hx, y, hz], [-hx, y, hz]] })()
        : (() => { const x = (c2.i + 0.5 - nx / 2) * sx; return [[x, -hy, -hz], [x, hy, -hz], [x, hy, hz], [x, -hy, hz]] })()
      for (let a = 0; a < 4; a++) { P(q[a][0], q[a][1], q[a][2]); const b = q[(a + 1) % 4]; P(b[0], b[1], b[2]) }
    }
    if (ex.length) {
      bind(extra); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ex), gl.DYNAMIC_DRAW)
      gl.uniform1f(U("lit"), 0); gl.uniform1f(U("alpha"), 1)
      if (dw.length) { gl.uniform3f(U("col"), 1, 1, 1); gl.uniform1f(U("size"), 4 * dpr); gl.drawArrays(gl.POINTS, 0, dw.length) }
      if (showCut) { gl.uniform3f(U("col"), 1, 0.84, 0.04); gl.drawArrays(gl.LINES, dw.length, 8) }
    }
    bind(buf); gl.uniform1f(U("lit"), 1)
    if (clear) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false) }
    gl.uniform1f(U("alpha"), clear ? 0.45 : 1)
    for (const p of mesh.parts) { if (!p.count || Store.hidden.has(p.name)) continue; gl.uniform3fv(U("col"), p.color); gl.drawArrays(gl.TRIANGLES, p.start, p.count) }
    gl.depthMask(true)
  })

  // Orientation labels: move the axis end points onto the screen with the same rotation
  const m = Math.min(size[0], size[1]) || 1
  const labels = AXES.map(([t, a]) => { const p = toView(a[0], a[1], a[2]); const x = R[0] * p[0] + R[3] * p[1] + R[6] * p[2], y = R[1] * p[0] + R[4] * p[1] + R[7] * p[2]
    return { t, left: size[0] / 2 + x * m * 0.46, top: size[1] / 2 - y * m * 0.46 } })
  const tri = mesh ? mesh.data.length / 18 : 0

  return <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-6" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
    <div className="panel flex h-[min(88vh,60rem)] w-[min(92vw,90rem)] flex-col gap-3 p-5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <h2 className="text-xl font-semibold tracking-tight">구조물 3D</h2>
        <div className="inline-flex rounded-lg bg-muted p-1">{VIEWS.map(([t, [yaw, pitch]]) => <button key={t} onClick={() => setCam((c) => ({ ...c, yaw, pitch }))}
          className="rounded-md px-3 py-1.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-background hover:text-foreground dark:hover:bg-white/12">{t}</button>)}</div>
        <Check label="반투명" checked={clear} onChange={(e) => setClear(e.target.checked)} />
        <Check label="지금 보는 단면 위치" checked={showCut} onChange={(e) => setShowCut(e.target.checked)} />
        <Button variant="ghost" size="icon" className="ml-auto" onClick={onClose} aria-label="닫기"><X /></Button>
      </div>
      <div className="flex min-h-0 flex-1 gap-4">
        <div ref={box} className="relative min-w-0 flex-1 overflow-hidden rounded-xl bg-black ring-1 ring-border">
          <canvas ref={cv} className="absolute inset-0 size-full cursor-grab touch-none active:cursor-grabbing"
            onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY }; e.currentTarget.setPointerCapture(e.pointerId) }}
            onPointerMove={(e) => { const d = drag.current; if (!d) return; const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY
              setCam((c) => ({ ...c, yaw: c.yaw + dx * 0.008, pitch: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, c.pitch + dy * 0.008)) })) }}
            onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }} />
          {labels.map((l) => <span key={l.t} className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 text-sm font-semibold text-amber-300/80" style={{ left: l.left, top: l.top }}>{l.t}</span>)}
          {(glError || !tri) && <div className="absolute inset-0 flex items-center justify-center p-8 text-center text-neutral-400">{glError || "표시할 구조물이 없습니다."}</div>}
          <div className="pointer-events-none absolute right-3 bottom-3 rounded-lg bg-black/55 px-2 py-1 text-xs text-neutral-300">끌기: 회전 / 휠: 확대·축소 / Esc: 닫기</div>
        </div>
        <div className="w-[clamp(12rem,13vw,18rem)] shrink-0 overflow-auto text-sm">
          <div className="mb-2 font-medium text-muted-foreground">구조물 (cm³)</div>
          {(v?.meta.structures || []).map((s: any) => <Check key={s.name} checked={!S.hidden.has(s.name)} className="py-0.5"
            onChange={(e) => { if (e.target.checked) Store.hidden.delete(s.name); else Store.hidden.add(s.name); emit() }}
            label={<><span className="size-3 rounded-[4px]" style={{ background: s.color }} />{s.name}<span className="ml-auto text-muted-foreground tabular-nums">{s.volume_cm3}</span></>} />)}
          <p className="mt-4 text-xs leading-relaxed text-muted-foreground">흰 점은 dwell 위치, 노란 테두리는 지금 보는 단면입니다. 겉면은 {v ? v.meta.spacing[0] : 2} mm 선량 격자의 구조물 마스크로 만들어 계단 모양이 남습니다. 모양과 위치 관계를 보는 용도이며 치수 판독용이 아닙니다.</p>
          {mesh && <p className="mt-2 text-xs text-muted-foreground tabular-nums">삼각형 {tri.toLocaleString()}개, 만드는 데 {mesh.ms} ms</p>}
        </div>
      </div>
    </div>
  </div>
}
