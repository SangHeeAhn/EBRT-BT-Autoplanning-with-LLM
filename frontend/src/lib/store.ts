// Screen state and server communication. The flow of the old webapp/app.js was carried over as is.
/* eslint-disable @typescript-eslint/no-explicit-any */
import { useSyncExternalStore } from "react"

export const BUSY = ["queued", "preparing", "planning"]
export const VERDICT: Record<string, string> = { pass: "통과", pass_with_warnings: "통과 (경고 있음)", reject: "거절" }
export const fmt = (v: any, n = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(n))

type View = "bt" | "ebrt"
export const S = {
  token: "",
  health: null as any,
  healthError: false,
  cases: [] as any[],
  sel: null as null | { case: string; fx: number },
  detail: null as any,
  detailError: "",
  view: "bt" as View,
  vol: { bt: null as any, ebrt: null as any },
  volKey: "",
  dose: {} as Record<string, Uint16Array>,
  doseKey: "",
  lineW: 1,
  plan: "initial",
  layer: { bt: "total3", ebrt: "physical" } as Record<View, string>,
  k: { bt: 0, ebrt: 0 } as Record<View, number>,
  plane: "ax" as "ax" | "co" | "sa",                                      // plane being viewed
  cut: { bt: { j: 0, i: 0 }, ebrt: { j: 0, i: 0 } } as Record<View, { j: number; i: number }>,   // coronal(j) · sagittal(i) position
  isoOff: new Set<number>(),
  fusedDeform: false,                                                     // whether to view the overlaid EBRT CT as moved by deformable registration (default: rigid)                                              // isodose lines turned off (index)
  range: null as null | [number, number],
  opacity: 0.45,
  winA: null as null | [number, number],   // [level, width] of the base image (BT CT, or the EBRT CT on the EBRT screen). null = default
  winB: [40, 400] as [number, number],     // [level, width] of the EBRT CT overlaid on the BT screen
  tile: 16,                               // size of one checkerboard tile [voxels]
  fusion: "bt" as "bt" | "ebrt" | "blend" | "checker" | "color",
  mix: 0.5,
  wash: true,
  iso: true,
  dwell: true,
  hidden: new Set<string>(),
  edited: null as null | number[],
  editedGuard: null as any,
  editedKey: "",
  editedRev: 0,
  editSeq: 0,          // goes up every time the edited values change (used to discard validation responses that arrive late)
  zoom: 1,           // screen zoom (1 = fit to window)
  pan: [0, 0] as [number, number],   // screen pan [px]
  only: "",          // ?only=<case> in the URL: only that case is shown in the list (for demos and captures)
  editedMsg: "",
  lastUpdated: "",
  upload: { active: false, done: 0, total: 0, msg: "" },
}

let version = 0
const subs = new Set<() => void>()
export function emit() { version++; subs.forEach((f) => f()) }
export function useStore() {
  useSyncExternalStore((f) => { subs.add(f); return () => subs.delete(f) }, () => version)
  return S
}

// ---------------------------------------------------------------- API
export function initToken() {
  const u = new URL(location.href)
  const t = u.searchParams.get("token")
  if (t) { sessionStorage.setItem("ebrtbt_token", t); u.searchParams.delete("token"); history.replaceState(null, "", u) }
  S.token = sessionStorage.getItem("ebrtbt_token") || ""
  if (!S.token) { S.token = prompt("접속 토큰을 입력하십시오 (서버 실행 창에 표시됨)") || ""; sessionStorage.setItem("ebrtbt_token", S.token) }
}

export async function api(path: string, opt: any = {}): Promise<any> {
  const headers: Record<string, string> = { "X-Auth-Token": S.token, ...(opt.headers || {}) }
  let body = opt.body
  if (body && !(body instanceof Blob) && !(body instanceof ArrayBuffer)) { body = JSON.stringify(body); headers["Content-Type"] = "application/json" }
  const r = await fetch(path, { method: opt.method || (body ? "POST" : "GET"), headers, body })
  if (opt.binary && r.ok) return r.arrayBuffer()
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }))
  if (!r.ok && !opt.allow) throw new Error(j.error || `HTTP ${r.status}`)
  return j
}
/**
 * BT plan name used on screen. The folder number (fx<k>) is the plan index (Fraction Group), not the treatment fraction.
 * The number of fractions one plan covers is the RTPLAN's Number of Fractions Planned, and the total EQD2 being judged is the value for all of those fractions.
 */
export const planLabel = (k: number | string, n?: number | null) => `BT 계획 ${k}${n ? ` (${n} fx)` : ""}`
export const fxPath = (p = "") => `/api/cases/${S.sel!.case}/fx/${S.sel!.fx}${p}`

// ---------------------------------------------------------------- settings
export async function refreshHealth() {
  try { S.health = await api("/api/health"); S.healthError = false } catch { S.healthError = true }
  emit()
}
export async function saveSettings(patch: any) {
  const s = S.health?.settings || {}
  const body = { llm_model: s.llm_model || null, arm: s.arm, auto_plan: !!s.auto_plan, registration: s.registration || "rigid", ...patch }
  if (S.health) S.health.settings = { ...s, ...body }
  emit()
  try { await api("/api/settings", { body }) } catch (e: any) { alert(e.message) }
  refreshHealth()
}

// ---------------------------------------------------------------- upload
export async function upload(files: File[]) {
  files = files.filter((f) => f.size > 0 && !/\.(txt|json|png|jpg|pdf|xml|zip)$/i.test(f.name) && f.name !== "DICOMDIR")
  const U = S.upload
  if (!files.length) { U.msg = "올릴 DICOM 파일이 없습니다."; emit(); return }
  const sid = "u" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8)
  Object.assign(U, { active: true, done: 0, total: files.length, msg: "" }); emit()
  let failed = 0, next = 0
  const worker = async () => {
    while (next < files.length) {
      const f = files[next++]
      try { await api(`/api/upload?session=${sid}&name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }) } catch { failed++ }
      U.done++; U.msg = `전송 ${U.done}/${files.length}`; emit()
    }
  }
  await Promise.all([worker(), worker(), worker(), worker()])
  if (failed === files.length) { U.active = false; U.msg = "전송에 실패했습니다."; emit(); return }
  U.msg = "분류 중…"; emit()
  try {
    const r = await api("/api/ingest", { body: { session: sid } })
    const lines = r.reports.map((c: any) => {
      const fx = Object.keys(c.fractions).map((k) => "fx" + k).join(", ")
      return `${c.patient_label}: ${c.added}개 추가` + (c.ebrt_files ? `, EBRT ${c.ebrt_files}` : "") + (fx ? `, BT ${fx}` : "") + (c.skipped ? `, 중복 ${c.skipped}` : "") + c.warnings.map((w: string) => `\n  주의: ${w}`).join("")
    })
    U.msg = (lines.join("\n") || "DICOM으로 읽을 수 있는 파일이 없었습니다.") + (failed ? `\n전송 실패 ${failed}개` : "")
    await refreshCases()
    const c = r.reports.find((x: any) => x.added && Object.keys(x.fractions).length)
    if (c) select(c.case_id, Math.max(...Object.keys(c.fractions).map(Number)))
  } catch (e: any) { U.msg = "분류 실패: " + e.message }
  U.active = false; emit()
}

// ---------------------------------------------------------------- cases
export async function refreshCases() {
  let d
  try { d = await api("/api/cases") } catch { return }
  // Unsorted raw folders (those with neither BT fractions nor EBRT) are left out of the list
  S.cases = d.cases.filter((c: any) => (c.fractions.length || c.has_ebrt) && (!S.only || c.id === S.only)); emit()
  if (S.sel) {
    const c = d.cases.find((x: any) => x.id === S.sel!.case), f = c && c.fractions.find((x: any) => x.fx === S.sel!.fx)
    if (f && (f.updated !== S.lastUpdated || BUSY.includes(f.stage))) loadDetail()
  }
}
export function select(caseId: string, fx: number) {
  Object.assign(S, {
    sel: { case: caseId, fx }, detail: null, detailError: "", vol: { bt: null, ebrt: null }, volKey: "", dose: {}, doseKey: "",
    edited: null, editedGuard: null, editedKey: "", editedMsg: "", plan: "initial", hidden: new Set(), lastUpdated: "", range: null,
    layer: { bt: "total3", ebrt: "physical" },
  })
  S.editSeq++
  emit(); refreshCases(); loadDetail()
}

let loading = false
export async function loadDetail() {
  if (!S.sel || loading) return
  loading = true
  try {
    const d = await api(fxPath())
    if (!S.sel || d.case !== S.sel.case || d.fraction !== S.sel.fx) return
    S.detail = d; S.detailError = ""; S.lastUpdated = d.state.updated || ""
    if (d.state.stage === "new") { emit(); await api(fxPath("/prepare"), { body: { force: false } }); return }
    const planKey = d.plan ? d.plan.created : "none"
    if (S.editedKey !== planKey && d.initial) {
      S.editedKey = planKey; S.editedRev++; S.editSeq++; S.editedGuard = null; delete S.dose.edited
      S.edited = (d.plan && d.plan.proposed ? d.plan.proposed : d.initial).dwell_times_s.slice()
      S.plan = d.plan && d.plan.proposed ? "proposed" : "initial"
    }
    emit()
    await loadVolumes()
  } catch (e: any) { S.detailError = e.message; emit() }
  finally { loading = false }
}

async function loadVolumes() {
  const d = S.detail
  if (!d || !d.overview) return
  const key = `${d.case}/${d.fraction}/${d.overview.prepared_at}`
  if (S.volKey !== key) {
    const load = async (w: string) => {
      if (!d.views[w]) return null
      const meta = await api(fxPath(`/view/${w}/meta`)); const arr: any = {}
      const names = ["masks", ...Object.keys(meta.layers)]; if (meta.image.present) names.push("image"); if (meta.ebrt_image?.present) names.push("ebrt_image"); if (meta.ebrt_image?.deformable) names.push("ebrt_image_def")
      await Promise.all(names.map(async (n) => { const b = await api(fxPath(`/view/${w}/array/${n}`), { binary: true }); arr[n] = n === "image" || n.startsWith("ebrt_image") ? new Int16Array(b) : new Uint16Array(b) }))
      return { meta, arr }
    }
    const [bt, ebrt] = await Promise.all([load("bt"), load("ebrt")])
    if (!S.detail || S.detail !== d) return
    S.vol = { bt, ebrt }; S.volKey = key; S.dose = {}; S.doseKey = ""
    S.hidden = new Set([...(bt?.meta.structures || []), ...(ebrt?.meta.structures || [])].filter((s: any) => !s.known).map((s: any) => s.name))
    // Initial position: for BT the middle of the dwell positions, for EBRT the middle of the grid
    if (bt) { const dw = bt.meta.dwells, mid = (key: string, fallback: number) => (dw.length ? Math.round(dw.reduce((a: number, p: any) => a + p[key], 0) / dw.length) : fallback)
      S.k.bt = mid("k", bt.meta.shape[0] >> 1); S.cut.bt = { j: mid("j", bt.meta.shape[1] >> 1), i: mid("i", bt.meta.shape[2] >> 1) } }
    if (ebrt) { S.k.ebrt = ebrt.meta.shape[0] >> 1; S.cut.ebrt = { j: ebrt.meta.shape[1] >> 1, i: ebrt.meta.shape[2] >> 1 } }
    emit()
  }
  const dk = key + "/" + (d.plan ? d.plan.created : "none")
  if (S.doseKey !== dk && S.vol.bt) {
    S.dose.initial = S.dose.initial || new Uint16Array(await api(fxPath("/dose?plan=initial"), { binary: true }))
    delete S.dose.proposed
    if (d.plan && d.plan.proposed) S.dose.proposed = new Uint16Array(await api(fxPath("/dose?plan=proposed"), { binary: true }))
    if (S.detail !== d) return
    S.doseKey = dk                       // recorded only after the download succeeds (on failure it is downloaded again next time)
    if (S.plan !== "edited" || !S.dose.edited) S.plan = S.dose.proposed ? "proposed" : "initial"
    emit()
  }
}

// ---------------------------------------------------------------- actions
export async function runPlan() {
  try { await api(fxPath("/run"), { body: { arm: S.health?.settings?.arm || "vlm" } }) } catch (e: any) { alert(e.message) }
  refreshCases()
}
export async function reprepare() {
  if (!confirm("정합과 EQD2 계산을 처음부터 다시 합니다. 이전 조정안은 지워집니다.")) return
  try { await api(fxPath("/prepare"), { body: { force: true } }) } catch (e: any) { alert(e.message) }
  refreshCases()
}
/** Leave the registration result as is and rebuild only the display data (to use newly added display features). */
export async function rebuildView() {
  try { await api(fxPath("/view"), { body: {} }) } catch (e: any) { alert(e.message) }
  refreshCases()
}
export function setEdited(arr: number[], msg = "") { S.edited = arr.slice(); S.editedRev++; S.editSeq++; S.editedGuard = null; S.editedMsg = msg; emit() }
export async function validateEdited() {
  S.editedMsg = "검증 중…"; emit()
  // If the case was switched or more values were edited before the response arrived, discard that response (another plan's verdict must not be displayed)
  const sel = S.sel, seq = S.editSeq
  const stale = () => S.sel !== sel || S.editSeq !== seq
  try {
    const body = { choice: "edited", dwell_times: S.edited!.slice() }
    const [g, buf] = await Promise.all([api(fxPath("/validate"), { body }), api(fxPath("/dose"), { body, binary: true })])
    if (stale()) return
    S.editedGuard = g; S.dose.edited = new Uint16Array(buf); S.plan = "edited"; S.view = "bt"
    S.editedMsg = `편집안 판정: ${VERDICT[g.guard.verdict]}. 화면의 선량을 편집안으로 바꿨습니다.`
  } catch (e: any) { if (stale()) return; S.editedMsg = "검증 실패: " + e.message }
  emit()
}
export async function confirmPlan(body: any) {
  const r = await api(fxPath("/confirm"), { body: { ...body, dwell_times: S.edited }, allow: true })
  if (r.ok) { S.lastUpdated = ""; await loadDetail(); refreshCases() }
  return r
}
