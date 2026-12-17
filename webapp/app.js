/* EBRT + BT plan review screen. Works without external libraries (for the intranet). */
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, n = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(n));
const BUSY = ["queued", "preparing", "planning"];
const ISO_COLORS = ["#5aa9ff", "#39d98a", "#ffe14d", "#ff9f1a", "#ff4d4d", "#ff5cf0"];
const CH_COLORS = ["#ffffff", "#7fe0ff", "#ffd27f", "#b6ff8a", "#ff9ec4", "#c9b3ff"];

const S = {
  token: "", cases: [], sel: null, detail: null, view: "bt",
  vol: { bt: null, ebrt: null }, volKey: "", dose: {}, doseKey: "",
  plan: "initial", layer: { bt: "total3", ebrt: "physical" }, k: { bt: 0, ebrt: 0 },
  hidden: new Set(), edited: null, editedGuard: null, editedKey: "", field: null, lastUpdated: "",
};

// ---------------------------------------------------------------- API
(function initToken() {
  const u = new URL(location.href);
  const t = u.searchParams.get("token");
  if (t) { sessionStorage.setItem("ebrtbt_token", t); u.searchParams.delete("token"); history.replaceState(null, "", u); }
  S.token = sessionStorage.getItem("ebrtbt_token") || "";
  if (!S.token) { S.token = prompt("접속 토큰을 입력하십시오 (서버 실행 창에 표시됨)") || ""; sessionStorage.setItem("ebrtbt_token", S.token); }
})();

async function api(path, opt = {}) {
  const headers = { "X-Auth-Token": S.token, ...(opt.headers || {}) };
  let body = opt.body;
  if (body && !(body instanceof Blob) && !(body instanceof ArrayBuffer)) { body = JSON.stringify(body); headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, { method: opt.method || (body ? "POST" : "GET"), headers, body });
  if (opt.binary && r.ok) return r.arrayBuffer();
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok && !opt.allow) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
const fxPath = (p = "") => `/api/cases/${S.sel.case}/fx/${S.sel.fx}${p}`;

// ---------------------------------------------------------------- Top settings
async function refreshHealth() {
  try {
    const h = await api("/api/health");
    $("llmDot").className = "dot " + (h.llm.ok ? "ok" : "bad");
    $("llmText").textContent = h.llm.ok ? "LLM 연결됨" : "LLM 연결 안 됨";
    $("llmText").title = h.llm.error || h.settings.llm_base_url;
    const sel = $("selModel");
    if (document.activeElement !== sel) {
      const cur = h.settings.llm_model || "";
      sel.innerHTML = `<option value="">자동 선택</option>` + h.llm.models.map((m) => `<option ${m === cur ? "selected" : ""}>${esc(m)}</option>`).join("");
    }
    if (document.activeElement !== $("selArm")) $("selArm").value = h.settings.arm;
    $("chkAuto").checked = !!h.settings.auto_plan;
    $("queueText").textContent = h.current ? `계산 중: fx${h.current.fx}${h.queue ? ` (+${h.queue} 대기)` : ""}` : "";
  } catch (e) { $("llmDot").className = "dot bad"; $("llmText").textContent = "서버 응답 없음"; }
}
const saveSettings = () => api("/api/settings", { body: { llm_model: $("selModel").value || null, arm: $("selArm").value, auto_plan: $("chkAuto").checked } }).then(refreshHealth).catch((e) => alert(e.message));
["selModel", "selArm", "chkAuto"].forEach((id) => $(id).addEventListener("change", saveSettings));

// ---------------------------------------------------------------- Upload
async function entryFiles(entry) {
  if (entry.isFile) return [await new Promise((ok, no) => entry.file(ok, no))];
  const rd = entry.createReader(); let out = [];
  for (;;) { const batch = await new Promise((ok, no) => rd.readEntries(ok, no)); if (!batch.length) break; for (const e of batch) out = out.concat(await entryFiles(e)); }
  return out;
}
async function upload(files) {
  files = files.filter((f) => f.size > 0 && !/\.(txt|json|png|jpg|pdf|xml|zip)$/i.test(f.name) && f.name !== "DICOMDIR");
  if (!files.length) { $("upMsg").textContent = "올릴 DICOM 파일이 없습니다."; return; }
  const sid = "u" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const prog = $("upProg"); prog.hidden = false; prog.max = files.length; prog.value = 0;
  let done = 0, failed = 0, next = 0;
  const worker = async () => {
    while (next < files.length) {
      const f = files[next++];
      try { await api(`/api/upload?session=${sid}&name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }); } catch (e) { failed++; }
      prog.value = ++done; $("upMsg").textContent = `전송 ${done}/${files.length}`;
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
  if (failed === files.length) { prog.hidden = true; $("upMsg").textContent = "전송에 실패했습니다."; return; }
  $("upMsg").textContent = "분류 중…";
  try {
    const r = await api("/api/ingest", { body: { session: sid } });
    const lines = r.reports.map((c) => {
      const fx = Object.keys(c.fractions).map((k) => "fx" + k).join(", ");
      return `${c.patient_label}: ${c.added}개 추가` + (c.ebrt_files ? `, EBRT ${c.ebrt_files}` : "") + (fx ? `, BT ${fx}` : "") + (c.skipped ? `, 중복 ${c.skipped}` : "") + c.warnings.map((w) => `\n  ⚠ ${w}`).join("");
    });
    $("upMsg").textContent = (lines.join("\n") || "DICOM으로 읽을 수 있는 파일이 없었습니다.") + (failed ? `\n전송 실패 ${failed}개` : "");
    $("upMsg").style.whiteSpace = "pre-line";
    await refreshCases();
    const c = r.reports.find((x) => x.added && Object.keys(x.fractions).length);
    if (c) select(c.case_id, Math.max(...Object.keys(c.fractions).map(Number)));
  } catch (e) { $("upMsg").textContent = "분류 실패: " + e.message; }
  prog.hidden = true;
}
$("btnFiles").onclick = () => $("inFiles").click();
$("btnFolder").onclick = () => $("inFolder").click();
$("inFiles").onchange = (e) => { upload([...e.target.files]); e.target.value = ""; };
$("inFolder").onchange = (e) => { upload([...e.target.files]); e.target.value = ""; };
const dz = $("dropzone");
["dragenter", "dragover"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", async (e) => {
  const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  let files = [];
  if (entries.length) for (const en of entries) files = files.concat(await entryFiles(en)); else files = [...e.dataTransfer.files];
  upload(files);
});

// ---------------------------------------------------------------- Case list
const badge = (f) => {
  if (BUSY.includes(f.stage)) return `<span class="badge busy">${esc(f.stage_text)}</span>`;
  if (f.stage === "error") return `<span class="badge reject">오류</span>`;
  const v = f.stage === "confirmed" ? null : (f.proposed_verdict || f.verdict);
  return `<span class="badge ${v || ""}">${esc(f.stage_text)}</span>`;
};
async function refreshCases() {
  let d; try { d = await api("/api/cases"); } catch (e) { return; }
  S.cases = d.cases;
  $("caseList").innerHTML = d.cases.length ? d.cases.map((c) => `
    <div class="case"><div class="name">${esc(c.label)}${c.has_ebrt ? "" : ' <span class="muted small">(EBRT 없음)</span>'}</div>
    ${c.fractions.map((f) => `<div class="fx ${S.sel && S.sel.case === c.id && S.sel.fx === f.fx ? "on" : ""}" data-case="${esc(c.id)}" data-fx="${f.fx}"><span>BT fx${f.fx}</span>${badge(f)}</div>`).join("") || `<div class="muted small">${esc(c.note || "")}</div>`}
    </div>`).join("") : `<p class="muted">아직 케이스가 없습니다.</p>`;
  document.querySelectorAll(".fx").forEach((el) => (el.onclick = () => select(el.dataset.case, +el.dataset.fx)));
  if (S.sel) {
    const c = d.cases.find((x) => x.id === S.sel.case), f = c && c.fractions.find((x) => x.fx === S.sel.fx);
    if (f && (f.updated !== S.lastUpdated || BUSY.includes(f.stage))) loadDetail();
  }
}
function select(caseId, fx) {
  S.sel = { case: caseId, fx }; S.detail = null; S.vol = { bt: null, ebrt: null }; S.volKey = ""; S.dose = {}; S.doseKey = "";
  S.edited = null; S.editedGuard = null; S.editedKey = ""; S.plan = "initial"; S.hidden = new Set(); S.lastUpdated = "";
  $("detail").innerHTML = `<p class="muted pad">불러오는 중…</p>`;
  refreshCases(); loadDetail();
}

// ---------------------------------------------------------------- Detail
let loading = false;
async function loadDetail() {
  if (!S.sel || loading) return;
  loading = true;
  try {
    const d = await api(fxPath());
    if (!S.sel || d.case !== S.sel.case || d.fraction !== S.sel.fx) return;
    S.detail = d; S.lastUpdated = d.state.updated || "";
    if (d.state.stage === "new") { await api(fxPath("/prepare"), { body: {} }); return; }
    const planKey = d.plan ? d.plan.created : "none";
    if (S.editedKey !== planKey && d.initial) {
      S.editedKey = planKey; S.editedGuard = null; delete S.dose.edited;
      S.edited = (d.plan && d.plan.proposed ? d.plan.proposed : d.initial).dwell_times_s.slice();
      S.plan = d.plan && d.plan.proposed ? "proposed" : "initial";
    }
    renderDetail();
    await loadVolumes();
  } catch (e) { $("detail").innerHTML = `<p class="pad note bad">${esc(e.message)}</p>`; }
  finally { loading = false; }
}

async function loadVolumes() {
  const d = S.detail; if (!d || !d.overview) return;
  const key = `${d.case}/${d.fraction}/${d.overview.prepared_at}`;
  if (S.volKey !== key) {
    const load = async (w) => {
      if (!d.views[w]) return null;
      const meta = await api(fxPath(`/view/${w}/meta`)); const arr = {};
      const names = ["masks", ...Object.keys(meta.layers)]; if (meta.image.present) names.push("image");
      await Promise.all(names.map(async (n) => { const b = await api(fxPath(`/view/${w}/array/${n}`), { binary: true }); arr[n] = n === "image" ? new Int16Array(b) : new Uint16Array(b); }));
      return { meta, arr };
    };
    const [bt, ebrt] = await Promise.all([load("bt"), load("ebrt")]);
    if (!S.detail || S.detail !== d) return;
    S.vol = { bt, ebrt }; S.volKey = key; S.dose = {}; S.doseKey = "";
    if (bt) { const ks = bt.meta.dwells.map((p) => p.k); S.k.bt = Math.round(ks.reduce((a, b) => a + b, 0) / Math.max(ks.length, 1)); }
    if (ebrt) S.k.ebrt = Math.floor(ebrt.meta.shape[0] / 2);
    setupView();
  }
  const dk = key + "/" + (d.plan ? d.plan.created : "none");
  if (S.doseKey !== dk && S.vol.bt) {
    S.doseKey = dk;
    S.dose.initial = S.dose.initial || new Uint16Array(await api(fxPath("/dose?plan=initial"), { binary: true }));
    delete S.dose.proposed;
    if (d.plan && d.plan.proposed) S.dose.proposed = new Uint16Array(await api(fxPath("/dose?plan=proposed"), { binary: true }));
    if (S.plan !== "edited" || !S.dose.edited) S.plan = S.dose.proposed ? "proposed" : "initial";
    setupView();
  }
}

// ---------------------------------------------------------------- Viewer
const LAYERS = {
  bt: [["total3", "예측 총 EQD2 (α/β=3, OAR)"], ["total10", "예측 총 EQD2 (α/β=10, 표적)"], ["bt", "이번 fraction 물리선량"], ["ebrt3", "EBRT EQD2 (α/β=3)"]],
  ebrt: [["physical", "EBRT 물리선량"], ["eqd3", "EBRT EQD2 (α/β=3)"], ["eqd10", "EBRT EQD2 (α/β=10)"]],
};
function rxEbrt() { const ph = S.detail?.overview?.course?.ebrt?.phases || []; return ph.reduce((a, p) => a + p.dose_gy, 0) || 45; }
function layerSpec() {
  const L = S.layer[S.view], rx = S.detail?.overview?.bt?.prescription_gy || 7, e = rxEbrt();
  if (S.view === "bt") {
    if (L === "bt") return { range: [0.25 * rx, 2.5 * rx], levels: [0.5, 1, 1.5, 2].map((f) => +(f * rx).toFixed(1)), unit: "Gy/fx" };
    if (L === "ebrt3") return { range: [0.5 * e, 1.2 * e], levels: [0.8 * e, 0.95 * e, e, 1.1 * e].map((v) => +v.toFixed(1)), unit: "Gy EQD2" };
    return { range: [50, 120], levels: L === "total3" ? [50, 65, 75, 80, 90, 120] : [60, 75, 85, 90, 95, 140], unit: "Gy EQD2" };
  }
  return { range: [0.3 * e, 1.15 * e], levels: [0.5 * e, 0.9 * e, 0.95 * e, e, 1.07 * e].map((v) => +v.toFixed(1)), unit: L === "physical" ? "Gy" : "Gy EQD2" };
}
function setupView() {
  const v = S.vol[S.view];
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.view === S.view));
  $("empty").style.display = v ? "none" : "flex";
  $("empty").textContent = !S.sel ? "왼쪽에서 케이스의 fraction을 선택하거나 DICOM을 올리십시오."
    : S.detail && BUSY.includes(S.detail.state.stage) && !v ? "정합·EQD2 계산 중입니다…"
    : S.view === "ebrt" ? "EBRT 선량(RTDOSE)이 없어 표시할 수 없습니다." : "표시할 데이터가 아직 없습니다.";
  $("lblPlan").style.display = $("lblDwell").style.display = S.view === "bt" ? "" : "none";
  if (!v) { const c = $("cv"); c.width = c.height = 0; $("structList").innerHTML = $("isoLegend").innerHTML = ""; return; }
  $("selLayer").innerHTML = LAYERS[S.view].map(([k, t]) => `<option value="${k}" ${k === S.layer[S.view] ? "selected" : ""}>${t}</option>`).join("");
  [...$("selPlan").options].forEach((o) => (o.disabled = !S.dose[o.value]));
  if (!S.dose[S.plan]) S.plan = S.dose.proposed ? "proposed" : "initial";
  $("selPlan").value = S.plan;
  const sp = layerSpec(); $("vmin").value = sp.range[0].toFixed(0); $("vmax").value = sp.range[1].toFixed(0);
  $("slice").max = v.meta.shape[0] - 1; $("slice").value = S.k[S.view];
  $("structList").innerHTML = v.meta.structures.map((s) => `<label class="st"><input type="checkbox" data-s="${esc(s.name)}" ${S.hidden.has(s.name) ? "" : "checked"}><span class="sw" style="background:${s.color}"></span>${esc(s.name)} <span class="muted">${s.volume_cm3}</span></label>`).join("") || `<span class="muted small">구조물 없음</span>`;
  $("structList").querySelectorAll("input").forEach((c) => (c.onchange = () => { c.checked ? S.hidden.delete(c.dataset.s) : S.hidden.add(c.dataset.s); draw(); }));
  $("isoLegend").innerHTML = sp.levels.map((l, i) => `<div class="iso"><span class="sw" style="background:${ISO_COLORS[i % 6]}"></span>${l} ${sp.unit}</div>`).join("");
  const m = v.meta;
  $("viewNote").textContent = S.view === "bt"
    ? [`지도: ${m.total_text}`, m.ebrt_source, m.tilt_deg > 0.5 ? `윤곽 평면 기울기 ${m.tilt_deg}°` : "", ...m.notes].filter(Boolean).join(" · ")
    : "EBRT CT 좌표. " + (m.phases || []).map((p) => `${p.label || "plan"} ${p.fractions} fx, 최대 ${p.max_gy} Gy`).join(" / ");
  draw();
}

function sliceField() {
  const v = S.vol[S.view], [nz, ny, nx] = v.meta.shape, n = nx * ny, off = S.k[S.view] * n, L = S.layer[S.view];
  const f = new Float32Array(n), a = v.arr, ly = v.meta.layers;
  if (S.view === "ebrt") { const sc = ly[L].scale, src = a[L]; for (let i = 0; i < n; i++) f[i] = src[off + i] * sc; return f; }
  const ab = L === "total10" ? 10 : 3, m = v.meta;
  const e = a["ebrt" + ab], es = e ? ly["ebrt" + ab].scale : 0, eu = m.ebrt_uniform_eqd2[String(ab)];
  if (L === "ebrt3") { for (let i = 0; i < n; i++) f[i] = e ? e[off + i] * es : eu; return f; }
  const d = S.dose[S.plan] || S.dose.initial; if (!d) return f;
  const ds = m.dose_scale;
  if (L === "bt") { for (let i = 0; i < n; i++) f[i] = d[off + i] * ds; return f; }
  const p = a["prev" + ab], ps = p ? ly["prev" + ab].scale : 0, mult = m.multiplier;
  for (let i = 0; i < n; i++) { const x = d[off + i] * ds; f[i] = (e ? e[off + i] * es : eu) + (p ? p[off + i] * ps : 0) + mult * x * (x + ab) / (2 + ab); }
  return f;
}
function jet(t) { t = Math.min(1, Math.max(0, t)); const c = (x) => Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - x)))); return [c(3), c(2), c(1)]; }

/* marching squares: draws the level isoline of the value grid f(nx x ny) as a ctx path (voxel-center coordinates). */
function contour(ctx, f, nx, ny, level, s) {
  ctx.beginPath();
  const P = (x, y) => [(x + 0.5) * s, (y + 0.5) * s];
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const a = f[j * nx + i], b = f[j * nx + i + 1], c = f[(j + 1) * nx + i + 1], d = f[(j + 1) * nx + i];
    const idx = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (c > level ? 4 : 0) | (d > level ? 8 : 0);
    if (idx === 0 || idx === 15) continue;
    const T = P(i + (level - a) / (b - a), j), R = P(i + 1, j + (level - b) / (c - b));
    const B = P(i + (level - d) / (c - d), j + 1), Lf = P(i, j + (level - a) / (d - a));
    const seg = (p, q) => { ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); };
    switch (idx) {
      case 1: case 14: seg(Lf, T); break; case 2: case 13: seg(T, R); break;
      case 3: case 12: seg(Lf, R); break; case 4: case 11: seg(R, B); break;
      case 6: case 9: seg(T, B); break; case 7: case 8: seg(Lf, B); break;
      case 5: seg(Lf, T); seg(R, B); break; case 10: seg(T, R); seg(Lf, B); break;
    }
  }
  ctx.stroke();
}

const off1 = document.createElement("canvas"), off2 = document.createElement("canvas");
function draw() {
  const v = S.vol[S.view]; if (!v) return;
  const [nz, ny, nx] = v.meta.shape, n = nx * ny, k = S.k[S.view], off = k * n;
  const box = $("canvasBox"), s = Math.max(1, Math.min(box.clientWidth / nx, box.clientHeight / ny));
  const cv = $("cv"), W = Math.round(nx * s), H = Math.round(ny * s);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  cv.style.left = Math.max(0, (box.clientWidth - W) / 2) + "px"; cv.style.top = Math.max(0, (box.clientHeight - H) / 2) + "px";
  const ctx = cv.getContext("2d"); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  off1.width = off2.width = nx; off1.height = off2.height = ny;

  // Image
  const g = off1.getContext("2d"), im = g.createImageData(nx, ny), px = im.data, img = v.arr.image;
  let [wc, ww] = v.meta.image.modality === "CT" || !v.meta.image.present ? $("selWin").value.split(",").map(Number) : v.meta.image.window;
  const lo = wc - ww / 2;
  for (let i = 0; i < n; i++) { const q = img ? Math.max(0, Math.min(255, ((img[off + i] - lo) / ww) * 255)) : 20; px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = q; px[4 * i + 3] = 255; }
  g.putImageData(im, 0, 0); ctx.globalAlpha = 1; ctx.drawImage(off1, 0, 0, W, H);

  // Dose
  const f = (S.field = sliceField()), sp = layerSpec();
  const vmin = parseFloat($("vmin").value) || sp.range[0], vmax = Math.max(parseFloat($("vmax").value) || sp.range[1], vmin + 1e-3);
  if ($("chkWash").checked) {
    const g2 = off2.getContext("2d"), w = g2.createImageData(nx, ny), q = w.data;
    for (let i = 0; i < n; i++) if (f[i] >= vmin) { const c = jet((f[i] - vmin) / (vmax - vmin)); q[4 * i] = c[0]; q[4 * i + 1] = c[1]; q[4 * i + 2] = c[2]; q[4 * i + 3] = 255; }
    g2.putImageData(w, 0, 0); ctx.globalAlpha = parseFloat($("opacity").value); ctx.drawImage(off2, 0, 0, W, H); ctx.globalAlpha = 1;
  }
  // Structures
  const mk = v.arr.masks, bin = new Float32Array(n);
  ctx.lineWidth = 1.6;
  for (const st of v.meta.structures) {
    if (S.hidden.has(st.name)) continue;
    let any = false; for (let i = 0; i < n; i++) { bin[i] = (mk[off + i] >> st.bit) & 1; if (bin[i]) any = true; }
    if (!any) continue; ctx.strokeStyle = st.color; contour(ctx, bin, nx, ny, 0.5, s);
  }
  // Isodose lines
  if ($("chkIso").checked) { ctx.lineWidth = 1.2; ctx.setLineDash([5, 3]); sp.levels.forEach((l, i) => { ctx.strokeStyle = ISO_COLORS[i % 6]; contour(ctx, f, nx, ny, l, s); }); ctx.setLineDash([]); }
  // dwell
  if (S.view === "bt" && $("chkDwell").checked && S.detail?.initial) {
    const t = S.plan === "edited" ? S.edited : S.plan === "proposed" && S.detail.plan?.proposed ? S.detail.plan.proposed.dwell_times_s : S.detail.initial.dwell_times_s;
    const tmax = Math.max(...t, 1e-6);
    v.meta.dwells.forEach((p, i) => {
      if (Math.abs(p.k - k) > 0.75) return;
      ctx.beginPath(); ctx.arc((p.i + 0.5) * s, (p.j + 0.5) * s, 2 + 5 * Math.sqrt((t[i] || 0) / tmax), 0, 6.2832);
      ctx.strokeStyle = CH_COLORS[(p.channel - 1) % 6]; ctx.lineWidth = 1.5; ctx.stroke();
      if (!t[i]) { ctx.fillStyle = "#000"; ctx.fill(); }
    });
  }
  $("sliceText").textContent = `슬라이스 ${k + 1} / ${nz}  (${v.meta.spacing[2]} mm)`;
}
$("cv").addEventListener("mousemove", (e) => {
  const v = S.vol[S.view]; if (!v || !S.field) return;
  const [, ny, nx] = v.meta.shape, r = e.target.getBoundingClientRect();
  const i = Math.floor(((e.clientX - r.left) / r.width) * nx), j = Math.floor(((e.clientY - r.top) / r.height) * ny);
  if (i < 0 || j < 0 || i >= nx || j >= ny) return;
  const o = S.k[S.view] * nx * ny + j * nx + i, bits = v.arr.masks[o];
  const names = v.meta.structures.filter((s) => (bits >> s.bit) & 1).map((s) => s.name);
  $("readout").textContent = `${fmt(S.field[j * nx + i], 1)} ${layerSpec().unit}\n` + (v.arr.image ? `${v.meta.image.modality === "CT" ? "HU" : "신호"} ${v.arr.image[o]}\n` : "") + (names.join(", ") || "구조물 밖");
});
$("canvasBox").addEventListener("wheel", (e) => { const v = S.vol[S.view]; if (!v) return; e.preventDefault(); S.k[S.view] = Math.max(0, Math.min(v.meta.shape[0] - 1, S.k[S.view] + (e.deltaY > 0 ? 1 : -1))); $("slice").value = S.k[S.view]; draw(); }, { passive: false });
$("slice").oninput = (e) => { S.k[S.view] = +e.target.value; draw(); };
$("selLayer").onchange = (e) => { S.layer[S.view] = e.target.value; setupView(); };
$("selPlan").onchange = (e) => { S.plan = e.target.value; draw(); };
["vmin", "vmax", "opacity", "selWin", "chkWash", "chkIso", "chkDwell"].forEach((id) => $(id).addEventListener("input", draw));
document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => { S.view = t.dataset.view; setupView(); }));
window.addEventListener("resize", draw);

// ---------------------------------------------------------------- Right panel
const VERDICT = { pass: "통과", pass_with_warnings: "통과 (경고 있음)", reject: "거절" };
const vb = (g) => (g ? `<span class="badge ${g.verdict}">${VERDICT[g.verdict] || g.verdict}</span>` : `<span class="badge">–</span>`);
const mlabel = (r) => `${r.structure} ${r.metric.replace("_Gy", "").replace("D2cm3", "D2cm³")}`;
const bound = (r, v) => (v === null || v === undefined ? "–" : (r.kind === "min" ? ">" : "<") + v);

function guardTable(cols) {
  const base = cols.find((c) => c.guard)?.guard; if (!base) return "";
  const head = cols.map((c) => `<th>${c.title}</th>`).join("");
  const rows = base.rows.map((r, i) => `<tr><td>${esc(mlabel(r))}</td><td>${bound(r, r.aim)}${r.aim_upper ? `–${r.aim_upper}` : ""}</td><td>${bound(r, r.limit)}</td>` +
    cols.map((c) => { const x = c.guard?.rows[i]; return x && x.total_eqd2 != null ? `<td class="${x.status}" title="${esc(x.message || "")}">${fmt(x.total_eqd2)}</td>` : `<td class="na">–</td>`; }).join("") + "</tr>").join("");
  return `<div class="scroll"><table><tr><th>지표 (총 EQD2 Gy)</th><th>aim</th><th>limit</th>${head}</tr>${rows}</table></div>`;
}
const reasons = (g) => (g ? [...g.reasons.map((x) => `<li class="bad">${esc(x)}</li>`), ...g.warnings.map((x) => `<li class="warn">${esc(x)}</li>`)].join("") : "");

function renderDetail() {
  const d = S.detail, st = d.state, o = d.overview, P = d.plan, busy = BUSY.includes(st.stage);
  const keep = { reviewer: $("fReviewer")?.value, comment: $("fComment")?.value, reason: $("fReason")?.value, choice: document.querySelector("input[name=choice]:checked")?.value, logOpen: $("logBox")?.open, scroll: $("right").scrollTop, dw: $("dwScroll")?.scrollTop };
  let h = `<section><h3><span>${esc(o?.label || d.case)} · BT fx${d.fraction}</span><span class="badge ${busy ? "busy" : ""}">${esc(st.stage_text)}</span></h3>
    <div class="muted">${esc(st.message || "")}</div>${st.error ? `<div class="note bad">${esc(st.error)}</div>` : ""}
    <div class="row" style="margin-top:6px"><button id="bRun" ${busy || !o ? "disabled" : ""} class="primary">LLM dwell time 조정 실행</button>
    <button id="bPrep" ${busy ? "disabled" : ""}>정합부터 다시 계산</button></div></section>`;

  if (o) {
    const reg = o.registration?.qa?.structures || {};
    h += `<section><h3>치료 과정</h3><div class="kv">
      <span>EBRT</span><span>${esc(o.ebrt.prescription)}${o.ebrt.present ? "" : " (선량 격자 없음 — 처방 균일 가정)"}${o.ebrt.phases.map((p) => p.technique || p.position ? ` · ${esc(p.technique || "기법 미상")}${p.n_beams ? ` ${p.n_beams}문` : ""}, 자세 ${esc(p.position || "미상")}${/^..P$/.test(p.position) ? " (엎드림)" : ""}` : "").join("")}</span>
      <span>BT</span><span>${esc(o.course_text.split(", ").slice(1).join(", "))}</span>
      <span>이번 계획</span><span>${o.bt.isotope}, dwell ${o.bt.n_dwells}개 / 카테터 ${o.bt.channels.length}개, 처방 ${fmt(o.bt.prescription_gy)} Gy</span>
      <span>판정 기준</span><span>${esc(o.config_version)} #${esc(o.config_hash)}</span></div>
      ${o.notes.map((x) => `<div class="note">${esc(x)}</div>`).join("")}
      <details ${Object.keys(reg).length ? "" : "hidden"}><summary>정합 품질 (${esc(o.registration?.mode || "")})</summary>
      <table><tr><th>구조물</th><th>DSC 강체</th><th>DSC 변형</th><th>HD95 mm</th></tr>${Object.entries(reg).map(([n, q]) => `<tr><td>${esc(n)}${q.role === "holdout" ? " (검증용)" : ""}</td><td>${fmt(q.dsc_rigid, 2)}</td><td>${fmt(q.dsc, 2)}</td><td>${fmt(q.hd95_mm)}</td></tr>`).join("")}</table>
      <div class="muted small">${(o.registration?.summary || []).map(esc).join("<br>")}</div></details></section>`;
  }

  if (d.initial) {
    const gi = d.initial.guard, gp = P?.proposed?.guard, ge = S.editedGuard?.guard;
    h += `<section><h3>누적 EQD2 검증</h3>
      <div class="row">초기안 ${vb(gi)} ${gp ? `조정안 ${vb(gp)}` : ""} ${ge ? `편집안 ${vb(ge)}` : ""}</div>
      ${guardTable([{ title: "초기안", guard: gi }, ...(gp ? [{ title: "조정안", guard: gp }] : []), ...(ge ? [{ title: "편집안", guard: ge }] : [])])}
      ${gp ? `<ul>${reasons(gp)}</ul>` : `<ul>${reasons(gi)}</ul>`}
      <div class="muted small">예측 총량 = EBRT + 완료 BT + 이번 계획 × 남은 횟수. EBRT 기준: ${gi.basis === "prescription" ? "처방 균일 가정" : esc(gi.basis)}.</div></section>`;
  }

  if (P) {
    const msg = { proposed: ["ok", "가드를 통과한 조정안이 있습니다. 아래에서 검토 후 확정하십시오."], infeasible: ["bad", "모든 제약을 동시에 만족하는 dwell time을 찾지 못했습니다. 아래 선택지를 보고 판단하십시오."], initial_only: ["", "가드를 통과한 조정안을 만들지 못했습니다. 초기안만 있습니다."] }[P.status];
    const opts = P.feasibility?.options || [];
    h += `<section class="ai"><h3><span>LLM 조정 결과</span></h3><div class="note ${msg[0]}">${msg[1]}</div>
      <div class="kv"><span>방식 / 모델</span><span>${esc(P.arm)} / ${esc(P.model)}</span>
      <span>소요</span><span>${fmt(P.timing?.total_s)} s, LLM 호출 ${P.attempts.reduce((a, x) => a + (x.llm_calls || 0), 0)}회, 영상 ${P.timing?.n_images_sent ?? 0}장</span>
      ${P.audit && P.audit.n_numbers != null ? `<span>수치 대조</span><span>모델이 언급한 수치 ${P.audit.n_numbers}개 중 근거 없는 것 ${P.audit.n_unmatched ?? 0}개</span>` : ""}</div>
      ${P.arm !== "rule" && !P.attempts.some((x) => x.llm_calls) ? `<div class="note">첫 최적화 결과가 모든 목표를 충족해 모델을 호출하지 않았습니다. 이 조정안은 누적 EQD2 목표에 맞춘 최적화기 결과입니다.</div>` : ""}
      ${opts.length ? `<table><tr><th>선택지</th><th>판정</th><th>설명</th><th></th></tr>${opts.map((x, i) => `<tr><td>${esc(x.name)}</td><td>${VERDICT[x.guard?.verdict] || "–"}</td><td style="white-space:normal;text-align:left">${esc(x.description)}<ul>${reasons(x.guard)}</ul></td><td><button data-opt="${i}">편집안으로</button></td></tr>`).join("")}</table>` : ""}
      ${P.reasoning.length ? `<details open><summary>모델 설명 (${P.reasoning.length})</summary><ul class="reasoning">${P.reasoning.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>` : ""}
      ${P.notes.map((x) => `<div class="note">${esc(x)}</div>`).join("")}</section>`;
  }

  if (d.initial && o) {
    const t0 = d.initial.dwell_times_s, tp = P?.proposed?.dwell_times_s, ch = o.bt.channel_of, sum = (a) => a.reduce((x, y) => x + y, 0);
    h += `<section><h3>Dwell time (초)</h3>
      <div class="muted small">위치와 카테터는 원본 그대로이고 시간만 바뀝니다. 오른쪽 칸을 고쳐 편집안을 만들 수 있습니다.</div>
      <div class="scroll" id="dwScroll"><table><tr><th>#</th><th>카테터</th><th>초기안</th><th>조정안</th><th>변화</th><th>편집안</th></tr>
      ${t0.map((t, i) => { const dv = tp ? tp[i] - t : null; return `<tr><td>${i + 1}</td><td>${ch[i]}</td><td>${fmt(t)}</td><td>${tp ? fmt(tp[i]) : "–"}</td><td class="${dv > 0.05 ? "up" : dv < -0.05 ? "down" : "na"}">${dv === null ? "–" : (dv > 0 ? "+" : "") + fmt(dv)}</td><td><input type="number" min="0" step="0.1" data-i="${i}" value="${fmt(S.edited[i])}"></td></tr>`; }).join("")}
      <tr><td colspan="2">합계</td><td>${fmt(sum(t0))}</td><td>${tp ? fmt(sum(tp)) : "–"}</td><td>${tp ? fmt(sum(tp) - sum(t0)) : "–"}</td><td id="edSum">${fmt(sum(S.edited))}</td></tr></table></div>
      <div class="row" style="margin-top:6px"><button id="bFillP" ${tp ? "" : "disabled"}>조정안으로 채우기</button><button id="bFillI">초기안으로 채우기</button>
      <button id="bValidate" class="primary" ${busy ? "disabled" : ""}>편집안 검증 · 선량 갱신</button></div><div id="edMsg" class="muted small"></div>
      <details><summary>DVH 그림</summary><img class="dvh" loading="lazy" src="${fxPath("/dvh.png")}?plan=${tp ? "proposed" : "initial"}&token=${encodeURIComponent(S.token)}&v=${encodeURIComponent(P?.created || o.prepared_at)}"></details></section>`;

    const c = d.confirmation?.current;
    h += `<section class="confirm"><h3>계획 확정</h3>
      ${c ? `<div class="note ok">${esc(c.time)} · ${esc(c.reviewer)} 확정 — ${{ proposed: "LLM 조정안", edited: "편집안", initial: "초기안 유지" }[c.choice]}, 가드 ${VERDICT[c.guard_verdict]}${c.override_reason ? ` (사유: ${esc(c.override_reason)})` : ""}
        ${c.export ? `<br><a href="${fxPath("/file/" + encodeURIComponent(c.export.file))}?token=${encodeURIComponent(S.token)}" style="color:var(--accent)">${esc(c.export.file)}</a> (총 ${fmt(c.export.total_time_s)} s, 원본 ${fmt(c.export.total_time_original_s)} s)` : "<br>RTPLAN을 새로 만들지 않았습니다 (원본 유지)."}</div>` : ""}
      <div class="choices">
        <label><input type="radio" name="choice" value="proposed" ${tp ? "" : "disabled"}> LLM 조정안으로 확정</label>
        <label><input type="radio" name="choice" value="edited"> 편집안으로 확정 (위 표의 오른쪽 칸)</label>
        <label><input type="radio" name="choice" value="initial"> 초기안 유지 (조정안 기각)</label></div>
      <input type="text" id="fReviewer" placeholder="확인자 이름 (필수)" maxlength="60">
      <textarea id="fComment" rows="2" placeholder="의견 (선택)"></textarea>
      <textarea id="fReason" rows="2" placeholder="가드가 거절한 계획을 확정하는 사유" hidden></textarea>
      <div class="row" style="margin-top:6px"><button id="bConfirm" class="primary" ${busy ? "disabled" : ""}>확정</button><span id="cfMsg" class="small"></span></div>
      <div class="muted small" style="margin-top:6px">확정하면 dwell time만 바꾼 RTPLAN이 출력 폴더에 저장됩니다. ApprovalStatus는 UNAPPROVED이며, TPS 재계산과 독립 검증 뒤에만 치료에 쓸 수 있습니다.</div></section>`;
  }
  h += `<section><details id="logBox"><summary>처리 기록</summary><pre class="log">${esc((st.log || []).join("\n"))}</pre></details></section>`;
  $("detail").innerHTML = h;

  // Restore state + events
  if (keep.reviewer) $("fReviewer") && ($("fReviewer").value = keep.reviewer);
  if (keep.comment) $("fComment") && ($("fComment").value = keep.comment);
  if (keep.reason && $("fReason")) { $("fReason").value = keep.reason; $("fReason").hidden = false; }
  const want = keep.choice || (P?.proposed ? "proposed" : "edited"), rb = document.querySelector(`input[name=choice][value=${want}]`);
  if (rb && !rb.disabled) rb.checked = true;
  if (keep.logOpen) $("logBox").open = true;
  $("right").scrollTop = keep.scroll || 0; if ($("dwScroll")) $("dwScroll").scrollTop = keep.dw || 0;

  const act = (id, fn) => $(id) && ($(id).onclick = fn);
  act("bRun", async () => { await api(fxPath("/run"), { body: { arm: $("selArm").value } }).catch((e) => alert(e.message)); refreshCases(); });
  act("bPrep", async () => { if (!confirm("정합과 EQD2 계산을 처음부터 다시 합니다. 이전 조정안은 지워집니다.")) return; await api(fxPath("/prepare"), { body: { force: true } }).catch((e) => alert(e.message)); refreshCases(); });
  const fill = (arr) => { S.edited = arr.slice(); S.editedGuard = null; renderDetail(); };
  act("bFillP", () => fill(P.proposed.dwell_times_s)); act("bFillI", () => fill(d.initial.dwell_times_s));
  $("detail").querySelectorAll("td input[type=number]").forEach((inp) => (inp.oninput = () => {
    S.edited[+inp.dataset.i] = Math.max(0, parseFloat(inp.value) || 0); $("edSum").textContent = fmt(S.edited.reduce((a, b) => a + b, 0));
    $("edMsg").textContent = "편집안이 바뀌었습니다. 검증을 다시 누르십시오."; S.editedGuard = null;
  }));
  $("detail").querySelectorAll("button[data-opt]").forEach((b) => (b.onclick = () => { S.edited = P.feasibility.options[+b.dataset.opt].dwell_times.slice(); validateEdited(); }));
  act("bValidate", validateEdited); act("bConfirm", doConfirm);
}

async function validateEdited() {
  $("edMsg").textContent = "검증 중…";
  try {
    const body = { choice: "edited", dwell_times: S.edited };
    const [g, buf] = await Promise.all([api(fxPath("/validate"), { body }), api(fxPath("/dose"), { body, binary: true })]);
    S.editedGuard = g; S.dose.edited = new Uint16Array(buf); S.plan = "edited"; S.view = "bt";
    renderDetail(); setupView();
    $("edMsg").textContent = `편집안 판정: ${VERDICT[g.guard.verdict]} · 화면의 선량을 편집안으로 바꿨습니다.`;
  } catch (e) { $("edMsg").textContent = "검증 실패: " + e.message; }
}

async function doConfirm() {
  const choice = document.querySelector("input[name=choice]:checked")?.value, msg = $("cfMsg");
  if (!choice) { msg.textContent = "확정할 계획을 고르십시오."; return; }
  const reviewer = $("fReviewer").value.trim(); if (!reviewer) { msg.textContent = "확인자 이름을 입력하십시오."; $("fReviewer").focus(); return; }
  const label = { proposed: "LLM 조정안", edited: "편집안", initial: "초기안 유지" }[choice];
  if (!confirm(`${label}(으)로 확정합니다. 계속할까요?`)) return;
  msg.textContent = "확정 중…";
  try {
    const r = await api(fxPath("/confirm"), { body: { choice, reviewer, comment: $("fComment").value, override_reason: $("fReason").hidden ? "" : $("fReason").value, dwell_times: S.edited }, allow: true });
    if (r.ok) { msg.textContent = ""; $("fReason").value = ""; S.lastUpdated = ""; await loadDetail(); refreshCases(); return; }
    if (r.needs_override) { $("fReason").hidden = false; $("fReason").focus(); msg.innerHTML = `<span style="color:var(--bad)">${esc(r.error)}</span><ul>${reasons(r.guard)}</ul>`; return; }
    msg.textContent = r.error || "확정 실패";
  } catch (e) { msg.textContent = "확정 실패: " + e.message; }
}

// ---------------------------------------------------------------- Start
refreshHealth(); refreshCases(); setupView();
setInterval(refreshCases, 2500); setInterval(refreshHealth, 10000);
