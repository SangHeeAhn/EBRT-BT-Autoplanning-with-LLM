// Safety check card for dwell time changes, and the table for manual entry and cross-checking
/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState } from "react"
import { Download, Printer, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const LEVEL: Record<string, [string, string]> = {
  ok: ["이상 없음", "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"],
  caution: ["주의", "bg-amber-500/15 text-amber-700 dark:text-amber-400"],
  block: ["기준 초과", "bg-red-500/15 text-red-600 dark:text-red-400"],
}
const DOT: Record<string, string> = { ok: "bg-emerald-500", caution: "bg-amber-500", block: "bg-red-500" }
const r1 = (v: number) => Math.round(v * 10) / 10
const f1 = (v: number) => r1(v).toFixed(1)

export function LevelPill({ level }: { level: string }) {
  const [text, cls] = LEVEL[level] || LEVEL.ok
  return <span className={cn("rounded-full px-2.5 py-0.5 text-[0.8rem] font-medium", cls)}>{text}</span>
}

/** Checklist for time changes. Separately from the dose verdict (EMBRACE), it checks that the times have not changed excessively. */
export function SafetyList({ safety }: { safety: any }) {
  if (!safety?.items) return null
  return <ul className="space-y-1.5 text-[0.9rem]">{safety.items.map((it: any) =>
    <li key={it.check} className="flex items-start gap-2.5">
      <span className={cn("mt-[0.45rem] size-2 shrink-0 rounded-full", DOT[it.level])} />
      <span className={cn(it.level === "block" && "font-medium text-red-600 dark:text-red-400", it.level === "caution" && "text-amber-700 dark:text-amber-400")}>
        {it.text}{it.positions?.length > 0 && <span className="text-muted-foreground"> 위치 #{it.positions.slice(0, 12).join(", ")}{it.positions.length > 12 ? " …" : ""}</span>}</span>
    </li>)}</ul>
}

export type SheetData = {
  title: string; caseId: string; fx: number; label: string
  positions: any[]; t0: number[]; t1: number[]; readback?: number[] | null
  sk: number; flagged: Set<number>; meta?: string[]
}

function rowsOf(s: SheetData) {
  return s.t0.map((a, i) => { const b = r1(s.t1[i]), p = s.positions[i] || {}
    return { i, ch: p.channel ?? "?", k: p.index ?? i + 1, pos: p.position_mm, a, b, d: b - a, pct: a > 0 ? (100 * (b - a)) / a : null, rb: s.readback ? s.readback[i] : null } })
}

function csv(s: SheetData) {
  const head = ["no", "catheter", "position_in_catheter", "position_mm", "initial_s", "final_s", "change_s", "change_pct", ...(s.readback ? ["file_readback_s"] : [])]
  const lines = rowsOf(s).map((r) => [r.i + 1, r.ch, r.k, r.pos ?? "", f1(r.a), f1(r.b), f1(r.d), r.pct == null ? "" : r.pct.toFixed(0), ...(s.readback ? [f1(r.rb!)] : [])].join(","))
  const blob = new Blob(["﻿" + [head.join(","), ...lines].join("\r\n")], { type: "text/csv" })
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `${s.caseId}_fx${s.fx}_dwell_times.csv`; a.click(); URL.revokeObjectURL(a.href)
}

/** New window for printing. Made easy to read in black and white, independent of the screen styles. */
function print(s: SheetData) {
  const rows = rowsOf(s), chs = [...new Set(rows.map((r) => r.ch))]
  const esc = (x: any) => String(x).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]!))
  const body = chs.map((c) => { const rs = rows.filter((r) => r.ch === c), sa = rs.reduce((x, r) => x + r.a, 0), sb = rs.reduce((x, r) => x + r.b, 0)
    return `<h2>카테터 ${esc(c)} <small>dwell ${rs.length}개, 합계 ${f1(sa)} → ${f1(sb)} s</small></h2><table><thead><tr><th>순서</th><th>위치 mm</th><th>초기 s</th><th>최종 s</th><th>변화 s</th><th>변화 %</th>${s.readback ? "<th>파일 값 s</th>" : ""}<th>TPS 확인</th></tr></thead><tbody>`
      + rs.map((r) => `<tr class="${Math.abs(r.d) >= 0.05 ? "chg" : ""}"><td>${r.k}</td><td>${r.pos ?? ""}</td><td>${f1(r.a)}</td><td class="fin">${f1(r.b)}</td><td class="d">${Math.abs(r.d) < 0.05 ? "" : "수정 " + (r.d > 0 ? "+" : "−") + f1(Math.abs(r.d))}</td><td>${r.pct == null || Math.abs(r.d) < 0.05 ? "" : (r.pct > 0 ? "+" : "−") + Math.abs(r.pct).toFixed(0)}</td>${s.readback ? `<td>${f1(r.rb!)}</td>` : ""}<td class="box">☐</td></tr>`).join("")
      + `<tr class="sum"><td colspan="2">합계</td><td>${f1(sa)}</td><td class="fin">${f1(sb)}</td><td>${(sb >= sa ? "+" : "−") + f1(Math.abs(sb - sa))}</td><td></td>${s.readback ? "<td></td>" : ""}<td class="box">☐</td></tr></tbody></table>` }).join("")
  const ta = s.t0.reduce((x, y) => x + y, 0), tb = rows.reduce((x, r) => x + r.b, 0)
  const html = `<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>${esc(s.title)}</title><style>
    body{font-family:"Malgun Gothic",sans-serif;margin:18mm 14mm;color:#000}h1{font-size:16pt;margin:0 0 4pt}h2{font-size:12pt;margin:14pt 0 4pt}small{font-weight:normal;color:#444}
    p{margin:2pt 0;font-size:10pt}table{border-collapse:collapse;width:100%;font-size:11pt;font-variant-numeric:tabular-nums}
    th,td{border:1px solid #888;padding:3pt 6pt;text-align:right}th{background:#eee}td.fin{font-weight:bold;font-size:12.5pt}tr.chg td{background:#fdecec}tr.chg td.fin,tr.chg td.d{color:#c00000}tr.chg td:first-child{color:#c00000;font-weight:bold}tr.sum td{font-weight:bold;border-top:2px solid #000}
    td.box{text-align:center;width:14mm}.warn{border:1.5px solid #000;padding:5pt 8pt;margin:8pt 0;font-size:10pt}</style></head><body>
    <h1>${esc(s.title)}</h1><p>${esc(s.caseId)} / BT 계획 ${s.fx} / ${esc(s.label)} / 인쇄 ${new Date().toLocaleString("ko-KR")}</p>
    <p>dwell ${rows.length}개, 총 시간 ${f1(ta)} → <b>${f1(tb)} s</b> (${(100 * (tb - ta) / (ta || 1)).toFixed(1)} %), TRAK ${(s.sk * tb / 3600 * 1e-4).toFixed(3)} cGy·m²</p>
    ${(s.meta || []).map((m) => `<p>${esc(m)}</p>`).join("")}
    <div class="warn">연구용, 미승인 계획입니다. TPS에 입력하거나 불러온 뒤 카테터별 합계와 위치별 시간을 이 표와 하나씩 대조하고, TPS에서 선량을 다시 계산해 확인하십시오. 시간은 계획 당시의 선원 세기 기준입니다.</div>
    ${body}<p style="margin-top:14pt">대조한 사람: ______________ &nbsp; 날짜: ______________ &nbsp; 확인한 사람: ______________</p></body></html>`
  const w = window.open("", "_blank"); if (!w) { alert("팝업이 차단되었습니다. 이 주소의 팝업을 허용하십시오."); return }
  w.document.write(html); w.document.close(); w.focus(); setTimeout(() => w.print(), 300)
}

/** Table for manual entry and cross-checking. Split by catheter, with the final times shown large. */
export function ManualSheet({ data, onClose }: { data: SheetData; onClose: () => void }) {
  const [onlyChanged, setOnly] = useState(false)
  const rows = rowsOf(data), chs = [...new Set(rows.map((r) => r.ch))]
  const ta = data.t0.reduce((x, y) => x + y, 0), tb = rows.reduce((x, r) => x + r.b, 0), nChanged = rows.filter((r) => Math.abs(r.d) >= 0.05).length
  const th = "bg-muted px-3 py-2 text-right text-[0.85rem] font-medium text-muted-foreground"
  const td = "px-3 py-1.5 text-right tabular-nums"
  return <div className="fixed inset-0 z-50 flex items-start justify-center overflow-auto bg-black/55 p-6" onClick={onClose}>
    <div className="panel w-full max-w-5xl bg-background p-6" onClick={(e) => e.stopPropagation()}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="text-xl font-semibold tracking-tight">{data.title}</h2>
          <p className="mt-1 text-muted-foreground">{data.caseId} / BT 계획 {data.fx} / {data.label}</p></div>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="outline" onClick={() => print(data)}><Printer />인쇄</Button>
          <Button size="sm" variant="outline" onClick={() => csv(data)}><Download />CSV</Button>
          <Button size="sm" variant="ghost" onClick={onClose} aria-label="닫기"><X /></Button></div>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
        {[["총 시간", `${f1(ta)} → ${f1(tb)} s`], ["변화", `${tb >= ta ? "+" : "−"}${Math.abs((100 * (tb - ta)) / (ta || 1)).toFixed(1)} %`], ["바뀐 위치", `${nChanged} / ${rows.length}개`], ["TRAK", `${((data.sk * tb) / 3600 * 1e-4).toFixed(3)} cGy·m²`]].map(([k, v]) =>
          <div key={k} className="rounded-xl border border-primary/30 bg-primary/[0.07] px-4 py-3"><div className="text-[0.8rem] text-muted-foreground">{k}</div><div className="text-lg font-semibold tabular-nums">{v}</div></div>)}
      </div>
      {data.meta?.map((m) => <p key={m} className="mt-2 text-[0.9rem] text-muted-foreground">{m}</p>)}
      <label className="mt-4 flex w-fit cursor-pointer items-center gap-2 text-[0.95rem]"><input type="checkbox" className="accent-primary" checked={onlyChanged} onChange={(e) => setOnly(e.target.checked)} />바뀐 위치만 보기</label>
      <div className="mt-3 grid gap-5 lg:grid-cols-2">{chs.map((c) => { const all = rows.filter((r) => r.ch === c), rs = onlyChanged ? all.filter((r) => Math.abs(r.d) >= 0.05) : all
        const sa = all.reduce((x, r) => x + r.a, 0), sb = all.reduce((x, r) => x + r.b, 0)
        return <div key={c} className="overflow-hidden rounded-xl border">
          <div className="flex items-baseline justify-between bg-muted/60 px-3 py-2"><span className="font-semibold">카테터 {c}</span><span className="text-[0.9rem] text-muted-foreground tabular-nums">수정 <b className={all.some((r) => Math.abs(r.d) >= 0.05) ? "text-red-600 dark:text-red-400" : "text-foreground"}>{all.filter((r) => Math.abs(r.d) >= 0.05).length} / {all.length}</b>, 합계 {f1(sa)} → <b className={Math.abs(sb - sa) >= 0.05 ? "text-red-600 dark:text-red-400" : "text-foreground"}>{f1(sb)} s</b></span></div>
          <table className="w-full border-collapse"><thead><tr><th className={cn(th, "text-left")}>순서</th><th className={th}>위치 mm</th><th className={th}>초기 s</th><th className={th}>최종 s</th><th className={th}>변화</th>{data.readback && <th className={th}>파일 값</th>}</tr></thead>
            <tbody>{rs.map((r) => { const chg = Math.abs(r.d) >= 0.05, mismatch = r.rb != null && Math.abs(r.rb - r.b) > 0.005
              return <tr key={r.i} className={cn("border-t", data.flagged.has(r.i + 1) && "bg-amber-500/10")}>
                <td className={cn(td, "text-left", chg ? "font-semibold text-red-600 dark:text-red-400" : "text-muted-foreground")}>{r.k} <span className="text-[0.75rem]">(#{r.i + 1})</span></td><td className={cn(td, "text-muted-foreground")}>{r.pos ?? "–"}</td>
                <td className={cn(td, "text-muted-foreground")}>{f1(r.a)}</td>
                <td className={cn(td, "text-[1.15rem] font-semibold", chg && "bg-red-500/10 text-red-600 dark:text-red-400")}>{f1(r.b)}</td>
                <td className={cn(td, "text-[0.9rem]", !chg ? "text-muted-foreground" : "font-medium text-red-600 dark:text-red-400")}>{!chg ? "–" : <><span className="mr-1.5 rounded bg-red-500/15 px-1.5 py-0.5 text-[0.72rem] font-semibold">수정</span>{r.d > 0 ? "+" : "−"}{f1(Math.abs(r.d))}{r.pct != null && <span className="ml-1 text-[0.8rem]">({r.pct > 0 ? "+" : "−"}{Math.abs(r.pct).toFixed(0)} %)</span>}</>}</td>
                {data.readback && <td className={cn(td, mismatch ? "bg-red-500/15 font-semibold text-red-600" : "text-emerald-600 dark:text-emerald-400")}>{f1(r.rb!)}</td>}</tr> })}
              {!rs.length && <tr className="border-t"><td className="px-3 py-2 text-muted-foreground" colSpan={6}>바뀐 위치가 없습니다.</td></tr>}</tbody></table></div> })}</div>
      <p className="mt-4 text-[0.85rem] leading-relaxed text-muted-foreground">카테터의 모든 위치를 보여 주며, 초기안에서 시간이 바뀌어 수정이 필요한 위치는 붉은색과 "수정" 표시로 구분합니다. 최종 시간은 저장할 때와 같이 0.1 s 단위로 반올림한 값입니다. 노란 줄은 안전 점검에서 표시된 위치입니다. TPS에 입력하거나 불러온 뒤 카테터별 합계부터 맞춰 보고, 위치별 시간을 하나씩 대조하십시오. 시간은 계획 당시의 선원 세기 기준이므로 치료일의 보정은 TPS와 조사기에서 합니다.</p>
    </div>
  </div>
}
