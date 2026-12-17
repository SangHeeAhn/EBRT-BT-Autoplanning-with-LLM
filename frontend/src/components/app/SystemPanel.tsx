/* eslint-disable @typescript-eslint/no-explicit-any */
import { useCallback, useEffect, useState, type ReactNode } from "react"
import { Activity, AlertTriangle, CheckCircle2, ChevronRight, CircleAlert, Database, FlaskConical, Info, LayoutDashboard, Layers, Play, RefreshCw, ScrollText, Server } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { S, api, select, useStore } from "@/lib/store"
import { Check, Field, NativeSelect, Pill, StagePill } from "./common"

export type Page = "review" | "reg" | "data" | "jobs" | "logs" | "models" | "system"
export const PAGES: { key: Page; label: string; icon: typeof Database }[] = [
  { key: "review", label: "계획 검토", icon: LayoutDashboard },
  { key: "reg", label: "정합 평가", icon: Layers },
  { key: "data", label: "데이터 관리", icon: Database },
  { key: "jobs", label: "계산 현황", icon: Activity },
  { key: "logs", label: "로그 분석", icon: ScrollText },
  { key: "models", label: "모델 비교", icon: FlaskConical },
  { key: "system", label: "시스템", icon: Server },
]

export function NavRail({ page, onPage }: { page: Page; onPage: (p: Page) => void }) {
  return <nav className="panel flex w-[5.25rem] shrink-0 flex-col items-center gap-1.5 py-3" aria-label="화면 선택">
    {PAGES.map(({ key, label, icon: Icon }) =>
      <button key={key} onClick={() => onPage(key)} aria-current={page === key ? "page" : undefined}
        className={cn("flex w-[4.5rem] flex-col items-center gap-1 rounded-xl px-1 py-2.5 text-[0.72rem] font-medium transition-colors",
          page === key ? "bg-primary/12 text-primary" : "text-muted-foreground hover:bg-accent hover:text-foreground")}>
        <Icon className="size-5" />{label}
      </button>)}
  </nav>
}

/** Query that is re-read periodically. If every is 0, it is read only on first load and on "Refresh". */
function useReport(path: string, every = 0) {
  const [data, setData] = useState<any>(null), [error, setError] = useState(""), [loading, setLoading] = useState(false)
  const load = useCallback(async () => {
    setLoading(true)
    try { setData(await api(path)); setError("") } catch (e: any) { setError(e.message) }
    setLoading(false)
  }, [path])
  useEffect(() => { load(); if (!every) return; const t = setInterval(load, every); return () => clearInterval(t) }, [load, every])
  return { data, error, loading, load }
}

const shown = (id: string | null) => !S.only || id === S.only

function Head({ title, desc, r, children }: { title: string; desc: string; r: { loading: boolean; load: () => void; error: string }; children?: ReactNode }) {
  return <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
    <div><h1 className="text-2xl font-semibold tracking-tight">{title}</h1><p className="mt-1 text-[0.95rem] text-muted-foreground">{desc}</p></div>
    <div className="flex items-center gap-3">{children}
      {r.error && <span className="text-sm text-red-500">{r.error}</span>}
      <Button variant="outline" onClick={r.load} disabled={r.loading}><RefreshCw className={cn(r.loading && "animate-spin")} />새로 고침</Button>
    </div>
  </div>
}

function Stat({ label, value, tone }: { label: string; value: ReactNode; tone?: "bad" | "warn" | "ok" }) {
  return <div className="panel px-5 py-4">
    <div className="text-sm text-muted-foreground">{label}</div>
    <div className={cn("mt-1 text-3xl font-semibold tracking-tight", tone === "bad" && "text-red-500", tone === "warn" && "text-amber-500", tone === "ok" && "text-emerald-500")}>{value}</div>
  </div>
}

const ISSUE = { bad: ["text-red-600 dark:text-red-400", CircleAlert], warn: ["text-amber-600 dark:text-amber-400", AlertTriangle], info: ["text-muted-foreground", Info] } as const
function Issues({ list }: { list: any[] }) {
  if (!list.length) return <span className="inline-flex items-center gap-1.5 text-sm text-emerald-600 dark:text-emerald-400"><CheckCircle2 className="size-4" />문제 없음</span>
  return <ul className="space-y-1">{list.map((i, k) => { const [c, Icon] = ISSUE[i.level as keyof typeof ISSUE] || ISSUE.info
    return <li key={k} className={cn("flex items-start gap-1.5 text-sm leading-snug", c)}><Icon className="mt-0.5 size-4 shrink-0" />{i.text}</li> })}</ul>
}
const Count = ({ n, need }: { n: number; need?: boolean }) =>
  <td className={cn("px-3 py-2.5 text-right", !n && need && "bg-red-500/12 font-semibold text-red-600 dark:text-red-400", !n && !need && "text-muted-foreground")}>{n || "–"}</td>
const Done = ({ ok, label }: { ok: boolean; label: string }) =>
  <span className={cn("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[0.8rem]", ok ? "bg-emerald-500/12 text-emerald-600 dark:text-emerald-400" : "bg-muted text-muted-foreground")}>{label}</span>
const TH = ({ children, right }: { children?: ReactNode; right?: boolean }) => <th className={cn("px-3 py-2.5 font-medium", right ? "text-right" : "text-left")}>{children}</th>

function DataRow({ name, s, need, outputs }: { name: string; s: any; need: boolean; outputs?: any }) {
  const c = s.counts
  return <tr className="border-t align-top">
    <td className="px-3 py-2.5 font-medium whitespace-nowrap">{name}</td>
    <Count n={c.CT + c.MR} need /><Count n={c.RTSTRUCT} need /><Count n={c.RTPLAN} need /><Count n={c.RTDOSE} need={need} />
    <td className="px-3 py-2.5 text-right text-muted-foreground">{s.slice_spacing_mm ?? "–"}</td>
    <td className="px-3 py-2.5 text-right text-muted-foreground">{s.n_rois || "–"}</td>
    <td className="px-3 py-2.5 text-right text-muted-foreground">{s.size_mb}</td>
    <td className="px-3 py-2.5">{outputs ? <div className="flex flex-wrap gap-1">
      <Done ok={outputs.registration} label="정합" /><Done ok={outputs.prepared} label="EQD2" /><Done ok={outputs.plan} label="조정" /><Done ok={outputs.confirmed} label="확정" />
      {outputs.export && <Done ok={outputs.export.exists} label={outputs.export.exists ? "RTPLAN 저장됨" : "RTPLAN 없음"} />}
    </div> : <span className="text-muted-foreground">–</span>}</td>
    <td className="px-3 py-2.5"><Issues list={s.issues} /></td>
  </tr>
}

export function DataPage() {
  useStore()
  const r = useReport("/api/system/data"), d = r.data
  const all = (d?.cases || []).filter((c: any) => shown(c.id)), cases = all.filter((c: any) => !c.raw), raws = all.filter((c: any) => c.raw)
  const bad = cases.reduce((a: number, c: any) => a + c.n_bad, 0), warn = cases.reduce((a: number, c: any) => a + c.n_warn, 0)
  return <div>
    <Head title="데이터 관리" desc="가져온 DICOM이 빠짐없이 저장됐는지, 처리 결과와 내보낸 계획이 남아 있는지 확인합니다." r={r} />
    {!d ? <p className="text-muted-foreground">{r.loading ? "DICOM 파일을 확인하는 중입니다. 케이스가 많으면 처음 한 번은 시간이 걸립니다." : ""}</p> : <>
      <div className="mb-4 grid grid-cols-4 gap-3 max-lg:grid-cols-2">
        <Stat label="케이스" value={cases.length} />
        <Stat label="빠진 항목" value={bad} tone={bad ? "bad" : "ok"} />
        <Stat label="확인할 항목" value={warn} tone={warn ? "warn" : undefined} />
        <Stat label="수신 대기 / 내보낸 계획" value={`${d.incoming.waiting} / ${S.only ? "–" : d.outgoing.files.length}`} />
      </div>
      {!cases.length && <p className="panel p-6 text-muted-foreground">케이스가 없습니다. 계획 검토 화면에서 DICOM을 올리십시오.</p>}
      {cases.map((c: any) => <section key={c.id} className="panel mb-3 overflow-hidden">
        <div className="flex flex-wrap items-center gap-3 px-5 py-3.5">
          <h2 className="text-lg font-semibold tracking-tight">{c.label}</h2>
          {c.n_bad ? <Pill tone="reject">빠진 항목 {c.n_bad}</Pill> : c.n_warn ? <Pill tone="pass_with_warnings">확인 {c.n_warn}</Pill> : <Pill tone="pass">완전함</Pill>}
          <span className="text-sm text-muted-foreground">BT {c.fractions.length} fx 저장됨{c.planned ? ` / 계획 ${c.planned} fx` : ""}</span>
          <div className="basis-full empty:hidden">{c.issues.length ? <Issues list={c.issues} /> : null}</div>
        </div>
        <div className="overflow-x-auto"><table className="w-full text-[0.9rem]">
          <thead className="bg-muted/60 text-muted-foreground"><tr>
            <TH>폴더</TH><TH right>영상</TH><TH right>RTSTRUCT</TH><TH right>RTPLAN</TH><TH right>RTDOSE</TH><TH right>간격 mm</TH><TH right>구조물</TH><TH right>MB</TH><TH>처리 결과</TH><TH>점검</TH>
          </tr></thead>
          <tbody>
            {c.ebrt && <DataRow name="EBRT" s={c.ebrt} need />}
            {c.fractions.map((f: any) => <DataRow key={f.fx} name={`BT 계획 ${f.fx}${f.planned ? ` (${f.planned} fx)` : ""}`} s={f} need={false} outputs={f.outputs} />)}
          </tbody>
        </table></div>
      </section>)}
      {raws.length > 0 && <section className="panel mb-3 px-5 py-4">
        <h2 className="text-lg font-semibold tracking-tight">원본 폴더 {raws.length}개</h2>
        <p className="mt-1 text-sm text-muted-foreground">케이스 형식(ebrt/, bt/fxN)이 아닌 폴더입니다. 가져오기 전의 원본 export로 보고 점검하지 않습니다.</p>
        <table className="mt-3 w-full text-[0.9rem]"><tbody>{raws.map((c: any) =>
          <tr key={c.id} className="border-t"><td className="py-2 pr-3 break-all">{c.label}</td><td className="py-2 pr-3 text-right whitespace-nowrap text-muted-foreground">{c.n_files}개</td><td className="py-2 text-right whitespace-nowrap text-muted-foreground">{c.size_mb} MB</td></tr>)}</tbody></table>
      </section>}
      {!S.only && <section className="panel px-5 py-4">
        <h2 className="text-lg font-semibold tracking-tight">내보낸 계획 (RTPLAN)</h2>
        <p className="mt-1 text-sm break-all text-muted-foreground">{d.outgoing.path}</p>
        {d.outgoing.files.length ? <table className="mt-3 w-full text-[0.9rem]"><tbody>
          {d.outgoing.files.map((f: any) => <tr key={f.name} className="border-t"><td className="py-2 pr-3 break-all">{f.name}</td><td className="py-2 pr-3 text-right whitespace-nowrap text-muted-foreground">{f.size_kb} kB</td><td className="py-2 text-right whitespace-nowrap text-muted-foreground">{f.time}</td></tr>)}
        </tbody></table> : <p className="mt-3 text-sm text-muted-foreground">아직 확정해 내보낸 계획이 없습니다.</p>}
      </section>}
    </>}
  </div>
}

const sec = (v: any) => (v === null || v === undefined ? "–" : `${Math.round(v)}초`)
export function JobsPage({ onOpen }: { onOpen: (c: string, fx: number) => void }) {
  useStore()
  const r = useReport("/api/system/jobs", 2500), d = r.data
  const rows = (d?.fractions || []).filter((x: any) => shown(x.case))
  const cur = d?.current && shown(d.current.case) ? d.current : null
  const queue = (d?.queue || []).filter((x: any) => shown(x.case))
  const KIND: Record<string, string> = { prepare: "정합·EQD2 계산", plan: "dwell time 조정" }
  return <div>
    <Head title="계산 현황" desc="지금 계산 중인 작업과 대기열, fraction별 처리 단계와 걸린 시간입니다. 2.5초마다 갱신됩니다." r={r} />
    <div className="mb-4 grid grid-cols-4 gap-3 max-lg:grid-cols-2">
      <Stat label="계산 중" value={cur ? 1 : 0} />
      <Stat label="대기" value={queue.length} />
      <Stat label="오류" value={rows.filter((x: any) => x.stage === "error").length} tone={rows.some((x: any) => x.stage === "error") ? "bad" : undefined} />
      <Stat label="확정됨" value={`${rows.filter((x: any) => x.stage === "confirmed").length} / ${rows.length}`} />
    </div>
    <section className="panel mb-3 px-5 py-4">
      <h2 className="text-lg font-semibold tracking-tight">지금 계산 중</h2>
      {cur ? <div className="mt-3 flex flex-wrap items-center gap-3">
        <span className="size-2.5 animate-pulse rounded-full bg-primary" />
        <span className="font-medium">{cur.case} 계획 {cur.fx}</span><span className="text-muted-foreground">{KIND[cur.kind] || cur.kind}</span>
        <span className="min-w-0 basis-full truncate font-mono text-sm text-muted-foreground">{rows.find((x: any) => x.case === cur.case && x.fx === cur.fx)?.last_log}</span>
      </div> : <p className="mt-2 text-muted-foreground">계산 중인 작업이 없습니다.</p>}
      {!!queue.length && <ol className="mt-3 space-y-1 border-t pt-3 text-sm">{queue.map((x: any, i: number) =>
        <li key={i} className="flex gap-3"><span className="w-6 text-muted-foreground">{i + 1}</span><span className="font-medium">{x.case} 계획 {x.fx}</span><span className="text-muted-foreground">{KIND[x.kind] || x.kind}</span></li>)}</ol>}
    </section>
    <section className="panel overflow-hidden">
      <div className="overflow-x-auto"><table className="w-full text-[0.9rem]">
        <thead className="bg-muted/60 text-muted-foreground"><tr><TH>케이스</TH><TH>단계</TH><TH>조정 결과</TH><TH right>준비</TH><TH right>조정</TH><TH right>LLM 호출</TH><TH>마지막 변경</TH><TH>상태</TH><TH /></tr></thead>
        <tbody>{rows.map((x: any) => <tr key={x.case + x.fx} className="border-t">
          <td className="px-3 py-2.5 font-medium whitespace-nowrap">{x.case} 계획 {x.fx}</td>
          <td className="px-3 py-2.5"><StagePill f={x} /></td>
          <td className="px-3 py-2.5 text-muted-foreground">{x.plan_status ? `${({ proposed: "조정안 있음", infeasible: "실현 불가", initial_only: "초기안만" } as any)[x.plan_status] || x.plan_status} (${x.arm})` : "–"}</td>
          <td className="px-3 py-2.5 text-right">{sec(x.prepare_s)}</td>
          <td className={cn("px-3 py-2.5 text-right", x.within_budget === false && "font-semibold text-amber-600 dark:text-amber-400")} title={x.within_budget === false ? "지연시간 목표를 넘겼습니다" : ""}>{sec(x.plan_s)}</td>
          <td className="px-3 py-2.5 text-right">{x.llm_calls ?? "–"}</td>
          <td className="px-3 py-2.5 whitespace-nowrap text-muted-foreground">{x.updated}</td>
          <td className={cn("max-w-[28rem] truncate px-3 py-2.5", x.error ? "text-red-600 dark:text-red-400" : "text-muted-foreground")} title={x.error || x.message}>{x.error || x.message}</td>
          <td className="px-3 py-2.5 text-right"><Button size="sm" variant="ghost" onClick={() => onOpen(x.case, x.fx)}>열기<ChevronRight /></Button></td>
        </tr>)}
          {!rows.length && <tr><td colSpan={9} className="px-3 py-6 text-center text-muted-foreground">처리한 fraction이 없습니다.</td></tr>}
        </tbody>
      </table></div>
    </section>
  </div>
}

export function LogsPage() {
  useStore()
  const r = useReport("/api/system/logs"), d = r.data
  const src = (d?.sources || []).filter((x: any) => (x.kind === "file" ? !S.only : shown(x.case)))
  const [pick, setPick] = useState(""), [only, setOnly] = useState<"all" | "errors" | "warnings">("all")
  const cur = src.find((x: any) => x.name === pick) || src[0]
  const nErr = src.reduce((a: number, x: any) => a + x.n_errors, 0), nWarn = src.reduce((a: number, x: any) => a + x.n_warnings, 0)
  const lines: string[] = !cur ? [] : only === "errors" ? cur.errors : only === "warnings" ? cur.warnings : cur.tail
  const isErr = (s: string) => /Traceback|Error\b|Exception|오류|실패/i.test(s), isWarn = (s: string) => /경고|warn|초과|넘겨|다릅니다|미달/i.test(s)
  return <div className="flex h-full min-h-0 flex-col">
    <Head title="로그 분석" desc="fraction별 처리 기록과 일괄 실행 로그에서 오류와 경고를 골라 보여 줍니다." r={r} />
    <div className="mb-4 grid grid-cols-3 gap-3">
      <Stat label="로그" value={src.length} /><Stat label="오류 줄" value={nErr} tone={nErr ? "bad" : "ok"} /><Stat label="경고 줄" value={nWarn} tone={nWarn ? "warn" : undefined} />
    </div>
    <div className="flex min-h-0 flex-1 gap-3 max-lg:flex-col">
      <div className="panel w-[clamp(16rem,22vw,26rem)] shrink-0 overflow-auto p-2 max-lg:max-h-56 max-lg:w-full">
        {src.map((x: any) => <button key={x.name} onClick={() => setPick(x.name)}
          className={cn("flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left text-[0.9rem] transition-colors", cur?.name === x.name ? "bg-primary/10 ring-1 ring-primary/50" : "hover:bg-accent")}>
          <span className="min-w-0"><span className="block truncate font-medium">{x.name}</span><span className="block text-[0.8rem] text-muted-foreground">{x.n_lines}줄 · {x.updated}</span></span>
          <span className="flex shrink-0 gap-1">{!!x.n_errors && <Pill tone="reject">{x.n_errors}</Pill>}{!!x.n_warnings && <Pill tone="pass_with_warnings">{x.n_warnings}</Pill>}</span>
        </button>)}
        {!src.length && <p className="p-3 text-sm text-muted-foreground">{r.loading ? "읽는 중" : "로그가 없습니다."}</p>}
      </div>
      <div className="panel flex min-h-0 min-w-0 flex-1 flex-col p-4">
        <div className="mb-3 flex flex-wrap items-center gap-3">
          <h2 className="mr-auto truncate text-lg font-semibold tracking-tight">{cur?.name || "–"}</h2>
          <div className="inline-flex rounded-lg bg-muted p-1">{([["all", "전체"], ["errors", "오류만"], ["warnings", "경고만"]] as const).map(([k, t]) =>
            <button key={k} onClick={() => setOnly(k)} className={cn("rounded-md px-3 py-1 text-sm font-medium transition-colors", only === k ? "bg-background text-foreground shadow-sm dark:bg-white/12" : "text-muted-foreground hover:text-foreground")}>{t}</button>)}</div>
        </div>
        <pre className="min-h-0 flex-1 overflow-auto rounded-lg bg-muted/60 p-3 font-mono text-[0.8rem] leading-relaxed whitespace-pre-wrap">
          {lines.length ? lines.map((ln, i) => <div key={i} className={cn(isErr(ln) ? "text-red-600 dark:text-red-400" : isWarn(ln) ? "text-amber-600 dark:text-amber-400" : "")}>{ln || " "}</div>) : <span className="text-muted-foreground">해당하는 줄이 없습니다.</span>}
        </pre>
        {only === "all" && cur && cur.n_lines > cur.tail.length && <p className="mt-2 text-sm text-muted-foreground">마지막 {cur.tail.length}줄만 보여 줍니다 (전체 {cur.n_lines}줄).</p>}
      </div>
    </div>
  </div>
}

function KV({ rows }: { rows: [string, ReactNode][] }) {
  return <dl className="grid grid-cols-[9rem_1fr] gap-x-3 gap-y-1.5 text-[0.95rem]">{rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-muted-foreground">{k}</dt><dd className="min-w-0 break-all">{v}</dd></div>)}</dl>
}
export function SystemPage() {
  const r = useReport("/api/system/info", 10000), d = r.data
  if (!d) return <Head title="시스템" desc="서버, LLM, 저장 공간 상태입니다." r={r} />
  const llm = d.health?.llm || {}, st = d.health?.settings || {}, up = d.uptime_s
  const used = 100 * (1 - d.disk.free_gb / Math.max(d.disk.total_gb, 1))
  const NAME: Record<string, string> = { data: "케이스 데이터", output: "처리 결과", incoming: "수신 폴더", outgoing: "내보내기 폴더" }
  return <div>
    <Head title="시스템" desc="서버, LLM, 저장 공간 상태입니다. 10초마다 갱신됩니다." r={r} />
    <div className="mb-4 grid grid-cols-4 gap-3 max-lg:grid-cols-2">
      <Stat label="LLM" value={llm.ok ? "연결됨" : "연결 안 됨"} tone={llm.ok ? "ok" : "bad"} />
      <Stat label="남은 저장 공간" value={`${d.disk.free_gb} GB`} tone={used > 90 ? "bad" : used > 80 ? "warn" : undefined} />
      <Stat label="대기 작업" value={d.health?.queue ?? 0} />
      <Stat label="서버 가동" value={up >= 3600 ? `${Math.floor(up / 3600)}시간 ${Math.floor((up % 3600) / 60)}분` : `${Math.floor(up / 60)}분`} />
    </div>
    <div className="grid grid-cols-2 gap-3 max-lg:grid-cols-1">
      <section className="panel px-5 py-4"><h2 className="mb-3 text-lg font-semibold tracking-tight">LLM</h2>
        <KV rows={[["주소", st.llm_base_url || "–"], ["선택한 모델", st.llm_model || "자동 선택"], ["조정 방식", st.arm || "–"], ["자동 조정", st.auto_plan ? "켜짐" : "꺼짐"],
          ["올라온 모델", llm.models?.length ? llm.models.join(", ") : "없음"], ...(llm.error ? [["오류", <span className="text-red-500">{llm.error}</span>] as [string, ReactNode]] : [])]} /></section>
      <section className="panel px-5 py-4"><h2 className="mb-3 text-lg font-semibold tracking-tight">저장 공간</h2>
        <div className="mb-3 h-2 overflow-hidden rounded-full bg-muted"><div className={cn("h-full", used > 90 ? "bg-red-500" : "bg-primary")} style={{ width: `${used}%` }} /></div>
        <table className="w-full text-[0.9rem]"><tbody>{Object.entries(d.folders).map(([k, f]: [string, any]) =>
          <tr key={k} className="border-t first:border-t-0"><td className="py-2 pr-3 font-medium whitespace-nowrap">{NAME[k] || k}</td><td className="py-2 pr-3 break-all text-muted-foreground">{f.path}</td><td className="py-2 pr-3 text-right whitespace-nowrap">{f.files}개</td><td className="py-2 text-right whitespace-nowrap">{f.size_mb} MB</td></tr>)}</tbody></table></section>
      <section className="panel px-5 py-4"><h2 className="mb-3 text-lg font-semibold tracking-tight">판정 기준</h2>
        <KV rows={[["설정 버전", d.config.version], ["기준 해시", d.config.hash], ["필수 구조물", d.config.required_structures.join(", ") || "–"]]} /></section>
      <section className="panel px-5 py-4"><h2 className="mb-3 text-lg font-semibold tracking-tight">서버</h2>
        <KV rows={[["Python", d.python], ["운영체제", d.platform], ["화면", d.web], ["열린 세션", d.sessions_cached],
          ["라이브러리", Object.entries(d.packages).map(([k, v]) => `${k} ${v}`).join(", ")]]} /></section>
    </div>
  </div>
}

// ---------------------------------------------------------------- LLM model comparison
/** Guard pass count as a bar: blue = passes that reflect the model's proposal, gray = passes without the model */
function PassBar({ x }: { x: any }) {
  const runs = x.runs || 1, driven = Math.min(x.model_driven ?? 0, x.passed), rest = x.passed - driven
  return <span className="inline-flex items-center justify-end gap-2" title={`통과 ${x.passed} / ${x.runs} (모델 제안 반영 ${driven}, 모델 없이 ${rest})`}>
    <span className="flex h-2 w-24 gap-[2px] overflow-hidden rounded-full bg-muted">
      {driven > 0 && <span className="h-full bg-primary" style={{ width: `${100 * driven / runs}%` }} />}
      {rest > 0 && <span className="h-full bg-zinc-400 dark:bg-zinc-500" style={{ width: `${100 * rest / runs}%` }} />}
    </span>{x.passed} / {x.runs}</span>
}
const STATUS_TEXT: Record<string, string> = { proposed: "조정안", initial_only: "통과안 없음", infeasible: "실현 불가", error: "오류" }
export function ModelsPage() {
  const [fast, setFast] = useState(false)
  const r = useReport("/api/system/models", fast ? 3000 : 15000), d = r.data
  const [picked, setPicked] = useState<string[]>([]), [arm, setArm] = useState("vlm"), [repeat, setRepeat] = useState(1), [msg, setMsg] = useState("")
  const run = d?.running, active = !!run?.active
  useEffect(() => { setFast(active) }, [active])
  if (!d) return <Head title="모델 비교" desc="같은 케이스를 모델만 바꿔 조정해 결과를 견줍니다." r={r} />
  const cases: any[] = d.cases.filter((c: any) => shown(c.id)), L = d.latest
  const rows: any[] = (L?.rows || []).filter((x: any) => shown(x.case)), caseNo = (id: string) => (L?.cases || []).findIndex((c: any) => c.case === id) + 1
  const start = async () => {
    setMsg("")
    try { await api("/api/system/model-compare", { body: { models: picked, arm, repeat, cases: cases.map((c) => c.id) } }); r.load() } catch (e: any) { setMsg(e.message) }
  }
  return <div>
    <Head title="모델 비교" desc="같은 케이스·같은 목표·같은 가드에서 모델만 바꿔 dwell time을 조정하고, 어느 모델이 더 좋은 계획을 내는지 견줍니다." r={r} />
    <section className="panel mb-3 px-5 py-4">
      <h2 className="mb-1 text-lg font-semibold tracking-tight">비교 실행</h2>
      <p className="mb-3 text-[0.9rem] text-muted-foreground">모델을 2개 이상 고르십시오. 규칙 기반(LLM 없음)이 기준선으로 함께 돌아갑니다. 케이스 {cases.length}개의 마지막 fraction을 씁니다. 화면의 조정안은 바뀌지 않습니다.</p>
      <div className="mb-3 grid grid-cols-2 gap-x-6 gap-y-1 max-lg:grid-cols-1">
        {d.available.length ? d.available.map((m: string) => <Check key={m} label={m} checked={picked.includes(m)} disabled={active}
          onChange={(e) => setPicked(e.target.checked ? [...picked, m] : picked.filter((x) => x !== m))} />) : <span className="text-muted-foreground">LM Studio에 올라온 모델이 없습니다.</span>}
      </div>
      <div className="flex flex-wrap items-center gap-4">
        <Field label="조정 방식"><NativeSelect value={arm} disabled={active} onChange={(e) => setArm(e.target.value)}><option value="vlm">VLM (수치 + 영상)</option><option value="text">LLM (수치만)</option></NativeSelect></Field>
        <Field label="반복"><NativeSelect value={repeat} disabled={active} onChange={(e) => setRepeat(+e.target.value)}>{[1, 2, 3, 5].map((n) => <option key={n} value={n}>{n}회</option>)}</NativeSelect></Field>
        <Button disabled={active || picked.length < 2 || !cases.length} onClick={start}><Play />비교 시작</Button>
        {active && <span className="animate-pulse text-sm text-primary">진행 중 {run.done}/{run.total || "?"}: {run.text}</span>}
        {!active && run?.error && <span className="text-sm text-red-500">{run.error}</span>}
        {msg && <span className="text-sm text-red-500">{msg}</span>}
      </div>
    </section>
    {!L ? <section className="panel px-5 py-8 text-center text-muted-foreground">아직 비교 결과가 없습니다. 위에서 모델을 골라 시작하십시오.</section> : <>
      <section className="panel mb-3 px-5 py-4">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2"><h2 className="text-lg font-semibold tracking-tight">순위</h2>
          <span className="text-sm text-muted-foreground">{L.created.replace("T", " ")} / {L.arm === "vlm" ? "VLM" : "LLM"} / 반복 {L.repeat}회 / {Math.round(L.elapsed_s / 60)}분</span></div>
        <table className="w-full text-[0.95rem] tabular-nums"><thead><tr className="text-left text-sm text-muted-foreground">
          <th className="py-2 pr-3 font-medium">순위</th><th className="py-2 pr-3 font-medium">모델</th><th className="py-2 pr-3 text-right font-medium">가드 통과</th><th className="py-2 pr-3 text-right font-medium">aim 충족</th><th className="py-2 pr-3 text-right font-medium">limit 위반</th><th className="py-2 pr-3 text-right font-medium">HR-CTV D90</th><th className="py-2 pr-3 text-right font-medium" title="모델이 낸 제안 수 / 모델이 실패해 규칙이 대신 낸 제안 수">모델 제안 / 대신</th><th className="py-2 pr-3 text-right font-medium" title="실패한 호출 수 / 토큰 한도에서 끊긴 응답 수">실패 / 잘림</th><th className="py-2 pr-3 text-right font-medium" title="출력 토큰 중 사고(reasoning)에 쓴 비율">사고</th><th className="py-2 pr-3 text-right font-medium" title="모델이 직접 부른 계획 조회 도구 수">도구</th><th className="py-2 pr-3 text-right font-medium">평균 시간</th><th className="py-2 text-right font-medium">한글 설명</th></tr></thead>
          <tbody>{L.ranking.map((x: any) => <tr key={x.model} className="border-t">
            <td className="py-2 pr-3">{x.rank}</td>
            <td className="py-2 pr-3 font-medium">{x.model}{x.model === L.best && <Pill tone="pass" className="ml-2">가장 좋음</Pill>}</td>
            <td className="py-2 pr-3 text-right"><PassBar x={x} />{x.errors ? <span className="text-red-500"> (오류 {x.errors})</span> : ""}</td>
            <td className="py-2 pr-3 text-right">{x.aims_met}</td><td className={cn("py-2 pr-3 text-right", x.limits_violated > 0 && "text-red-500")}>{x.limits_violated}</td>
            <td className="py-2 pr-3 text-right">{x.mean_hr_ctv_d90 ?? "–"}</td>
            <td className="py-2 pr-3 text-right">{x.llm_proposals != null ? `${x.llm_proposals} / ${x.fallback_proposals ?? 0}` : x.llm_calls}</td>
            <td className={cn("py-2 pr-3 text-right", (x.failed_calls || 0) + (x.truncated_calls || 0) > 0 && "text-amber-600 dark:text-amber-400")}>{x.failed_calls ?? 0} / {x.truncated_calls ?? 0}</td>
            <td className="py-2 pr-3 text-right">{x.completion_tokens ? `${Math.round(100 * (x.reasoning_tokens || 0) / x.completion_tokens)} %` : "–"}</td>
            <td className="py-2 pr-3 text-right">{x.tool_calls ?? "–"}</td>
            <td className="py-2 pr-3 text-right">{x.mean_time_s ?? "–"} s</td><td className="py-2 text-right">{x.korean_runs} / {x.runs}</td></tr>)}</tbody></table>
        <p className="mt-3 text-[0.85rem] leading-relaxed text-muted-foreground">가드 통과의 막대: 파랑은 모델 제안이 반영된 통과, 회색은 모델 없이 통과한 것(첫 최적화가 이미 충족했거나 규칙이 푼 것)입니다.{L.agent_settings ? ` 이 비교의 조건: 계획 조회 도구 ${L.agent_settings.tools ? "켬" : "끔"}${(L.agent_settings.point_objectives || []).length ? `, 기준점 목표 ${L.agent_settings.point_objectives.join(", ")}` : ""}.` : ""}</p>
        <p className="mt-1 text-[0.85rem] leading-relaxed text-muted-foreground">순위 기준: 가드 통과 비율 → 통과한 계획의 aim 충족 → limit 초과량이 적은 순 → limit 위반이 적은 순 → 시간이 짧은 순. 케이스가 적으면 차이가 우연일 수 있으니 반복 횟수를 늘려 확인하십시오.</p>
      </section>
      <section className="panel px-5 py-4"><h2 className="mb-3 text-lg font-semibold tracking-tight">케이스별 결과</h2>
        <table className="w-full text-[0.9rem] tabular-nums"><thead><tr className="text-left text-sm text-muted-foreground">
          <th className="py-2 pr-3 font-medium">케이스</th><th className="py-2 pr-3 font-medium">모델</th><th className="py-2 pr-3 font-medium">결과</th><th className="py-2 pr-3 text-right font-medium">aim</th><th className="py-2 pr-3 text-right font-medium">D90 EQD2</th><th className="py-2 pr-3 text-right font-medium">OAR 여유</th><th className="py-2 pr-3 text-right font-medium">호출</th><th className="py-2 pr-3 text-right font-medium">시간</th><th className="py-2 font-medium">모델 설명</th></tr></thead>
          <tbody>{rows.map((x: any, i: number) => <tr key={i} className="border-t align-top">
            <td className="py-2 pr-3 whitespace-nowrap">{caseNo(x.case)}번 계획 {x.fraction}{L.repeat > 1 && x.arm !== "rule" ? ` (${x.repeat})` : ""}</td>
            <td className="py-2 pr-3">{x.model}</td>
            <td className="py-2 pr-3 whitespace-nowrap"><Pill tone={x.error ? "reject" : x.passed ? (x.verdict || "pass") : x.status === "proposed" ? "none" : "reject"}>{STATUS_TEXT[x.status] || x.status}{x.status === "proposed" && !x.by_model ? " (탐색)" : ""}</Pill></td>
            <td className="py-2 pr-3 text-right">{x.error ? "–" : `${x.aims_met}/${x.n_constraints}`}</td>
            <td className="py-2 pr-3 text-right">{x.hr_ctv_d90 != null ? x.hr_ctv_d90.toFixed(1) : "–"}</td>
            <td className={cn("py-2 pr-3 text-right", x.min_oar_margin_gy < 0 && "text-red-500")}>{x.min_oar_margin_gy != null ? `${x.min_oar_margin_gy.toFixed(1)} Gy` : "–"}</td>
            <td className="py-2 pr-3 text-right">{x.llm_calls}</td><td className="py-2 pr-3 text-right whitespace-nowrap">{x.time_s ?? "–"} s</td>
            <td className="py-2 text-[0.85rem] leading-relaxed text-muted-foreground">{x.error || x.reasoning?.[0] || (x.arm === "rule" ? "규칙으로 가중치를 조정" : "–")}</td></tr>)}</tbody></table>
        <p className="mt-3 text-[0.85rem] text-muted-foreground">"조정안 (탐색)"은 모델이 통과안을 만들지 못해 실현 가능성 탐색이 대신 찾은 계획입니다. 모델의 성과로 세지 않습니다. OAR 여유 = D2cm³가 limit까지 남긴 최솟값.</p>
      </section></>}
  </div>
}

export function SystemPanel({ page, onOpen }: { page: Page; onOpen: (c: string, fx: number) => void }) {
  return <div className="min-h-0 flex-1 overflow-auto pr-1">
    {page === "data" && <DataPage />}
    {page === "jobs" && <JobsPage onOpen={(c, fx) => { select(c, fx); onOpen(c, fx) }} />}
    {page === "logs" && <LogsPage />}
    {page === "models" && <ModelsPage />}
    {page === "system" && <SystemPage />}
  </div>
}
