import { useEffect, useState } from "react"
import { Moon, Sun } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { S, refreshCases, refreshHealth, saveSettings, select, useStore } from "@/lib/store"
import { Check, Field, NativeSelect } from "@/components/app/common"
import { DetailPanel } from "@/components/app/DetailPanel"
import { Sidebar } from "@/components/app/Sidebar"
import { ViewerPanel } from "@/components/app/ViewerPanel"
import { NavRail, PAGES, SystemPanel, type Page } from "@/components/app/SystemPanel"
import { RegistrationPanel } from "@/components/app/RegistrationPanel"

function TopBar() {
  useStore()
  const h = S.health, st = h?.settings || {}
  const [dark, setDark] = useState(() => localStorage.getItem("ebrtbt_theme") !== "light")
  useEffect(() => { document.documentElement.classList.toggle("dark", dark); localStorage.setItem("ebrtbt_theme", dark ? "dark" : "light") }, [dark])
  const ok = !!h?.llm?.ok && !S.healthError
  return <header className="panel flex flex-wrap items-center gap-x-5 gap-y-2 px-4 py-2.5">
    <span className={cn("flex items-center gap-2 rounded-full px-3 py-1.5 text-sm font-medium", ok ? "bg-emerald-500/12 text-emerald-600 dark:text-emerald-400" : "bg-red-500/12 text-red-600 dark:text-red-400")}
      title={h?.llm?.error || st.llm_base_url || ""}>
      <span className={cn("size-2 rounded-full", ok ? "bg-emerald-500" : "bg-red-500")} />
      {S.healthError ? "서버 응답 없음" : !h ? "LLM 확인 중" : ok ? "LLM 연결됨" : "LLM 연결 안 됨"}
    </span>
    <Field label="모델">
      <NativeSelect className="max-w-64" value={st.llm_model || ""} onChange={(e) => saveSettings({ llm_model: e.target.value || null })}>
        <option value="">자동 선택</option>
        {(h?.llm?.models || []).map((m: string) => <option key={m}>{m}</option>)}
      </NativeSelect>
    </Field>
    <Field label="조정 방식">
      <NativeSelect value={st.arm || "vlm"} onChange={(e) => saveSettings({ arm: e.target.value })}>
        <option value="vlm">VLM (수치 + 영상)</option><option value="text">LLM (수치만)</option><option value="rule">규칙 기반 (LLM 없음)</option>
      </NativeSelect>
    </Field>
    <Field label="정합">
      <NativeSelect value={st.registration || "rigid"} onChange={(e) => saveSettings({ registration: e.target.value })}
        title="EBRT CT와 BT CT를 맞추는 방식. 바꾼 뒤 케이스에서 '정합부터 다시 계산'을 눌러야 그 케이스에 반영됩니다.">
        <option value="rigid">강체 (rigid)</option><option value="deformable">변형 (deformable)</option>
      </NativeSelect>
    </Field>
    <span title="모델에 계획의 중요 지점(장기 고선량부를 만드는 채널), 표적-장기 맞교환, 가중치 민감도를 미리 조회해 주고, 모델이 조정안을 미리 돌려 보는 도구를 부를 수 있게 합니다. 호출당 시간이 늘어납니다. 규칙 기반에는 영향이 없습니다.">
      <Check label="계획 조회 도구" checked={!!st.plan_tools} onChange={(e) => saveSettings({ plan_tools: e.target.checked })} /></span>
    <Check label="DICOM 수신 시 자동 조정" checked={!!st.auto_plan} onChange={(e) => saveSettings({ auto_plan: e.target.checked })} />
    {h?.current && <span className="animate-pulse text-sm text-sky-500">계산 중: 계획 {h.current.fx}{h.queue ? ` (+${h.queue} 대기)` : ""}</span>}
    <Button variant="ghost" size="icon" className="ml-auto" onClick={() => setDark(!dark)} aria-label="밝은 화면 / 어두운 화면 전환">{dark ? <Sun /> : <Moon />}</Button>
  </header>
}

export default function App() {
  const [page, setPage] = useState<Page>(() => { const p = new URLSearchParams(location.search).get("page"); return PAGES.some((x) => x.key === p) ? (p as Page) : "review" })
  useEffect(() => {
    refreshHealth(); refreshCases()
    // Open directly with ?case=<case>&fx=<number> in the URL; narrow the list with ?only=<case>
    const q = new URLSearchParams(location.search), c = q.get("case"), fx = Number(q.get("fx") || 0)
    if (c && fx) select(c, fx)
    S.only = q.get("only") || ""
    const pl = q.get("plane"); if (pl === "co" || pl === "sa") S.plane = pl
    const ly = q.get("layer"); if (ly) S.layer.bt = ly
    const fu = q.get("fusion")
    if (fu === "ebrt" || fu === "blend" || fu === "checker" || fu === "color") S.fusion = fu
    const a = setInterval(refreshCases, 2500), b = setInterval(refreshHealth, 10000)
    return () => { clearInterval(a); clearInterval(b) }
  }, [])
  return <div className="app-bg flex h-dvh gap-3 overflow-hidden p-3 text-foreground">
    <NavRail page={page} onPage={setPage} />
    {page === "review" && <Sidebar />}
    <div className="flex min-w-0 flex-1 flex-col gap-3">
      <TopBar />
      {page === "reg" && <RegistrationPanel onOpen={(c, fx) => { select(c, fx); setPage("review") }} />}
      {page !== "review" && page !== "reg" && <SystemPanel page={page} onOpen={() => setPage("review")} />}
      <main hidden={page !== "review"} className={cn("min-h-0 flex-1 gap-3 max-xl:flex-col max-xl:overflow-auto", page === "review" && "flex")}>
        <div className="panel flex min-h-0 min-w-0 flex-1 flex-col"><ViewerPanel /></div>
        <aside className="w-[clamp(32rem,33vw,58rem)] shrink-0 overflow-auto max-xl:w-full max-xl:overflow-visible"><DetailPanel /></aside>
      </main>
    </div>
  </div>
}
