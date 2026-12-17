/* eslint-disable @typescript-eslint/no-explicit-any */
import { useRef, useState } from "react"
import { FileUp, FolderUp } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { fmt, planLabel, select, upload, useStore } from "@/lib/store"
import { StagePill } from "./common"

async function entryFiles(entry: any): Promise<File[]> {
  if (entry.isFile) return [await new Promise<File>((ok, no) => entry.file(ok, no))]
  const rd = entry.createReader(); let out: File[] = []
  for (;;) { const batch: any[] = await new Promise((ok, no) => rd.readEntries(ok, no)); if (!batch.length) break; for (const e of batch) out = out.concat(await entryFiles(e)) }
  return out
}

function Brand() {
  return <div className="flex items-center gap-2.5 px-1">
    {/* outer ring = EBRT dose, pear shape = BT isodose, vertical line and two dots = tandem and ovoids */}
    <svg viewBox="0 0 32 32" className="size-10 shrink-0" aria-hidden="true">
      <rect width="32" height="32" rx="8" className="fill-primary" />
      <circle cx="16" cy="16" r="11.6" fill="none" stroke="#fff" strokeOpacity=".38" strokeWidth="1.6" />
      <path d="M16 6.6c3.4 0 3.9 4.4 5.4 8.3 1.9 4.2 1.5 9.6-5.4 9.6s-7.3-5.4-5.4-9.6c1.5-3.9 2-8.3 5.4-8.3z" fill="#fff" fillOpacity=".18" stroke="#fff" strokeWidth="1.7" strokeLinejoin="round" />
      <path d="M16 10v8.6" fill="none" stroke="#fff" strokeWidth="2.3" strokeLinecap="round" />
      <circle cx="12.9" cy="20.9" r="1.75" fill="#fff" />
      <circle cx="19.1" cy="20.9" r="1.75" fill="#fff" />
    </svg>
    <div className="leading-tight">
      <div className="text-xl font-semibold tracking-tight">CerviOpt</div>
      <div className="text-[0.8rem] text-muted-foreground">EBRT + BT 통합 최적 계획 / 연구용</div>
    </div>
  </div>
}

function UploadBox() {
  const S = useStore(), U = S.upload
  const inFiles = useRef<HTMLInputElement>(null), inFolder = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const pick = (e: React.ChangeEvent<HTMLInputElement>) => { upload([...(e.target.files || [])]); e.target.value = "" }
  return <div
    onDragEnter={(e) => { e.preventDefault(); setDrag(true) }} onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
    onDragLeave={(e) => { e.preventDefault(); setDrag(false) }}
    onDrop={async (e) => {
      e.preventDefault(); setDrag(false)
      const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean)
      let files: File[] = []
      if (entries.length) for (const en of entries) files = files.concat(await entryFiles(en)); else files = [...e.dataTransfer.files]
      upload(files)
    }}
    className={cn("rounded-xl border border-dashed p-3 transition-colors", drag ? "border-primary bg-primary/5" : "border-border")}>
    <div className="text-[0.95rem] font-medium">DICOM 올리기</div>
    <p className="mt-1 text-[0.85rem] leading-relaxed text-muted-foreground">EBRT와 BT 파일을 섞어서 올려도 태그로 분류합니다. 여기로 끌어다 놓아도 됩니다.</p>
    <div className="mt-2.5 flex gap-1.5">
      <Button size="sm" variant="outline" onClick={() => inFiles.current?.click()}><FileUp />파일</Button>
      <Button size="sm" variant="outline" onClick={() => inFolder.current?.click()}><FolderUp />폴더</Button>
    </div>
    <input ref={inFiles} type="file" multiple hidden onChange={pick} />
    <input ref={inFolder} type="file" multiple hidden onChange={pick} {...({ webkitdirectory: "" } as any)} />
    {U.active && <div className="mt-2.5 h-1 overflow-hidden rounded-full bg-muted"><div className="h-full bg-primary transition-all" style={{ width: `${(100 * U.done) / Math.max(U.total, 1)}%` }} /></div>}
    {U.msg && <div className="mt-2 text-[0.8rem] whitespace-pre-line text-muted-foreground">{U.msg}</div>}
  </div>
}

/** Prescription and plan summary of the selected case (EBRT / BT) */
function CaseInfo() {
  const S = useStore(), d = S.detail
  if (!S.sel || !d) return null
  const o = d.overview, pi = d.plan_info || {}, bt = pi.bt, eb: any[] = pi.ebrt || []
  const eqd2 = (D: number, n: number, ab = 10) => (n ? (D * (D / n + ab)) / (2 + ab) : 0)
  const Row = ({ k, children, key_ }: { k: string; children: React.ReactNode; key_?: boolean }) => <div className="contents"><dt className="text-muted-foreground">{k}</dt><dd className={cn("min-w-0 break-words tabular-nums", key_ && "font-semibold text-(--tone)")}>{children}</dd></div>
  const Group = ({ title, children }: { title: string; children: React.ReactNode }) => <div className="border-t border-(--tone)/15 pt-2.5 first:border-t-0 first:pt-0">
    <div className="mb-1.5 flex items-center gap-1.5 text-[0.85rem] font-semibold text-(--tone)"><span className="h-3 w-0.5 rounded-full bg-(--tone)" />{title}</div><dl className="grid grid-cols-[4.5rem_1fr] gap-x-2 gap-y-1 text-[0.85rem] leading-snug">{children}</dl></div>
  const phases: any[] = o?.course?.ebrt?.phases || [], planned = o?.course?.planned_fractions, rx = o?.bt?.prescription_gy
  const done = o?.delivered?.length ?? 0
  // EBRT is distinguished by a gray background, BT (ICR) by a blue background
  const EBRT = "space-y-2.5 rounded-xl border bg-muted/70 p-3 [--tone:var(--foreground)]", BT = "space-y-2.5 rounded-xl border border-primary/30 bg-primary/[0.08] p-3 [--tone:var(--primary)]"
  return <div className="min-h-0 flex-1 space-y-2.5 overflow-auto">
    <div className="flex items-baseline justify-between gap-2 px-1"><span className="truncate text-[0.95rem] font-semibold" title={o?.label || d.case}>{o?.label || d.case}</span><span className="shrink-0 text-[0.8rem] text-muted-foreground">{planLabel(d.fraction, bt?.fractions_planned || planned)}</span></div>
    {!o ? <p className="text-[0.85rem] text-muted-foreground">아직 준비 전입니다. 계산이 끝나면 처방과 계획 정보가 나옵니다.</p> : <>
      <div className={EBRT}>
      <Group title="EBRT 처방">
        {phases.length ? phases.map((p: any, i: number) => <Row key={i} key_ k={phases.length > 1 ? `${i + 1}차` : "선량"}>{fmt(p.dose_gy)} Gy / {p.fractions} fx ({fmt(p.dose_gy / p.fractions, 2)} Gy/fx)</Row>) : <Row k="선량">{o.ebrt.prescription}</Row>}
        {phases.length > 0 && <Row k="EQD2">{fmt(phases.reduce((a: number, p: any) => a + eqd2(p.dose_gy, p.fractions, 10), 0))} Gy (α/β 10) / {fmt(phases.reduce((a: number, p: any) => a + eqd2(p.dose_gy, p.fractions, 3), 0))} Gy (α/β 3)</Row>}
      </Group>
      <Group title="EBRT 계획">
        {!o.ebrt.present && <Row k="선량">선량 격자 없음 (처방 균일 가정)</Row>}
        {o.ebrt.phases.map((p: any, i: number) => <div key={i} className="contents">
          <Row k="기법">{p.technique || "미상"}{p.n_beams ? `, ${p.n_beams}문` : ""}{eb[i]?.energy ? `, ${eb[i].energy}` : ""}</Row>
          <Row k="자세">{p.position || "미상"}{/^..P$/.test(p.position) ? " (엎드림)" : ""}</Row>
          <Row k="최대선량">{fmt(p.max_gy)} Gy</Row>
          {(p.label || eb[i]?.label) && <Row k="계획명">{eb[i]?.label || p.label}</Row>}
          {eb[i]?.date && <Row k="계획일">{eb[i].date}</Row>}
          {eb[i]?.machine && <Row k="장비">{eb[i].machine}</Row>}
          {eb[i]?.tps && <Row k="TPS">{eb[i].tps}</Row>}
        </div>)}
      </Group>
      </div>
      <div className={BT}>
      <Group title="BT 처방">
        <Row key_ k="선량">{planned} fx × {fmt(rx)} Gy = 총 {fmt(rx * planned)} Gy</Row>
        <Row k="EQD2">{fmt(eqd2(rx * planned, planned, 10))} Gy (α/β 10)</Row>
        {bt?.fractions_planned > 0 && <Row k="RTPLAN">{bt.fractions_planned} fx{bt.fraction_dose_gy ? ` × ${fmt(bt.fraction_dose_gy)} Gy` : ""}{bt.fractions_planned === planned ? " (일치)" : " (다름, 확인 필요)"}</Row>}
        {done > 0 && <Row k="진행">앞선 계획 {done}개 완료, 이번이 {d.fraction}번째 계획</Row>}
        {bt?.treatment_type && <Row k="방식">{bt.treatment_type}{bt.technique ? `, ${bt.technique}` : ""}</Row>}
      </Group>
      <Group title="BT 계획">
        <Row k="선원">{o.bt.isotope}, S<sub>K</sub> {fmt(o.bt.air_kerma_strength_U, 0)} U</Row>
        <Row k="dwell">{o.bt.n_dwells}개 / 카테터 {o.bt.channels.length}개</Row>
        <Row k="조사 시간">{fmt(o.bt.total_time_s)} s{o.bt.trak_cgy_m2 != null ? `, TRAK ${fmt(o.bt.trak_cgy_m2, 3)} cGy·m²` : ""}</Row>
        {Object.keys(o.bt.structures || {}).length > 0 && <Row k="표적 부피">{["HR_CTV", "GTV", "IR_CTV"].filter((n) => o.bt.structures[n] != null).map((n) => `${n} ${fmt(o.bt.structures[n])} cm³`).join(", ") || "–"}</Row>}
        {bt?.label && <Row k="계획명">{bt.label}</Row>}
        {bt?.date && <Row k="계획일">{bt.date}</Row>}
        {bt?.tps && <Row k="TPS">{bt.tps}</Row>}
        {bt?.approval && <Row k="승인">{bt.approval}</Row>}
      </Group>
      </div>
    </>}
  </div>
}

export function Sidebar() {
  const S = useStore()
  return <aside className="panel flex min-h-0 w-[clamp(19rem,17vw,26rem)] shrink-0 flex-col gap-4 p-4">
    <Brand />
    <UploadBox />
    <div className={cn("flex min-h-0 flex-col", S.sel && S.detail ? "max-h-[38%] shrink-0" : "flex-1")}>
      <div className="px-1 pb-1.5 text-[0.85rem] font-medium text-muted-foreground">케이스 {S.cases.length ? S.cases.length : ""}</div>
      <div className="min-h-0 flex-1 space-y-3 overflow-auto pr-1">
        {!S.cases.length && <p className="px-1 text-[0.85rem] text-muted-foreground">아직 케이스가 없습니다. DICOM을 올리면 여기에 나타납니다.</p>}
        {S.cases.map((c: any) => <div key={c.id}>
          <div className="flex items-baseline justify-between gap-2 px-1">
            <span className="truncate text-sm font-medium" title={c.label}>{c.label}{!c.has_ebrt && <span className="ml-1 text-[0.85rem] font-normal text-muted-foreground">EBRT 없음</span>}</span>
          </div>
          {c.fractions.length ? c.fractions.map((f: any) => {
            const on = S.sel && S.sel.case === c.id && S.sel.fx === f.fx
            return <button key={f.fx} onClick={() => select(c.id, f.fx)}
              className={cn("mt-1.5 flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-left text-[0.95rem] transition-colors",
                on ? "bg-primary/10 ring-1 ring-primary/50" : "hover:bg-accent")}>
              <span className="tabular-nums" title="RTPLAN의 Number of Fractions Planned와 회당 선량. 총 EQD2는 이 횟수 전체로 평가합니다.">BT 계획 {f.fx}{(f.planned || c.planned) > 0 && <span className="ml-1.5 text-[0.85rem] text-muted-foreground">{f.planned || c.planned} fx{f.fraction_dose_gy ? ` × ${fmt(f.fraction_dose_gy)} Gy` : ""}</span>}</span><StagePill f={f} />
            </button>
          }) : <div className="px-1 text-[0.8rem] text-muted-foreground">{c.note || ""}</div>}
        </div>)}
      </div>
    </div>
    <CaseInfo />
  </aside>
}
