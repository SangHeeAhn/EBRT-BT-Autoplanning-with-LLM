#!/usr/bin/env python3
"""Turn model comparison results (output/model_compare/*.json) into a single HTML page with charts.

    python tools/plot_model_compare.py                              # latest.json -> report.html
    python tools/plot_model_compare.py A.json B.json --titles "text" "vlm" --out compare.html

No external libraries or CDN are used (inline SVG). Cases are written by number only.
Only two colors are used, blue (model) + gray (rule-based); names are distinguished by axis labels.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = "규칙 기반 (LLM 없음)"

CSS = """
:root{color-scheme:light;--bg:#fafafa;--surface:#fff;--border:#e4e4e7;--text:#191919;--muted:#666;--grid:#ececee;
 --model:#257de0;--rule:#a1a1aa;--bad:#dc2626;--bad-bg:rgba(220,38,38,.08);--ok-bg:rgba(37,125,224,.08)}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111113;--surface:#191919;--border:#2e2e33;--text:#efefef;
 --muted:#9c9c9c;--grid:#26262a;--model:#338ced;--rule:#71717a;--bad:#f87171;--bad-bg:rgba(248,113,113,.12);--ok-bg:rgba(51,140,237,.14)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 Pretendard,"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 24px 60px}h1{font-size:22px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:18px;margin:36px 0 2px;letter-spacing:-.01em}h3{font-size:15px;margin:0 0 2px}
.sub{color:var(--muted);font-size:13.5px;margin:0 0 14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px 20px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--muted);margin:6px 0 4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
svg{display:block;width:100%;height:auto;font-variant-numeric:tabular-nums}svg text{fill:var(--text);font-size:13px}
svg .m{fill:var(--muted)}svg .g{stroke:var(--grid);stroke-width:1}svg rect.hit{fill:transparent}svg g.row:hover rect.hit{fill:var(--grid);opacity:.5}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}th,td{border-top:1px solid var(--border);padding:7px 10px;text-align:left;vertical-align:top}
thead th{border-top:none;color:var(--muted);font-weight:500}td.ok{background:var(--ok-bg)}td.bad{background:var(--bad-bg)}
.tag{font-weight:600}.bad .tag{color:var(--bad)}.small{color:var(--muted);font-size:12.5px}.note{color:var(--muted);font-size:13px;margin-top:10px}
"""


def esc(x) -> str:
    return html.escape(str(x))


def short(model: str) -> str:
    return "규칙 기반" if model == BASELINE else model.split("/")[-1]


def nice_ticks(vmax: float) -> list[float]:
    """Nice ticks from 0 to vmax (1·2·5 x 10^n spacing, about 4 of them)."""
    import math
    if vmax <= 0:
        return [0]
    raw = vmax / 4
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    return [round(k * step, 6) for k in range(int(vmax / step) + 1)]


def bars(rows: list[tuple[str, list[tuple[float, str, str]], str]], vmax: float, unit: str = "",
         ticks: list[float] | None = None) -> str:
    """Horizontal bars. rows: (label, [(value, css color variable, tooltip)...] joined end to end, text written on the right)."""
    lw, rw, bh, gap, top = 176, 132, 18, 14, 8          # widths drawn at nearly 1:1 on screen (so the text does not shrink)
    w = 590
    pw = w - lw - rw
    h = top + len(rows) * (bh + gap) + 22
    vmax = vmax or 1.0
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for t in ticks or nice_ticks(vmax):
        x = lw + pw * t / vmax
        out.append(f'<line class="g" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{h - 20}"/>'
                   f'<text class="m" x="{x:.1f}" y="{h - 5}" text-anchor="middle" style="font-size:12px">{t:g}{unit}</text>')
    for i, (label, segs, right) in enumerate(rows):
        y = top + i * (bh + gap)
        tip = " · ".join(s[2] for s in segs if s[2])
        out.append(f'<g class="row"><title>{esc(label)}: {esc(tip)}</title>'
                   f'<rect class="hit" x="0" y="{y - gap / 2:.1f}" width="{w}" height="{bh + gap}"/>'
                   f'<text x="{lw - 10}" y="{y + bh - 4.5}" text-anchor="end">{esc(label)}</text>')
        x = float(lw)
        live = [s for s in segs if s[0] > 0]
        for j, (v, color, _) in enumerate(live):
            sw = pw * v / vmax
            g = 2 if j < len(live) - 1 else 0                 # 2px background-colored gap between adjoining segments
            r = 4 if j == len(live) - 1 else 0                # round only the end; keep the baseline side square
            ww = max(sw - g, 1.0)
            if r:
                out.append(f'<path fill="var({color})" d="M{x:.1f},{y} h{max(ww - r, 0):.1f} a{r},{r} 0 0 1 {r},{r} '
                           f'v{bh - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{max(ww - r, 0):.1f} z"/>')
            else:
                out.append(f'<rect fill="var({color})" x="{x:.1f}" y="{y}" width="{ww:.1f}" height="{bh}"/>')
            x += sw
        out.append(f'<text x="{x + 8:.1f}" y="{y + bh - 4.5}">{esc(right)}</text></g>')
    out.append(f'<line x1="{lw}" x2="{lw}" y1="{top - 4}" y2="{h - 20}" stroke="var(--muted)" stroke-width="1"/></svg>')
    return "".join(out)


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="background:var({c})"></span>{esc(t)}</span>' for c, t in items) + "</div>"


def section(res: dict, title: str) -> str:
    rank = res["ranking"]
    rows = res["rows"]
    nums = res.get("case_numbers") or list(range(1, len(res["cases"]) + 1))
    case_no = {c["case"]: nums[i] for i, c in enumerate(res["cases"])}
    s = res.get("llm_settings") or {}
    meta = [f"방식 {res.get('arm')}", f"반복 {res.get('repeat')}회", f"케이스 {', '.join(str(n) for n in nums)}",
            f"만든 때 {res.get('created', '').replace('T', ' ')}"]
    if s:
        meta.append(f"max_tokens {s.get('max_tokens')}" + (", 사고 끄기 요청" if s.get("disable_thinking") else ""))
    out = [f"<h2>{esc(title)}</h2><p class='sub'>{esc(' · '.join(meta))}</p><div class='grid'>"]

    # 1. Passes — separate passing plans made by the model from passes where the model was not called or the rule solved it instead
    r1 = []
    for x in rank:
        total = x["runs"] + x.get("errors", 0)
        md = x.get("model_driven", 0)
        if x["model"] == BASELINE:
            segs = [(x["passed"], "--rule", f"통과 {x['passed']}/{total}")]
        else:
            segs = [(md, "--model", f"모델 제안이 반영된 통과 {md}"),
                    (x["passed"] - md, "--rule", f"모델 제안 없이 통과 {x['passed'] - md}")]
        r1.append((short(x["model"]), segs, f"{x['passed']}/{total}"))
    vmax = max(x["runs"] + x.get("errors", 0) for x in rank)
    out.append("<section class='panel'><h3>가드를 통과한 실행 수</h3>"
               "<p class='sub'>파랑만 모델의 성과다. 회색은 첫 최적화가 이미 충족했거나 규칙이 푼 것.</p>"
               + legend([("--model", "모델 제안이 반영된 통과"), ("--rule", "모델 제안 없이 통과 / 규칙 기반")])
               + bars(r1, vmax, ticks=list(range(0, int(vmax) + 1, max(1, int(vmax) // 5)))) + "</section>")

    # 2. Source of the proposals
    llm = [x for x in rank if x["model"] != BASELINE]
    r2 = [(short(x["model"]),
           [(x.get("llm_proposals", 0), "--model", f"모델 제안 {x.get('llm_proposals', 0)}"),
            (x.get("fallback_proposals", 0), "--rule", f"규칙이 대신 {x.get('fallback_proposals', 0)}")],
           f"{x.get('llm_proposals', 0)} / {x.get('fallback_proposals', 0)}"
           + (f" · 실패 {x.get('failed_calls', 0)}" if x.get("failed_calls") else "")
           + (f" · 잘림 {x.get('truncated_calls', 0)}" if x.get("truncated_calls") else "")) for x in llm]
    vmax = max([x.get("llm_proposals", 0) + x.get("fallback_proposals", 0) for x in llm] or [1])
    out.append("<section class='panel'><h3>제안을 낸 주체</h3>"
               "<p class='sub'>모델 호출이 실패하면 규칙이 대신 제안한다. 회색이 길수록 그 결과는 규칙 기반에 가깝다.</p>"
               + legend([("--model", "모델이 낸 제안"), ("--rule", "모델 실패로 규칙이 대신 낸 제안")])
               + bars(r2, vmax) + "</section>")

    # 3. Time
    r3 = [(short(x["model"]), [(x["mean_time_s"] or 0, "--rule" if x["model"] == BASELINE else "--model",
                                f"평균 {x['mean_time_s']} s")], f"{x['mean_time_s']} s") for x in rank]
    out.append("<section class='panel'><h3>실행 한 건의 평균 시간</h3><p class='sub'>초. 모델을 부르지 않은 실행도 포함한 평균.</p>"
               + bars(r3, max(x["mean_time_s"] or 0 for x in rank), " s") + "</section>")

    # 4. Thinking token ratio
    r4 = []
    for x in llm:
        ct = x.get("completion_tokens") or 0
        pct = round(100 * x.get("reasoning_tokens", 0) / ct) if ct else None
        r4.append((short(x["model"]), [(pct or 0, "--model", f"사고 {x.get('reasoning_tokens', 0):,} / 출력 {ct:,} 토큰")],
                   "응답 없음" if pct is None else f"{pct} %"))
    out.append("<section class='panel'><h3>출력 토큰 중 사고(reasoning) 비율</h3>"
               "<p class='sub'>높을수록 답보다 사고 과정에 토큰을 쓴다. 한도에 닿으면 답이 잘린다.</p>"
               + bars(r4, 100, " %", ticks=[0, 25, 50, 75, 100]) + "</section></div>")

    # 5. Per-case table
    models = [x["model"] for x in rank]
    cases = sorted({r["case"] for r in rows}, key=lambda c: case_no[c])
    th = "".join(f"<th>케이스 {case_no[c]}</th>" for c in cases)
    body = []
    for m in models:
        tds = []
        for c in cases:
            rs = [r for r in rows if r["model"] == m and r["case"] == c]
            if not rs:
                tds.append("<td>–</td>")
                continue
            n_ok = sum(bool(r.get("passed")) for r in rs)
            n_md = sum(bool(r.get("model_driven")) for r in rs)
            errs = sum(bool(r.get("error")) for r in rs)
            cls = "ok" if n_ok == len(rs) else "bad" if n_ok == 0 else ""
            head = ("통과" if n_ok == len(rs) else "통과 못함" if n_ok == 0 else "일부 통과") + (f" {n_ok}/{len(rs)}" if len(rs) > 1 else "")
            lines = [f"<span class='tag'>{head}</span>"]
            good = [r for r in rs if not r.get("error")]
            if good:
                aims = sorted({f"{r['aims_met']}/{r['n_constraints']}" for r in good})
                lines.append(f"aim {', '.join(aims)}")
                if m != BASELINE:
                    n_llm = sum(r.get("llm_proposals", 0) for r in good)
                    n_fb = sum(r.get("fallback_proposals", 0) for r in good)
                    if n_llm + n_fb == 0:
                        lines.append("모델 호출 없음 (첫 최적화가 충족)")
                    else:
                        lines.append(f"모델 제안 {n_llm}, 규칙이 대신 {n_fb}"
                                     + (f" · 모델이 만든 통과 {n_md}/{len(rs)}" if len(rs) > 1 else ""))
                ex = [r["best_attempt"]["limit_excess_gy"] for r in good if not r.get("passed") and r.get("best_attempt")]
                if ex:
                    lines.append(f"최선 시도의 limit 초과 {min(ex):g}" + (f"–{max(ex):g}" if max(ex) != min(ex) else "") + " Gy")
            if errs:
                lines.append(f"오류 {errs}건")
            tds.append(f"<td class='{cls}'>{lines[0]}<div class='small'>{'<br>'.join(lines[1:])}</div></td>")
        body.append(f"<tr><td>{esc(short(m))}</td>{''.join(tds)}</tr>")
    out.append("<section class='panel' style='margin-top:14px'><h3>케이스별 결과</h3>"
               "<p class='sub'>aim = 충족한 aim 수 / 평가한 제약 수. limit 초과 = 통과안이 없을 때 가장 나았던 시도가 limit을 넘긴 합계 (EQD2).</p>"
               f"<table><thead><tr><th>모델</th>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"
               + "".join(f"<p class='note'>{esc(n)}</p>" for n in res.get("notes", [])) + "</section>")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("results", nargs="*", help="결과 JSON (기본: output/model_compare/latest.json)")
    ap.add_argument("--titles", nargs="*", default=[], help="결과마다 붙일 제목")
    ap.add_argument("--out", default=None, help="저장할 HTML (기본: 첫 결과 파일 옆의 report.html)")
    a = ap.parse_args()
    paths = [Path(p) for p in a.results] or [ROOT / "output" / "model_compare" / "latest.json"]
    parts = []
    for i, p in enumerate(paths):
        res = json.loads(p.read_text("utf-8"))
        parts.append(section(res, a.titles[i] if i < len(a.titles) else f"{res.get('arm', '')} · {p.stem}"))
    out = Path(a.out) if a.out else paths[0].parent / "report.html"
    out.write_text(f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>LLM 모델 비교</title><style>{CSS}</style></head><body><main><h1>LLM 모델 비교</h1>"
                   f"<p class='sub'>같은 케이스·목표·가드에서 최적화 가중치를 정하는 모델만 바꾼 결과. 연구용.</p>{''.join(parts)}</main></body></html>",
                   encoding="utf-8")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
