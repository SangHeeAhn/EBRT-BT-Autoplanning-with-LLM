# Progress (as of the morning of 2026-12-17)

See `RUNNING.md` for the run commands and access addresses, and `README.md` for the feature descriptions.
Cases are referred to by number only (folder order 1–5).

## 1. Model comparison results

Subjects: cases 2·3·4, fx1. 5 models (medgemma-2-26b, qwen3.8-27b, gemma-4-31b, muse-glimmer, qwen4-35b) + rule-based.
qwen4 requires `--load-context qwen/qwen4-35b-a3b=32768`.

| Condition | Result file (`output/model_compare/`) | Case 2 | Case 3 | Case 4 |
|---|---|---|---|---|
| vlm, 1 run (5 cases) | `20261216T194304.json` | 5/5 | 1/5 (medgemma) | 0/5 |
| text, 1 run | `20261216T214124.json` | 5/5 | 1/5 (medgemma) | 0/5 |
| vlm, 3 repeats (`--repeat 3 --vary`) | `20261217T023504.json` | 15/15 | 0/15 | 0/15 |
| vlm, reasoning off (`--no-think`) | `20261217T033037.json` | 5/5 | 0/5 | 0/5 |
| vlm + plan query tools (`--tools`) | `20261217T071931.json` | 5/5 | 3/5 (medgemma, qwen3.8, muse) | 0/5 |
| vlm + tools + RV point objective (medgemma and qwen4 only) | `20261217T080254.json` | 2/2 | 2/2 | 0/2 |

The rule-based method passes only case 2 in all conditions.

- Chart report: `output/model_compare/report.html` (includes all six conditions)
- Run logs: `output/model_compare/logs/step1~5.log`
  (step3 = text, step2 = 3 repeats, step1 = reasoning off, step4 = tools, step5 = tools + RV point)

### What we learned

- Only in the condition with the plan query tools on did several models pass case 3. It was a single run, so reproducibility is unconfirmed.
- medgemma and gemma-4 never called a tool. medgemma passed with just the plan summary put into the prompt, and its time was unchanged (about 300 s).
- qwen3.8 and muse, which actually call the tools, take 23–25 minutes per case, more than 3 times slower.
- Case 4 is at bladder D2cm³ 87.4 Gy and D90 80.6 Gy, so it appears that it cannot be solved by weight adjustment alone. The closest attempt exceeded the limit by 1.13 Gy.
- Reasoning off actually took effect only for qwen3.8·qwen4·gemma-4 (reasoning ratio 0 %); the time dropped by a factor of 3–5 and the pass rate was the same. It does not turn off for medgemma·muse.
- qwen4 has call failures and truncations in all conditions.
- medgemma passing case 3 in the single vlm run was not reproduced in the 3 repeats.

## 2. Features added this time

- **Viewing the images the model saw**: "모델이 본 영상" (Images the model saw) in the web detail panel. Saved in `output/<case>/web/fx<k>_sent/`.
- **Plan query tools (MCP style)**: `ebrtbt/agent/plan_tools.py`. Key points, target–organ trade-off, priorities, protocol guidance, weight sensitivity, dry run.
  The "계획 조회 도구" (Plan query tools) checkbox at the top of the web UI, or `--tools`. Off by default. The MCP server (`mcp_server.py`) has the same tools.
- **RV point optimization objective (option)**: `agent.point_objectives` / `--point-objectives RV_point`. Off by default.
- **CLI export read-back check**: `run_plan.py --export` reads the saved RTPLAN back and checks the dwell times.
- **Model comparison screen**: pass bars, and columns for model proposals·fallbacks, failures·truncations, reasoning ratio and tool calls.
- **Dose color bar**: inside the image on the right. Drag the handles to change the dose range that is colored. Dragging the band moves the whole range, and double-clicking restores the default.
  The display was checked with a capture; the dragging behavior was not checked directly in a browser.
- **Full-screen DVH**: the DVH card below the image was removed. Pressing the "DVH" button at the top of the right panel opens it as a full-screen window (initial plan / LLM-adjusted plan / side by side).
  The default screen and the window display were checked with captures; the "나란히" (Side by side) view and the button click were not checked directly.

Unit tests: 231 passed, 9 skipped (as of before the dose color bar was added. After that, only `tsc` and the build were checked).

## 3. Decisions needed

1. Whether to turn "계획 조회 도구" on by default in the web UI. Before turning it on, confirming reproducibility with 3 repeats of the tools condition is recommended (about 1 hour with medgemma only).
2. Whether to adopt the RV point as an optimization objective by default. The limit excess of the rule-based method falls from 13.25 → 1.96 Gy in case 3 and from 13.33 → 3.94 Gy in case 4, but D90 goes down, and direct comparison with earlier comparison results becomes impossible.
3. How to count the number of fractions for re-planned BT.

## 4. Remaining work

- Repeated runs of the tools condition (reproducibility)
- Checking the dragging behavior of the dose color bar; the problem that the right-side orientation marker (L) overlaps the image on narrow screens
- Strengthening the registration cache fingerprint (changing it causes all 5 cases to be re-registered)
- Improving the incoming-folder watcher (currently it looks only at the modification time)

## Code version (added in the afternoon of 2026-12-17)

- The project folder was made a git repository (remote: public GitHub repository SangHeeAhn/EBRT-BT-Autoplanning-with-LLM). Result files contain a `code` item (commit, dirty, source hash).
- The results of the six conditions in section 1 above were produced before that, so they have no code version. The code changed between the runs of the conditions, so
  to use them for comparison between conditions they must be rerun on the same commit.
- Run comparison experiments after committing. `run_model_compare.py` prints the code version when it finishes.

## Registration review screen (added in the afternoon of 2026-12-17)

- "정합 평가" (Registration review) in the left menu: checking the automatic registration, saving a manual (rigid) registration, review metrics (DSC·MDA·HD95·centroid distance). The description is in the README.
- The server flow was checked with a synthetic-case test. On real cases, only the screen display and the metrics were checked; saving a manual registration was not tried.
- Image dragging, wheel and crosshair behavior in the screen were not checked directly in a browser.

- Registration review: window/level adjustment (numeric input, right-button drag), improved dragging speed, three planes of the same size.
- Plan review: two auxiliary planes (small windows) and a structure 3D window were added. Direct interaction (clicking·rotating) was not checked in a browser.

## 5. Restarting after a reboot

- The web server stops on reboot. Start it again with the commands in `RUNNING.md`. A new access token is issued when the server is started.
- Check that the LM Studio server (`http://localhost:1234/v1`) is running.
- No evaluation is currently running.

## LM Studio model selection (added 2026-12-17)

- With no model chosen, the first entry of LM Studio's model list was used; when that was an embedding model every LLM call failed with HTTP 400 and the run fell back to heuristics.
- Now embedding models are skipped, an already loaded model is preferred, and when the model is not in memory the program asks LM Studio to load it (`POST /api/v1/models/load`). Checked against the real LM Studio: the selected model loaded in 23 s.
- Documents and code comments were translated into English (UI text, messages and LLM prompts stay Korean). `실행방법.md` -> `RUNNING.md`, `진행상황.md` -> `PROGRESS.md`.
