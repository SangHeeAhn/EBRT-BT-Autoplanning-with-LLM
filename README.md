# BT plan adjustment based on cumulative EBRT + brachytherapy EQD2 (research use)

For cervical cancer, this tool produces a proposed dwell time adjustment for the next BT fraction, taking into account
both the EBRT dose already delivered and the preceding BT fractions. The design follows `EBRT+Brachy 통합 VLM 모델 연구 가능성 검토.docx`
(a feasibility review of an integrated EBRT + brachy VLM model).

- Dose, metrics and verdicts are computed by deterministic code. The LLM/VLM only adjusts the optimization weights and explains the rationale.
- A proposed adjustment is shown to the physician only after it passes the EMBRACE verification tool (the guard). Whether it passes
  is decided not by the model but by the orchestrator, which recomputes the metrics from the dwell times.
- **For research and secondary verification. Not for stand-alone clinical use.** The exported RTPLAN is `UNAPPROVED` and must go
  through TPS recalculation and independent verification.

## Quick start

```
pip install -r requirements.txt
python tools/make_synthetic_case.py --out data/SYN001 --boost     # synthetic phantom (not patient data)
python -m unittest discover -s tests -t .                         # 241 tests (9 skipped if the Geneva case is absent)

python run_accumulate.py --case data/SYN001 --fraction 2 --figures     # step 2: cumulative EQD2
python run_plan.py --case data/SYN001 --fraction 2 --arm rule          # step 5: rule-based
python run_plan.py --case data/SYN001 --fraction 2 --arm all --model medgemma-2-26b-a4b-it
python run_vlm_eval.py --case data/SYN001 --fraction 2 --model medgemma-2-26b-a4b-it   # step 4
```

Put real data in the folder structure described in `data/README.md`. Results accumulate in `output/<case>/`.

## Web UI (`app_server.py`)

```
python app_server.py                       # access from this PC only (127.0.0.1:8770)
python app_server.py --host 0.0.0.0 --token <TOKEN>   # access from other PCs on the intranet
```

Open the address shown in the console window (it includes the token) in a browser. The server uses only the standard library and
does not reference any external CDN, so it works as is on an intranet.

1. **Add DICOM** — upload files or folders in the UI, or put them in the `incoming/` folder. EBRT and BT may be
   mixed; they are sorted by their tags (`ebrtbt/ingest.py`): objects with the same Frame of Reference are grouped, a group
   with a brachy RTPLAN becomes a BT fraction (fx1, fx2 … in order of plan date), and a group with an external-beam RTPLAN·RTDOSE
   becomes EBRT. The case folder name is a hash of the PatientID, and the ID used for display is kept in `case.json`.
2. **Automatic processing** — registration → cumulative EQD2 → verification of the initial plan → dwell time adjustment run in sequence.
3. **View** — the `BT · 누적 EQD2` (BT · cumulative EQD2) tab draws, on the BT CT, the predicted total EQD2 (α/β 3 or 10), the physical dose
   of this fraction, and the EBRT EQD2 mapped by registration. The `EBRT` tab shows the physical dose and EQD2 on the EBRT CT.
   You can switch between the initial plan / adjusted plan / edited plan.
4. **Confirm** — confirm one of: the adjusted plan, a plan you edited yourself, or keeping the initial plan, together with the reviewer's name.
   The guard checks again immediately before confirmation, and a rejected plan can be confirmed only after a reason is entered. When an adjusted
   or edited plan is confirmed, an RTPLAN in which **only the dwell times are changed** is saved to `outgoing/` (positions and catheters are as in the original,
   `ApprovalStatus=UNAPPROVED`). The confirmation record is kept in `output/<case>/fxN_confirmation.json`.

Things to know

* The dose map in the UI is for display (2 mm grid, 16-bit quantization). The values used for the verdict are those in the verification table.
* If the first optimization meets all objectives, the model is not called (this is shown in the UI).
* There is no TLS. Patient information travels in plain text, so use it only on a trusted intranet.
* Originals put in `incoming/` are moved to `incoming/_processed/` after processing. No anonymization is performed.
* If one fraction folder has several RTPLANs·RTSTRUCTs, only the latest is used and the rest are moved to `superseded/`.

### Registration method

The default is **rigid** registration. You can choose deformable under "정합" (Registration) at the top of the screen; after changing it,
you must press "정합부터 다시 계산" (Recalculate from registration) in the case for it to take effect for that case. When structure-based, deformable registration uses
diffeomorphic demons (`registration.deformable_method`; can be reverted to `bspline`).
The overlaid EBRT CT is always the rigidly mapped image by default, and the deformably mapped image is shown with a checkbox
(deformable registration aligns only the contours, so warping the CT with that displacement makes the image look distorted).

### Registration review and manual registration (added 2026-12-17)

"정합 평가" (Registration review) in the left menu. Pick a case whose automatic registration has finished and view the BT CT and EBRT CT overlaid in three planes
(blend · checkerboard · color-coded, soft-tissue · bone window).

* **"자동 정합 승인" (Approve automatic registration)**: only leaves a record together with the reviewer's name. The calculation does not change.
* **"수동 정합" (Manual registration)**: align the EBRT CT by dragging the image or entering translation (mm) and rotation (degrees) values. On saving, the EBRT dose is
  mapped again with that rigid transform and everything from cumulative EQD2 onward is recalculated (existing adjusted plans are deleted). Even if deformable registration was chosen, only rigid is used when a manual registration exists.
* **"평가 기록 지우기" (Clear review record)**: reverts to automatic registration.
* Automatic calculation does not wait for the review. A case that has not been reviewed is shown as "정합 미확인" (Registration not reviewed) in the summary of the plan review screen.
  The verdict (guard) follows the DVH summation path, so it does not depend on the registration.
* The record is `output/<case>/registration/fx<k>_manual.json`. Console runs and model comparison follow the same record.
  If the CT files change, the saved manual registration is not used.
* Review metrics (`registration.mapping_qa`): DSC, mean surface distance (MDA), HD95 and centroid distance of bone and of common structures.
  As tolerance levels, the display criteria use DSC of about 0.8 or more and MDA within about 2–3 mm from AAPM TG-132 (Brock et al., Med Phys 2017).
  Target registration error (TRE) is not computed because there is no landmark input. The metrics are computed on a 3 mm working grid.
* Structure contours are not drawn over the images (not yet available).

### Auxiliary planes and structure 3D (added 2026-12-17)

* At the bottom left of the image in the plan review screen, the other two planes are shown as small windows. The yellow line is the position of the plane shown large.
  Clicking a small window moves the plane to that point, and clicking its title shows that plane large.
* "3D" button: shows the structure surfaces in 3D (`frontend/src/components/app/Volume3D.tsx`, WebGL without a library).
  They are built from masks on the 2 mm dose grid, so a staircase shape remains. It is for checking spatial relationships.

### TPS dose check (TG-43)

The BT dose computed by the TPS (Oncentra etc.) is recomputed from the same RTPLAN by the in-house TG-43 engine and compared
(`ebrtbt/tps_check.py`). It looks at point doses (dose reference), structure DVH metrics (D90·D98·D2cm³), and the dose distribution
in the range of 50–300 % of the prescription. It appears in the "TPS 선량 검증" (TPS dose check) card in the UI, and from the console:

```
python -m ebrtbt.tps_check data/<case> [fraction]
```

The tolerances are changed with `tps_check` in `config/default.json` (default: points ±2 %, DVH ±3 %, distribution 95 % within ±5 %).
The DVH and distribution comparison is done only if the BT RTDOSE contains a 3D dose grid.

### LLM model comparison

Adjustment results are compared with the same cases, objectives and guard, changing only the model (`ebrtbt/model_compare.py`). Start it from
"모델 비교" (Model comparison) on the left of the UI by choosing two or more models, or from the console:

```
python run_model_compare.py --list
python run_model_compare.py --models <modelA> <modelB> [--arm vlm|text] [--repeat 3]
```

The rule-based method (no LLM) runs alongside as the baseline. The ranking order is guard pass rate → mean aim fulfilment of passing plans →
amount of limit excess → number of limit violations → time. Results are saved in `output/model_compare/`.

Pass/fail alone does not tell whether the model solved the problem, so the following are recorded as well (added 2026-12-16).

* `llm_proposals` / `fallback_proposals`: the number of proposals made by the model, and the number of proposals made by the rules instead because the model failed.
* `model_driven`: a passing plan in which at least one model proposal was applied. A run in which the first optimization already met the objectives and the model
  was not called is not `model_driven` even if it passes. `model_only`: one with no proposals made by the rules mixed in.
* `llm`: call statistics — numbers of successes, timeouts, empty responses and errors, number of responses truncated at the token limit, and reasoning tokens.
* `model_info`, `llm_settings`: the model's quantization and architecture, and the call settings.
* A run that could not connect to the LLM server is counted as an error, not as a pass.

## Running real data in one go (`run_case.py`)

```
python run_case.py --source <folder containing DICOM> --arm vlm --model medgemma-2-26b-a4b-it
python run_case.py --case data/<case> --skip-plan        # up to the EQD2 analysis only
```

It sorts mixed DICOM by tags and copies it to `data/<case>/`, then for the last BT fraction runs, in sequence,
registration → cumulative EQD2 → dwell time adjustment → saving the UNAPPROVED RTPLAN.
Opening the same case in the web UI uses the saved registration result as is.

## EBRT technique and patient position (VMAT / 3D-CRT prone)

The technique (VMAT · IMRT · 3D-CRT) and the position (`PatientPosition`) are read from the EBRT RTPLAN and shown in the log and
the UI. When 3D-CRT was delivered in the prone position (HFP, belly board) and BT was imaged in the supine position:

* DICOM patient coordinates are patient-based, so the image is not rotated by 180 degrees. However, the row and column directions of the CT·RTDOSE
  are stored flipped, so they are read after being corrected to patient-coordinate order.
* If the positions differ, the rigid step is aligned **on bone only** (`registration.rigid_metric = auto`).
  The couch and belly board outside the body are removed, the correlation coefficient of the bone image is used, and the pelvic tilt is
  started from 0, ±12 and ±24 degrees and the best match is chosen.
* If both RTSTRUCTs have two or more common structures (bladder, rectum, etc.), structure-based
  deformable registration is added on top. Otherwise deformable registration is not performed and only the bone-based rigid is used.
* The positional uncertainty of voxel accumulation is widened to ±5 mm (`accumulation.uncertainty_sigma_mm_posture`), and
  a warning is given if the bone overlap DSC after rigid is below 0.5 or the rotation exceeds 25 degrees.
* The verdict (guard) still follows the DVH summation path, which is independent of position. Voxel accumulation is a reference value.

To test with a synthetic case: `python tools/make_synthetic_case.py --out data/SYNP01 --boost
--technique 3D-CRT --prone`.

## What is computed

```
predicted total EQD2 = EBRT term + sum of EQD2 of completed BT fractions + EQD2 of current plan x remaining fractions
```

| Path | EBRT term | Use |
|---|---|---|
| (1) DVH summation with uniform assumption | Prescription dose (45 Gy/25 fx etc.) | **Basis of the guard verdict** (EMBRACE standard) |
| (2) Patient-specific EBRT DVH summation | Structure D2cm3 of the EBRT plan (no DIR) | Reference. Becomes the verdict basis if `ebrt.basis` is changed to `patient_dvh` |
| (3) DIR voxel accumulation | Per-voxel EQD2 mapped onto the BT CT by registration | Reference. Shown together with the range for a registration error of ±σ mm |

`run_accumulate.py` prints the three methods side by side. Whether (3) is better than (2) is the justification for using DIR.

## Plan adjustment flow (`run_plan.py`)

1. Compute the remaining margin: subtract EBRT and the completed fractions from the total EQD2 constraint and divide by the remaining number of fractions
   to convert it into **the physical dose objective for this fraction** (`ebrtbt/budget.py`). The aim is soft, the limit is hard.
2. Agent loop: the model adjusts the weights and objective doses, and the convex optimizer solves for the dwell times.
   If CTV-HR D90 exceeds the upper aim bound (95 Gy), the dwell times are scaled down uniformly to bring it to the middle of the aim range.
3. Guard: if a limit is violated, the plan is rejected and the reason is returned to the model (up to `agent.max_guard_retries` times).
4. If it still does not pass, feasibility is explored. If all limits cannot be satisfied simultaneously,
   the two options "표적 우선" (target first) and "OAR 우선" (OAR first) are handed to the physician, and no adjusted plan is presented.
5. The initial plan, the adjusted plan and the physician's final plan (to be filled in later) are saved in one JSON.

The three arms for the comparison experiment share the same objectives, optimizer and safety mechanisms.

| arm | Who sets the conditions | Input |
|---|---|---|
| `rule` | Rules (heuristics) | Metrics |
| `text` | text LLM | Metrics table + guard table + clinical context |
| `vlm` | VLM | **The same text** as text + cumulative dose slice figure + DVH figure |

Dose numbers appearing in the rationale are checked against the values given in the prompt, and numbers with no source are counted (`audit`).

## Folder structure

```
brachyplan/          copy of the engine of the earlier LLM_Based_Brachy_Therapy_Autoplanning (TG-43, optimizer, LM Studio client)
ebrtbt/
  eqd2.py            LQ conversion and its inverse
  config.py          config loading, constraint table hash
  ebrt.py            RTDOSE loading and interpolation, per-phase EQD2, EBRT structure DVH
  mapping.py         coordinate mapping (identity / rigid / displacement field)
  registration.py    SimpleITK rigid + B-spline, DSC·HD95·Jacobian validation
  course.py          treatment course (EBRT prescription, completed fractions)
  accumulate.py      DVH metric summation — decision path
  voxel.py           voxel accumulation — auxiliary path, per-voxel OAR upper-bound optimization problem
  budget.py          remaining margin -> per-fraction objective
  guard.py           EMBRACE verification tool
  feasibility.py     exploration of whether the limits can be met simultaneously
  case.py            reading the case folder, building the session
  render.py          dose slice and DVH figures
  tools.py           tool functions shared by MCP and scripts
  agent/plan_tools.py  plan query tools (key points, trade-off, weight sensitivity, dry run, protocol principles)
  agent/             planners (three arms) · orchestrator · audit · vlm_eval
config/default.json  constraint table (EMBRACE II Table 4), institutional criteria, registration·agent·LLM settings
run_accumulate.py  run_plan.py  run_vlm_eval.py  mcp_server.py
tools/make_synthetic_case.py
tests/               241 unittest tests
```

## Configuration

Copy `config/default.json`, change it, and pass it with `--config` (a partial file containing only the items to change also works).

- `constraints`: aim and limit values. The constraint table version and hash are recorded in the guard report.
- `institution_checks`: upper bound on dwell time, range of change in total irradiation time, upper bound on HR-CTV V200. Off by default (null).
- `ebrt.basis`: the EBRT basis of the guard (`prescription` | `patient_dvh`).
- `agent.limit_margin_gy`: the width by which the optimization objective is placed inside the limit (not used for the guard verdict).
- `registration.holdout_structures`: structures not used for registration and used only for validation.
- `llm.base_url`, `llm.model`: can also be changed with the environment variables `EBRTBT_LLM_BASE_URL`, `EBRTBT_LLM_MODEL`.

## Moving to an intranet Linux server

The code does not depend on the OS (paths use `pathlib`, no GUI automation). What to do when moving:

1. Download the Linux wheels on a PC with internet access (match the Python version to the server).
   ```
   pip download -r requirements.txt -d wheels_linux --only-binary=:all: \
       --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12
   ```
2. On the server, `pip install --no-index --find-links=wheels_linux -r requirements.txt`
3. Check with `python -m unittest discover -s tests -t .`. The tests create a synthetic case in a temporary folder
   and use it, so no patient data is needed.
4. Specify the LLM server address. Any OpenAI-compatible `/v1/chat/completions` will do (LM Studio, vLLM, Ollama, etc.).
   ```
   export EBRTBT_LLM_BASE_URL=http://<server>:8000/v1
   export EBRTBT_LLM_MODEL=<model name>
   ```
5. Figures are saved even on a server without a GUI (matplotlib Agg backend).

## Plan query tools (MCP style, `agent.tools` / `--tools`)

Previously the model guessed the weights from the metrics table and figures alone; now it adjusts while **querying the key points of the plan by deterministic calculation**.
The default is off (to leave the existing text·vlm comparison conditions unchanged).

| Tool | Question it answers | Basis |
|---|---|---|
| `plan_key_points` | Where the high-dose 2 cm³ of each organ and the low-dose part of the target are, and which channels·dwells produce them | Protocol 10.6 (share of the vaginal sources) |
| `tradeoff` | How much each organ rises when D90 is raised by 1 Gy, and whether uniform scaling alone solves it | Linearity of dose |
| `weight_sensitivity` | How the guard table changes when the weights are moved one at a time | Shen et al. PMB 2019 |
| `try_adjustment` | What the guard would say if this adjustment were committed (a dry run that does not change the state) | GPT-RadPlan, Wei et al. 2025 |
| `protocol_guidance` | The planning principles and priorities of EMBRACE II | Protocol section 10.6, Table 10.1·10.2 |

- Unmet items are given in priority order (target limit → organ limit → vaginal dose aim → CTV-HR D90 aim → organ aim).
  This is the same idea as the wish-list of BiCycle (Oud 2020, Rossi 2025).
- The first four go into the prompt at every call as "도구가 미리 조회한 결과" (results queried in advance by the tools). The model sees them even if it cannot make tool calls.
  The model can call the tools directly for up to `agent.tool_rounds` (default 2) round trips per call.
- If the server or model does not accept tool calls, only the pre-queried results are given and the run proceeds, and that fact is left as a caution note.
- The research direction is unchanged: the model outputs only weights and objective doses, the dwell times are computed by the optimizer, and pass/fail is decided by the guard.
  A result shown by a tool is not a commitment.
- It applies identically to both the text and vlm methods. Results with the tools on and off are different conditions, so they are compared separately.
- `mcp_server.py` also exposes the same calculations as MCP tools (`plan_key_points`, `plan_tradeoff`, `try_weights`,
  `weight_sensitivity`, `protocol_guidance`).
- By default the reference points (RV point, Point A) are not optimization objectives and so have no weights (they are checked only by the guard). They move only through the weights of nearby organs and
  the target dose. With `agent.point_objectives: ["RV_point"]` (or `run_model_compare.py --point-objectives RV_point`)
  an OAR reference point can be added to the optimization objectives. The default is empty — adding it changes the results of all methods including the rule-based one, so
  do not mix them with earlier comparison results.
- There is no knob for directly adjusting the per-channel time ratio.
- `run_plan.py --export` reads the saved RTPLAN back and checks the dwell times (values rounded to the recorded unit), the other tags and the approval status,
  and deletes the file if they do not match (the same check as confirmation in the web UI).

## What changed on 2026-12-16

- Registration → cumulative EQD2 → adjustment → web review was run on 5 real patient datasets (2 VMAT, 3 3D-CRT, BT fx1 each).
  The first item of "Not verified" below no longer applies within this scope. DIR accuracy is still unverified.
- `llm.max_tokens` 6000 → 12000. There were calls in which a reasoning model (qwen3.8) used up the whole limit on its reasoning and returned an empty response.
  qwen3.8-27b now loads and responds in LM Studio.
- EBRT structure DVH metrics are saved in `output/<case>/ebrt_metrics.json` and reused (opening a session about 28 s → 2 s).
  Selecting a case in the web UI does not open a session.
- Guard: rejects if a metric with a limit is NaN. For required structures, all metrics with a limit must be evaluated
  (e.g. rejected if HR_CTV has only D98 and no D90).
- Web: a fraction that is being calculated or is scheduled for calculation is not verified or confirmed. Immediately before export, it checks that the dwell times of the original RTPLAN
  are the same as the values used in the calculation. An edited plan can be confirmed only after it has been verified.
- The synthetic case (SYN001) is no longer used. The tests create a synthetic case in a temporary folder and use it.

Known limitations (found in code review, not yet fixed)

- **Re-planned BT**: each fraction folder is treated as one fraction, and NumberOfFractionsPlanned of the current RTPLAN as the total number of fractions.
  If treatment is delivered several times with one plan and then re-planned, the total EQD2 may be underestimated. For such cases, always fill in
  `bt_planned_fractions` in `case.json` and check the results separately. The current data (one fx1 per case) is not affected.
- The fingerprint of the registration cache looks only at file names and sizes. If a CT was replaced with one of the same name and size, press "정합부터 다시 계산".
- `--voxel-guided` does not subtract from the budget the completed fractions that could not be mapped voxel-wise (experimental option; the final guard works correctly).
- The incoming-folder watcher judges that copying is complete from the file modification time alone. Put large folders in after the copy has finished.

## Verified (2026-12-15, Windows · Python 3.12 · synthetic phantom)

- 34 unit and integration tests pass.
  - EQD2 agrees with hand calculation (45 Gy/25 fx → 43.2 Gy (α/β 3), 44.25 Gy (α/β 10)), inverse round trip.
  - Guard boundary values: rectum 74.9 Gy passes (aim warning) / 75.0·75.1 Gy rejected, rejection when a required structure is missing.
  - On the uniform EBRT phantom, voxel accumulation = DVH summation (within 0.15 Gy). On the boost phantom the voxel side is higher.
  - Rigid registration recovers a known shift to within 3 mm. After deformable registration, bladder·rectum DSC > 0.85, folding 0%.
  - Even with a fake model that only makes proposals that give up the target, a violating plan never reaches the 'presented' state.
  - In an infeasible setting the two options are produced.
- Real model: with LM Studio `medgemma-2-26b-a4b-it`, the vlm arm (2 figures sent, structured output) and
  `run_vlm_eval.py` run to completion. About 90 seconds per call.

## Not verified

- **It has never been run on real patient data.** The synthetic phantom does not reflect metal artifacts, real organ deformation,
  or institution-specific DICOM differences (structure names, dose grid orientation, non-uniform slice spacing).
- DIR accuracy. The DSC on the synthetic phantom says nothing about the accuracy between a real EBRT CT and BT CT.
  The displacement in regions without structures (around the target) is weakly supported. It must be validated separately with holdout structures and landmarks.
- Agreement between the in-house TG-43 values and the Oncentra values was confirmed only on the one Geneva case of the earlier project.
- Running on a Linux server. qwen3.8-27b could not be tested because the model failed to load in LM Studio on this PC.
- Which of the three arms is better. The synthetic case is easy and meets the objectives in the first iteration, so no comparison is possible.
- The Point A·ICRU RV point evaluation path (the synthetic case has no dose points).
- `--voxel-guided` (per-voxel OAR upper-bound optimization) has only had its gradient verified. It is an experimental option.

## Assumptions and limitations

- LQ model, α/β = 10 (target)/3 (OAR), no correction for incomplete repair or overall treatment time.
- The remaining fractions are assumed to repeat the current plan at the same dose, and the prediction is redone at every fraction.
- A completed fraction with no metrics is treated as a repeat of the current value and is marked in the report.
- The feasibility exploration is not a rigorous proof but "not found within the search range".
- The dose slice figure is a spatial reference showing `EBRT + current plan x total number of BT fractions` (α/β 3). The numbers follow the guard table.
- EBRT dose grids are read in axial orientation only (HFS, and HFP with flipped rows and columns). BT structures also support tilted planes (brachyplan).

## Code version record (added 2026-12-17)

The project folder is a git repository. `.gitignore` tracks only code, configuration and documents, and `data/`, `output/`, `incoming/`, `outgoing/`
and `Reference/` are not uploaded. The remote is the public GitHub repository https://github.com/SangHeeAhn/EBRT-BT-Autoplanning-with-LLM.

Result files contain the code version that produced them in the `code` item (`ebrtbt/version.py`).

| Item | Meaning |
|---|---|
| `commit` | git commit (first 12 characters). null on a server without git |
| `dirty` | Whether it was run with uncommitted changes. If true, it cannot be reproduced from the commit alone |
| `source_hash` | Content hash of the `.py` sources and `config/default.json`. Available even without git |

Files that contain it: model comparison results (`output/model_compare/*.json`), plan results (`fx<k>_plan.json`, `fx<k>_<arm>.json`),
`fx<k>_overview.json`, `fx<k>_accumulation.json`, `fx<k>_vlm_eval.json`, confirmation record (`fx<k>_confirmation.json`).
The web server records the code version at the time it was started. Run comparison experiments **after committing** (`dirty: false`).
Result files from before 2026-12-17 08:02 do not have this item.

## What was changed in the brachyplan copy

An optional argument `postprocess` (deterministic post-processing of the optimization solution) was added to `run_agent()` in `brachyplan/agent/loop.py`.
With the default None, the behavior is the same as the original. `parse_json_loose()` in `brachyplan/agent/lm_client.py` was
changed to raise `LMStudioError` when the model outputs JSON that is not an object (array·string). The other files are unchanged from the original.

## Summary for clinical judgment (right side of the review screen)

- One-line verdict: pass·warning·reject, HR-CTV D90, and the organ with the least margin to its limit.
- Margin bars: for each metric, the aim (thin line), the limit (thick line) and the remaining Gy. Which organ reaches its limit first when all dwell times are
  increased by the same ratio, and the increase in organ dose per +1 Gy of D90.
- Dose that can be given in this fraction: the per-fraction physical dose back-calculated from the total EQD2 aim·limit, and the value of this plan.
- Per-catheter time, ratio, change and TRAK.
- Comparison with voxel accumulation: the verdict is by DVH summation and voxel accumulation is a reference value. Differences of 3 Gy or more are highlighted.
- Reported metrics: per-fraction dose and total EQD2 of D50, D98, D0.1cm³ and D2cm³.
- Plan interval: the number of days from the EBRT plan date to the BT plan date. These are not the actual treatment start and end dates.
- "조정 전후 차이" (difference before/after adjustment) in the dose list: adjusted plan − initial plan (physical dose of 1 fx). Red is where it increased, blue is where it decreased.

## Safety mechanisms for dwell time changes

- Change safety check (`ebrtbt/safety.py`; the criteria are in the `safety` section of the config): change in total time (caution ±20 %, block ±50 %),
  change in per-catheter time, positions that changed by a factor of 3 or more (or to 1/3 or less), the longest dwell (caution at 2 times the maximum of the initial plan, block at 4 times),
  positions newly turned on or off, empty catheters, and very short dwells. If it is "기준 초과" (criteria exceeded), a reason must be entered when confirming.
  The criteria values are provisional defaults, so change them to match institutional criteria.
- Check before confirmation: the total time to be saved, the number of changed positions and the maximum increase/decrease are shown, and confirmation requires ticking the acknowledgement.
- Re-check of the saved file: the exported RTPLAN is read back to see (1) whether the dwell times are the same as the confirmed values,
  (2) whether the items other than times and identifiers (positions, source strength, etc.) are the same as the original, and (3) whether it is UNAPPROVED.
  If any one differs, `.REJECTED` is appended to the file name and it is not exported. The result and the SHA-256 are kept in the confirmation record.
- Manual entry / cross-check table: for each catheter it shows the position (mm), initial time, final time, change and the value read back from the file.
  It can be printed (including check boxes) and saved as CSV. It is used for cross-checking after importing into the TPS or entering by hand.

## Plan work sheet

The "계획 작업표" (Plan work sheet) button in the review screen. It shows side by side, for the initial, adjusted and edited plans: the prescription, the 1 fx dose summary (target Volume·D98·D90·D50, OAR Volume·D5cc·D2cc·D1cc·D0.1cc),
the EQD2 including EBRT with the EMBRACE aim·limit, and the Point A and reference point doses.
Below aim is a yellow cell, a limit violation is a red cell. The values are recomputed with the same TG-43 calculation each time it is opened. It can be printed.
