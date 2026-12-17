# How to run and access addresses

See `README.md` for a detailed description and `data/README.md` for the data folder structure.
Run all commands from the project folder (`EBRT+BT_Autoplanning_with_LLM`).

## Preparation

- Python: conda environment `brachy`
  ```
  conda activate brachy
  ```
  When using it without activating the environment, write `C:/Users/rodlm/.conda/envs/brachy/python.exe` instead of `python`.
- LLM: in LM Studio, Developer tab → Start Server (port 1234). Models are loaded automatically when requested.
  ```
  python run_model_compare.py --list        # check the models on the server
  ```

## Web UI

| Purpose | Command | Access address |
|---|---|---|
| From this PC only | `python app_server.py --token <TOKEN>` | http://127.0.0.1:8770/?token=<TOKEN> |
| From other PCs on the intranet | `python app_server.py --host 0.0.0.0 --token <TOKEN>` | `http://<IP of this PC>:8770/?token=<TOKEN>` |

- If `--token` is omitted, a new token is issued on every run. In that case use the "접속 주소" (access address) shown in the console window.
- The token may be changed to any value you like. It can also be specified with the environment variable `EBRTBT_WEB_TOKEN`.
- To change the port, `--port <number>`.
- To stop, press Ctrl+C in the console window. If the PC is restarted, the server must be started again.
- There is no TLS, so use it only on a trusted intranet.

Frequently used options

| Option | Meaning |
|---|---|
| `--arm rule\|text\|vlm` | dwell time adjustment method (default vlm) |
| `--no-auto-plan` | Do not start the LLM adjustment automatically |
| `--no-watch` | Turn off watching of the `incoming/` folder |
| `--no-browser` | Do not open the browser automatically |
| `--config <file>` | Configuration to use instead of `config/default.json` |

Upload DICOM in the UI or put it in the `incoming/` folder. Confirmed RTPLANs are saved in `outgoing/`.

## After changing the web UI

```
cd frontend
npm run build
```
If the Python side was changed, restart the server as well.

## Console runs

```
# sort a mixed DICOM folder and run registration → cumulative EQD2 → dwell time adjustment in one go
python run_case.py --source <DICOM folder> --arm vlm --model medgemma-2-26b-a4b-it
python run_case.py --case data/<case> --skip-plan            # up to the EQD2 analysis only

# step by step
python run_accumulate.py --case data/<case> --fraction 1 --figures       # cumulative EQD2
python run_plan.py --case data/<case> --fraction 1 --arm rule            # rule-based adjustment
python run_plan.py --case data/<case> --fraction 1 --arm vlm --model <model> --export
python run_vlm_eval.py --case data/<case> --fraction 1 --model <model>    # VLM evaluation
python -m ebrtbt.tps_check data/<case> 1                                 # TPS dose check (TG-43)
```

Results accumulate in `output/<case>/`.

## LLM model comparison

```
python run_model_compare.py --list
python run_model_compare.py --models <modelA> <modelB> [--arm vlm|text|both] [--repeat 3]
python run_model_compare.py --models <modelA> <modelB> --pick 2 3 4      # only the selected case numbers
```

- The rule-based method (no LLM) runs alongside as the baseline.
- Results are saved in `output/model_compare/` (`latest.json`, and `partial.json` while in progress).
- It can also be started and viewed from "모델 비교" (Model comparison) on the left of the web UI.
- Viewing as charts: the results are made into a single HTML page (no internet needed). Open the generated `output/model_compare/report.html` in a browser.
  ```
  python tools/plot_model_compare.py                                        # latest.json
  python tools/plot_model_compare.py A.json B.json --titles "text" "vlm"    # several results on one page
  ```
- Frequently used options: `--no-think` (request to turn reasoning off), `--max-tokens N`, `--vary` (temperature 0.5 from the 3rd repeat),
  `--load-context model=N` (load that model with context length N before the calls).
- `--tools`: turns on the plan query tools (MCP style). The plan's key points, target–organ trade-off and weight sensitivity are
  queried in advance for the model, and the model can call tools such as `try_adjustment` (dry run of an adjustment).
  In the web UI, turn it on with the "계획 조회 도구" (Plan query tools) checkbox in the top bar. `run_plan.py --tools` is the same.
  ```
  python run_model_compare.py --arm vlm --tools --pick 2 3 4
  ```
- `--point-objectives RV_point`: adds the RV point to the optimization objectives (by default it is checked only by the guard). The rule-based results change too.
- To use the same tools separately from an MCP client (LM Studio, Claude Code, etc.), `python mcp_server.py` (stdio).
- When adjusting with the vlm method in the web UI, the figures sent to the model can be seen in "모델이 본 영상" (Images the model saw) under "LLM 조정 결과" (LLM adjustment result), and,
  if the tools were on, what the model checked can be seen in "모델이 부른 도구" (Tools the model called).
- `qwen/qwen4-35b-a3b` fails to load on the LLM server with the default settings (HTTP 400, not enough memory for the context buffer).
  Load it in advance with a reduced context length before the comparison. It must be loaded again if the LLM server is rebooted.
  ```
  lms load qwen/qwen4-35b-a3b -y --context-length 32768
  ```
  When other models are compared together, qwen4 may be reloaded with the default settings as the models are swapped. It is more reliable to save
  32768 as the default context length of this model in LM Studio.

## Tests

```
python -m unittest discover -s tests -t .
```

## Changing the LLM server address

```
set EBRTBT_LLM_BASE_URL=http://<server>:1234/v1
set EBRTBT_LLM_MODEL=<model name>
```
In PowerShell, `$env:EBRTBT_LLM_BASE_URL = "http://<server>:1234/v1"`.
