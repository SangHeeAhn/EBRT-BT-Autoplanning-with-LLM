# EBRT + 근접치료 누적 EQD2 기반 BT 계획 조정 (연구용)

자궁경부암에서 이미 받은 EBRT 선량과 앞선 BT fraction을 함께 고려해 다음 BT fraction의
dwell time 조정안을 만든다. 설계는 `EBRT+Brachy 통합 VLM 모델 연구 가능성 검토.docx`를 따른다.

- 선량·지표·판정은 결정론적 코드가 계산한다. LLM/VLM은 최적화 가중치 조정과 근거 설명만 맡는다.
- 조정안은 EMBRACE 검증 도구(가드)를 통과해야만 의사에게 제시된다. 통과 여부는 모델이 아니라
  오케스트레이터가 dwell time에서 지표를 다시 계산해 정한다.
- **연구·2차 검증용이다. 임상 단독 사용 금지.** 내보낸 RTPLAN은 `UNAPPROVED`이며 TPS 재계산과
  독립 검증을 거쳐야 한다.

## 빠른 시작

```
pip install -r requirements.txt
python tools/make_synthetic_case.py --out data/SYN001 --boost     # 합성 팬텀 (환자 데이터 아님)
python -m unittest discover -s tests -t .                         # 241개 (Geneva 케이스가 없으면 9개 건너뜀)

python run_accumulate.py --case data/SYN001 --fraction 2 --figures     # 2단계: 누적 EQD2
python run_plan.py --case data/SYN001 --fraction 2 --arm rule          # 5단계: 규칙 기반
python run_plan.py --case data/SYN001 --fraction 2 --arm all --model medgemma-2-26b-a4b-it
python run_vlm_eval.py --case data/SYN001 --fraction 2 --model medgemma-2-26b-a4b-it   # 4단계
```

실제 데이터는 `data/README.md`의 폴더 구조대로 넣는다. 결과는 `output/<케이스>/`에 쌓인다.

## 웹 화면 (`app_server.py`)

```
python app_server.py                       # 이 PC에서만 접속 (127.0.0.1:8770)
python app_server.py --host 0.0.0.0 --token <토큰>   # 내부망의 다른 PC에서 접속
```

실행 창에 나오는 주소(토큰 포함)를 브라우저로 엽니다. 표준 라이브러리만 쓰고 외부 CDN을
참조하지 않으므로 내부망에서 그대로 동작합니다.

1. **DICOM 넣기** — 화면에서 파일·폴더를 올리거나 `incoming/` 폴더에 넣습니다. EBRT와 BT가
   섞여 있어도 태그로 분류합니다 (`ebrtbt/ingest.py`): 같은 Frame of Reference끼리 묶고,
   brachy RTPLAN이 있으면 BT fraction(계획 날짜순 fx1, fx2 …), 외부조사 RTPLAN·RTDOSE가
   있으면 EBRT. 케이스 폴더 이름은 PatientID의 해시이고, 화면 표시용 ID는 `case.json`에 둡니다.
2. **자동 처리** — 정합 → 누적 EQD2 → 초기안 검증 → dwell time 조정이 차례로 돌아갑니다.
3. **보기** — `BT · 누적 EQD2` 탭은 BT CT 위에 예측 총 EQD2(α/β 3 또는 10), 이번 fraction
   물리선량, 정합으로 옮긴 EBRT EQD2를 그립니다. `EBRT` 탭은 EBRT CT 위의 물리선량·EQD2입니다.
   초기안 / 조정안 / 편집안을 바꿔 가며 볼 수 있습니다.
4. **확정** — 조정안, 직접 고친 편집안, 초기안 유지 중 하나를 확인자 이름과 함께 확정합니다.
   확정 직전에 가드가 다시 검사하고, 거절된 계획은 사유를 적어야만 확정됩니다. 조정안·편집안을
   확정하면 **dwell time만 바꾼** RTPLAN이 `outgoing/`에 저장됩니다 (위치·카테터는 원본 그대로,
   `ApprovalStatus=UNAPPROVED`). 확정 기록은 `output/<케이스>/fxN_confirmation.json`에 남습니다.

알아둘 점

* 화면의 선량 지도는 표시용(2 mm 격자, 16비트 양자화)입니다. 판정 수치는 검증표를 따릅니다.
* 첫 최적화가 모든 목표를 충족하면 모델을 호출하지 않습니다 (화면에 표시됨).
* TLS가 없습니다. 환자 정보가 평문으로 오가므로 신뢰된 내부망에서만 쓰십시오.
* `incoming/`에 넣은 원본은 처리 후 `incoming/_processed/`로 옮겨집니다. 익명화는 하지 않습니다.
* 한 fraction 폴더에 RTPLAN·RTSTRUCT가 여러 개면 최신 것만 쓰고 나머지는 `superseded/`로 옮깁니다.

### 정합 방식

기본은 **강체(rigid)** 정합입니다. 화면 위쪽 "정합"에서 변형(deformable)을 고를 수 있고, 바꾼 뒤
케이스에서 "정합부터 다시 계산"을 눌러야 그 케이스에 반영됩니다. 변형 정합은 구조물 기반일 때
diffeomorphic demons(`registration.deformable_method`, `bspline`으로 되돌릴 수 있음)를 씁니다.
겹쳐 보는 EBRT CT는 항상 강체로 옮긴 영상이 기본이고, 변형으로 옮긴 영상은 체크박스로 봅니다
(변형 정합은 윤곽만 맞추므로 그 변위로 CT를 옮기면 영상이 일그러져 보입니다).

### 정합 평가와 수동 정합 (2026-12-17 추가)

왼쪽 메뉴의 "정합 평가". 자동 정합이 끝난 케이스를 골라 BT CT와 EBRT CT를 세 단면에서 겹쳐 본다
(섞기 · 바둑판 · 색 구분, 연부조직 · 뼈 창).

* **자동 정합 승인**: 확인자 이름과 함께 기록만 남긴다. 계산은 바뀌지 않는다.
* **수동 정합**: 영상을 끌거나 이동(mm)·회전(도) 값을 넣어 EBRT CT를 맞춘다. 저장하면 그 강체 변환으로 EBRT 선량을
  다시 옮기고 누적 EQD2부터 다시 계산한다 (기존 조정안은 지워진다). 변형 정합을 골랐더라도 수동 정합이 있으면 강체만 쓴다.
* **평가 기록 지우기**: 자동 정합으로 되돌린다.
* 자동 계산은 평가를 기다리지 않는다. 평가하지 않은 케이스는 계획 검토 화면의 요약에 "정합 미확인"으로 표시된다.
  판정(가드)은 DVH 합산 경로라 정합에 따라 달라지지 않는다.
* 기록은 `output/<케이스>/registration/fx<k>_manual.json`. 콘솔 실행과 모델 비교도 같은 기록을 따른다.
  CT 파일이 바뀌면 저장된 수동 정합은 쓰지 않는다.
* 평가 지표 (`registration.mapping_qa`): 뼈와 공통 구조물의 DSC, 평균 표면거리(MDA), HD95, 중심 거리.
  허용 수준은 AAPM TG-132(Brock 외, Med Phys 2017)의 DSC 약 0.8 이상, MDA 약 2–3 mm 이내를 표시 기준으로 썼다.
  표지점 오차(TRE)는 표지점 입력이 없어 계산하지 않는다. 지표는 3 mm 작업 격자에서 계산한다.
* 구조물 윤곽은 영상에 겹쳐 그리지 않는다 (아직 없음).

### 보조 단면과 구조물 3D (2026-12-17 추가)

* 계획 검토 화면의 영상 왼쪽 아래에 나머지 두 단면이 작은 창으로 보인다. 노란 선이 크게 보는 단면의 위치다.
  작은 창을 누르면 그 점으로 단면이 옮겨 가고, 제목을 누르면 그 단면을 크게 본다.
* "3D" 버튼: 구조물 겉면을 3D로 본다 (`frontend/src/components/app/Volume3D.tsx`, 라이브러리 없이 WebGL).
  2 mm 선량 격자의 마스크로 만들어 계단 모양이 남는다. 위치 관계 확인용이다.

### TPS 선량 검증 (TG-43)

TPS(Oncentra 등)가 계산한 BT 선량을 같은 RTPLAN으로 자체 TG-43 엔진이 다시 계산해 비교합니다
(`ebrtbt/tps_check.py`). 점 선량(dose reference), 구조물 DVH 지표(D90·D98·D2cm³), 처방의
50~300 % 범위 선량 분포를 봅니다. 화면의 "TPS 선량 검증" 카드에 나오고, 콘솔에서는

```
python -m ebrtbt.tps_check data/<케이스> [fraction]
```

허용 차이는 `config/default.json`의 `tps_check`로 바꿉니다 (기본: 점 ±2 %, DVH ±3 %, 분포 ±5 %에 95 %).
BT RTDOSE에 3D 선량 격자가 있어야 DVH·분포 비교를 합니다.

### LLM 모델 비교

같은 케이스·목표·가드에서 모델만 바꿔 조정 결과를 견줍니다 (`ebrtbt/model_compare.py`). 화면 왼쪽
"모델 비교"에서 모델을 2개 이상 골라 시작하거나, 콘솔에서

```
python run_model_compare.py --list
python run_model_compare.py --models <모델A> <모델B> [--arm vlm|text] [--repeat 3]
```

규칙 기반(LLM 없음)이 기준선으로 함께 돌아갑니다. 순위는 가드 통과율 → 통과안의 aim 충족 평균 →
limit 초과량 → limit 위반 수 → 시간 순입니다. 결과는 `output/model_compare/`에 저장됩니다.

통과 여부만으로는 모델이 푼 것인지 알 수 없으므로 다음을 함께 기록합니다 (2026-12-16 추가).

* `llm_proposals` / `fallback_proposals`: 모델이 낸 제안 수와, 모델이 실패해 규칙이 대신 낸 제안 수.
* `model_driven`: 모델 제안이 한 건 이상 반영된 통과안. 첫 최적화가 이미 목표를 충족해 모델을 부르지
  않은 실행은 통과해도 `model_driven`이 아닙니다. `model_only`: 규칙이 대신 낸 제안이 섞이지 않은 것.
* `llm`: 호출 통계 — 성공·시간 초과·빈 응답·오류 수, 토큰 한도에서 잘린 응답 수, 사고(reasoning) 토큰.
* `model_info`, `llm_settings`: 모델의 양자화·구조와 호출 설정.
* LLM 서버에 연결하지 못한 실행은 통과가 아니라 오류로 셉니다.

## 실제 데이터로 한 번에 실행 (`run_case.py`)

```
python run_case.py --source <DICOM이 든 폴더> --arm vlm --model medgemma-2-26b-a4b-it
python run_case.py --case data/<케이스> --skip-plan        # EQD2 분석까지만
```

뒤섞인 DICOM을 태그로 분류해 `data/<케이스>/`로 복사하고, 마지막 BT fraction에 대해
정합 → 누적 EQD2 → dwell time 조정 → UNAPPROVED RTPLAN 저장까지 차례로 실행합니다.
같은 케이스를 웹 화면에서 열면 저장된 정합 결과를 그대로 씁니다.

## EBRT 기법과 자세 (VMAT / 3D-CRT prone)

EBRT RTPLAN에서 기법(VMAT · IMRT · 3D-CRT)과 자세(`PatientPosition`)를 읽어 로그와 화면에
표시합니다. 3D-CRT를 엎드린 자세(HFP, belly board)로 치료하고 BT는 누운 자세로 촬영한 경우:

* DICOM 환자좌표는 환자 기준이라 영상을 180도 돌리지 않습니다. 다만 CT·RTDOSE의 행·열 방향이
  뒤집혀 저장되므로 이를 환자좌표 순서로 바로잡아 읽습니다.
* 자세가 다르면 rigid 단계를 **뼈만으로** 맞춥니다 (`registration.rigid_metric = auto`).
  몸통 밖의 테이블·belly board를 지우고, 뼈 영상의 상관계수를 쓰며, 골반 기울기를
  0, ±12, ±24도에서 시작해 가장 잘 맞는 것을 고릅니다.
* 양쪽 RTSTRUCT에 공통 구조물(방광·직장 등)이 2개 이상 있으면 그 위에 구조물 기반
  변형정합을 얹습니다. 없으면 변형정합을 하지 않고 뼈 기준 rigid만 씁니다.
* voxel 누적의 위치 불확실성을 ±5 mm로 넓히고 (`accumulation.uncertainty_sigma_mm_posture`),
  rigid 후 뼈 겹침 DSC가 0.5 미만이거나 회전이 25도를 넘으면 경고합니다.
* 판정(가드)은 자세와 무관한 DVH 합산 경로를 그대로 따릅니다. voxel 누적은 참고값입니다.

합성 케이스로 시험하려면 `python tools/make_synthetic_case.py --out data/SYNP01 --boost
--technique 3D-CRT --prone`.

## 무엇을 계산하는가

```
예측 총 EQD2 = EBRT 항 + 완료한 BT fraction EQD2 합 + 현재안 EQD2 x 남은 횟수
```

| 경로 | EBRT 항 | 쓰임 |
|---|---|---|
| (1) 균일 가정 DVH 합산 | 처방선량 (45 Gy/25 fx 등) | **가드 판정 기준** (EMBRACE 표준) |
| (2) 환자별 EBRT DVH 합산 | EBRT 계획의 구조물 D2cm3 (DIR 없음) | 참고. `ebrt.basis`를 `patient_dvh`로 바꾸면 판정 기준 |
| (3) DIR voxel 누적 | 정합으로 BT CT에 옮긴 voxel별 EQD2 | 참고. 정합 오차 ±σ mm 범위와 함께 표시 |

`run_accumulate.py`가 세 방식을 나란히 출력한다. (3)이 (2)보다 나은지가 DIR을 쓸 근거다.

## 계획 조정 흐름 (`run_plan.py`)

1. 남은 여유 계산: 총 EQD2 제약에서 EBRT와 완료 fraction을 빼고 남은 횟수로 나눠
   **이번 fraction의 물리선량 목표**로 바꾼다 (`ebrtbt/budget.py`). aim은 soft, limit은 hard.
2. 에이전트 루프: 모델이 가중치·목표선량을 조정하고, 볼록 최적화기가 dwell time을 푼다.
   CTV-HR D90이 aim 상한(95 Gy)을 넘으면 dwell time을 균일하게 줄여 aim 범위 가운데로 맞춘다.
3. 가드: limit 위반이면 거절하고 사유를 모델에 돌려준다 (`agent.max_guard_retries`회까지).
4. 끝내 통과하지 못하면 실현 가능성을 탐색한다. 모든 limit을 동시에 만족할 수 없으면
   "표적 우선"·"OAR 우선" 두 선택지를 의사에게 넘기고, 조정안은 제시하지 않는다.
5. 초기안·조정안·(나중에 채울) 의사 최종안을 한 JSON에 저장한다.

비교 실험용 arm 세 가지는 목표·최적화기·안전장치가 같다.

| arm | 조건을 정하는 주체 | 입력 |
|---|---|---|
| `rule` | 규칙 (휴리스틱) | 지표 |
| `text` | text LLM | 지표 표 + 가드 표 + 임상 맥락 |
| `vlm` | VLM | text와 **같은 문장** + 누적 선량 단면 그림 + DVH 그림 |

근거 설명에 나온 선량 숫자는 프롬프트에 준 값과 대조해 출처 없는 숫자를 센다 (`audit`).

## 폴더 구조

```
brachyplan/          기존 LLM_Based_Brachy_Therapy_Autoplanning의 엔진 사본 (TG-43, 최적화기, LM Studio 클라이언트)
ebrtbt/
  eqd2.py            LQ 변환과 역산
  config.py          설정 로딩, 제약표 해시
  ebrt.py            RTDOSE 로딩·보간, phase별 EQD2, EBRT 구조물 DVH
  mapping.py         좌표 매핑 (identity / rigid / 변위장)
  registration.py    SimpleITK rigid + B-spline, DSC·HD95·야코비 검증
  course.py          치료 경과 (EBRT 처방, 완료 fraction)
  accumulate.py      DVH 지표 합산 — 결정 경로
  voxel.py           voxel 누적 — 보조 경로, 복셀별 OAR 상한 최적화 문제
  budget.py          남은 여유 -> fraction당 목표
  guard.py           EMBRACE 검증 도구
  feasibility.py     limit 동시 충족 가능성 탐색
  case.py            케이스 폴더 읽기, 세션 구성
  render.py          선량 단면·DVH 그림
  tools.py           MCP/스크립트 공용 도구 함수
  agent/plan_tools.py  계획 조회 도구 (중요 지점, 맞교환, 가중치 민감도, 미리 돌려 보기, 프로토콜 원칙)
  agent/             planners(세 arm) · orchestrator · audit · vlm_eval
config/default.json  제약표(EMBRACE II Table 4), 기관 기준, 정합·에이전트·LLM 설정
run_accumulate.py  run_plan.py  run_vlm_eval.py  mcp_server.py
tools/make_synthetic_case.py
tests/               unittest 241개
```

## 설정

`config/default.json`을 복사해 바꾼 뒤 `--config`로 넘긴다 (바꿀 항목만 적은 부분 파일도 된다).

- `constraints`: aim·limit 값. 가드 보고서에 제약표 버전과 해시가 기록된다.
- `institution_checks`: dwell time 상한, 총 조사시간 변화 폭, HR-CTV V200 상한. 기본은 꺼져 있다(null).
- `ebrt.basis`: 가드의 EBRT 기준 (`prescription` | `patient_dvh`).
- `agent.limit_margin_gy`: 최적화 목표를 limit보다 안쪽에 두는 폭 (가드 판정에는 쓰지 않는다).
- `registration.holdout_structures`: 정합에 쓰지 않고 검증에만 쓸 구조물.
- `llm.base_url`, `llm.model`: 환경변수 `EBRTBT_LLM_BASE_URL`, `EBRTBT_LLM_MODEL`로도 바꿀 수 있다.

## 내부망 리눅스 서버로 옮기기

코드는 OS에 의존하지 않는다 (경로는 `pathlib`, GUI 자동화 없음). 옮길 때 할 일:

1. 인터넷이 되는 PC에서 리눅스용 휠을 받는다 (Python 버전은 서버에 맞춘다).
   ```
   pip download -r requirements.txt -d wheels_linux --only-binary=:all: \
       --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12
   ```
2. 서버에서 `pip install --no-index --find-links=wheels_linux -r requirements.txt`
3. `python -m unittest discover -s tests -t .` 로 확인한다. 테스트는 합성 케이스를 임시 폴더에
   만들어 쓰므로 환자 데이터가 필요 없다.
4. LLM 서버 주소를 지정한다. OpenAI 호환 `/v1/chat/completions`이면 된다 (LM Studio, vLLM, Ollama 등).
   ```
   export EBRTBT_LLM_BASE_URL=http://<서버>:8000/v1
   export EBRTBT_LLM_MODEL=<모델 이름>
   ```
5. GUI 없는 서버에서도 그림이 저장된다 (matplotlib Agg 백엔드).

## 계획 조회 도구 (MCP 형태, `agent.tools` / `--tools`)

모델이 지표 표와 그림만 보고 가중치를 추측하던 것을, 계획의 중요 지점을 **결정론적 계산으로 조회**하며
조정하게 했다. 기본값은 꺼짐이다 (기존 text·vlm 비교 조건을 그대로 두기 위해).

| 도구 | 답하는 질문 | 근거 |
|---|---|---|
| `plan_key_points` | 어느 장기의 고선량 2 cm³, 표적의 저선량부가 어디에 있고 어느 채널·dwell이 만드는가 | 프로토콜 10.6 (질 쪽 선원 비중) |
| `tradeoff` | D90을 1 Gy 올리면 각 장기가 얼마나 따라 오르는가, 균일 배율만으로 풀리는가 | 선량의 선형성 |
| `weight_sensitivity` | 가중치를 하나씩 움직이면 가드 표가 어떻게 바뀌는가 | Shen et al. PMB 2019 |
| `try_adjustment` | 이 조정안을 확정하면 가드가 무엇이라 할 것인가 (상태를 바꾸지 않는 미리 돌려 보기) | GPT-RadPlan, Wei et al. 2025 |
| `protocol_guidance` | EMBRACE II의 계획 원칙과 우선순위 | 프로토콜 10.6절, Table 10.1·10.2 |

- 미충족 항목은 우선순위 순서로 준다 (표적 limit → 장기 limit → 질 선량 aim → CTV-HR D90 aim → 장기 aim).
  BiCycle의 wish-list(Oud 2020, Rossi 2025)와 같은 생각이다.
- 앞의 네 가지는 매 호출에 "도구가 미리 조회한 결과"로 프롬프트에 들어간다. 모델이 도구 호출을 못 해도 본다.
  모델은 호출 한 번에 `agent.tool_rounds`(기본 2) 왕복까지 도구를 직접 부를 수 있다.
- 서버·모델이 도구 호출을 받지 않으면 미리 조회한 결과만 주고 진행하며, 그 사실을 주의 문구로 남긴다.
- 연구 방향은 그대로다: 모델은 가중치·목표선량만 내고, dwell time은 최적화기가 계산하며, 통과 여부는 가드가 정한다.
  도구가 보여 준 결과는 확정이 아니다.
- text·vlm 두 방식에 똑같이 적용된다. 도구를 켠 결과와 끈 결과는 조건이 다르므로 따로 비교한다.
- 같은 계산을 `mcp_server.py`가 MCP 도구(`plan_key_points`, `plan_tradeoff`, `try_weights`,
  `weight_sensitivity`, `protocol_guidance`)로도 내놓는다.
- 기준점(RV point, Point A)은 기본으로는 최적화 목표가 아니라 가중치가 없다 (가드에서만 검사). 가까운 장기 가중치와
  표적 선량으로만 움직인다. `agent.point_objectives: ["RV_point"]`(또는 `run_model_compare.py --point-objectives RV_point`)로
  OAR 기준점을 최적화 목표에 넣을 수 있다. 기본은 비어 있다 — 넣으면 규칙 기반을 포함한 모든 방식의 결과가 달라지므로
  그전의 비교 결과와 섞지 않는다.
- 채널별 시간 비율을 직접 조정하는 손잡이는 없다.
- `run_plan.py --export`는 저장한 RTPLAN을 다시 읽어 dwell time(기록 단위로 반올림한 값), 그 밖의 태그, 승인 상태를
  확인하고, 어긋나면 파일을 지운다 (웹 화면의 확정과 같은 검사).

## 2026-12-16에 바뀐 것

- 실제 환자 데이터 5건(VMAT 2, 3D-CRT 3, 각 BT fx1)으로 정합 → 누적 EQD2 → 조정 → 웹 검토까지 돌렸다.
  아래 "검증하지 않은 것"의 첫 항목은 이 범위에서는 더 이상 해당하지 않는다. DIR 정확도는 여전히 미검증이다.
- `llm.max_tokens` 6000 → 12000. reasoning 모델(qwen3.8)이 사고 과정에 한도를 다 써 빈 응답을 내는 호출이 있었다.
  qwen3.8-27b는 이제 LM Studio에서 로드·응답한다.
- EBRT 구조물 DVH 지표를 `output/<케이스>/ebrt_metrics.json`에 저장해 재사용한다 (세션 열기 약 28 s → 2 s).
  웹 화면에서 케이스를 고를 때 세션을 열지 않는다.
- 가드: limit이 걸린 지표가 NaN이면 거절한다. 필수 구조물은 limit이 걸린 지표가 모두 평가돼야 한다
  (예: HR_CTV에 D98만 있고 D90이 없으면 거절).
- 웹: 계산 중이거나 계산이 예약된 fraction은 검증·확정하지 않는다. 내보내기 직전에 원본 RTPLAN의 dwell time이
  계산에 쓴 값과 같은지 확인한다. 편집안은 검증한 뒤에만 확정할 수 있다.
- 합성 케이스(SYN001)는 더 이상 쓰지 않는다. 테스트는 임시 폴더에 합성 케이스를 만들어 쓴다.

알려진 한계 (코드 점검에서 확인, 아직 고치지 않음)

- **재계획한 BT**: fraction 폴더 하나를 1회로, 현재 RTPLAN의 NumberOfFractionsPlanned를 전체 횟수로 본다.
  한 계획으로 여러 번 치료한 뒤 재계획하면 총 EQD2가 과소평가될 수 있다. 그런 케이스는 `case.json`의
  `bt_planned_fractions`를 반드시 적고 결과를 따로 확인한다. 지금 데이터(케이스마다 fx1 하나)는 해당하지 않는다.
- 정합 캐시의 지문은 파일 이름·크기만 본다. 같은 이름·크기로 CT를 바꿔 넣었으면 "정합부터 다시 계산"을 누른다.
- `--voxel-guided`는 voxel로 옮기지 못한 완료 fraction을 예산에서 빼지 않는다 (실험 옵션, 최종 가드는 정상 동작).
- 수신 폴더 감시는 파일 수정 시각만으로 복사 완료를 판단한다. 큰 폴더는 복사가 끝난 뒤 넣는다.

## 검증한 것 (2026-12-15, Windows · Python 3.12 · 합성 팬텀)

- 단위·통합 테스트 34개 통과.
  - EQD2 손계산 일치 (45 Gy/25 fx → 43.2 Gy(α/β 3), 44.25 Gy(α/β 10)), 역산 왕복.
  - 가드 경계값: rectum 74.9 Gy 통과(aim 경고) / 75.0·75.1 Gy 거절, 필수 구조물 누락 시 거절.
  - 균일 EBRT 팬텀에서 voxel 누적 = DVH 합산 (0.15 Gy 이내). boost 팬텀에서는 voxel 쪽이 높다.
  - rigid 정합이 알려진 이동량을 3 mm 이내로 복원. 변형정합 후 방광·직장 DSC > 0.85, 접힘 0%.
  - 표적을 포기하는 제안만 하는 가짜 모델로도 위반안이 '제시' 상태가 되지 않는다.
  - 실현 불가 설정에서 두 선택지가 만들어진다.
- 실제 모델: LM Studio `medgemma-2-26b-a4b-it`로 vlm arm(그림 2장 전송, structured output)과
  `run_vlm_eval.py`가 끝까지 동작. 호출당 약 90초.

## 검증하지 않은 것

- **실제 환자 데이터로는 한 번도 돌리지 않았다.** 합성 팬텀은 금속 아티팩트, 실제 장기 변형,
  기관별 DICOM 차이(구조물 이름, 선량 격자 방향, 비균일 슬라이스 간격)를 반영하지 않는다.
- DIR 정확도. 합성 팬텀의 DSC는 실제 EBRT CT–BT CT 사이 정확도를 말해 주지 않는다.
  구조물이 없는 영역(표적 주변)의 변위는 근거가 약하다. holdout 구조물과 landmark로 따로 검증해야 한다.
- 자체 TG-43 값과 Oncentra 값의 일치는 기존 프로젝트의 Geneva 케이스 1건에서만 확인됐다.
- 리눅스 서버에서의 실행. qwen3.8-27b는 이 PC의 LM Studio에서 모델 로드가 실패해 시험하지 못했다.
- 세 arm의 우열. 합성 케이스는 쉬워서 첫 반복에 목표를 충족하므로 비교가 되지 않는다.
- Point A·ICRU RV point 평가 경로 (합성 케이스에 dose point가 없다).
- `--voxel-guided`(복셀별 OAR 상한 최적화)는 gradient 검증만 했다. 실험적 옵션이다.

## 가정과 한계

- LQ 모델, α/β = 10(표적)/3(OAR), 불완전 회복·전체 치료기간 보정 없음.
- 남은 fraction은 현재안이 같은 선량으로 반복된다고 가정하고, 매 fraction마다 다시 예측한다.
- 지표가 없는 완료 fraction은 이번 값이 반복된 것으로 보고 보고서에 표시한다.
- 실현 가능성 탐색은 엄밀한 증명이 아니라 "탐색 범위 안에서 찾지 못함"이다.
- 선량 단면 그림은 `EBRT + 현재안 x 전체 BT 횟수`(α/β 3)를 보여 주는 공간 참고용이다. 수치는 가드 표를 따른다.
- EBRT 선량 격자는 축방향만 읽는다 (HFS, 그리고 행·열이 뒤집힌 HFP). BT 구조물은 기울어진 평면도 지원한다 (brachyplan).

## 코드 버전 기록 (2026-12-17 추가)

프로젝트 폴더는 git 저장소다. `.gitignore`가 코드·설정·문서만 추적하고 `data/`, `output/`, `incoming/`, `outgoing/`,
`Reference/`는 올리지 않는다. 원격 저장소는 없다.

결과 파일에는 그 결과를 만든 코드 버전이 `code` 항목으로 들어간다 (`ebrtbt/version.py`).

| 항목 | 뜻 |
|---|---|
| `commit` | git 커밋 (앞 12자리). git이 없는 서버에서는 null |
| `dirty` | 커밋하지 않은 변경이 있는 채로 실행했는가. true면 커밋만으로는 재현할 수 없다 |
| `source_hash` | `.py` 소스와 `config/default.json`의 내용 해시. git이 없어도 나온다 |

들어가는 파일: 모델 비교 결과(`output/model_compare/*.json`), 계획 결과(`fx<k>_plan.json`, `fx<k>_<arm>.json`),
`fx<k>_overview.json`, `fx<k>_accumulation.json`, `fx<k>_vlm_eval.json`, 확정 기록(`fx<k>_confirmation.json`).
웹 서버는 띄울 때의 코드 버전을 적는다. 비교 실험은 **커밋한 뒤** (`dirty: false`) 돌린다.
2026-12-17 08:02 이전의 결과 파일에는 이 항목이 없다.

## brachyplan 사본에서 바꾼 것

`brachyplan/agent/loop.py`의 `run_agent()`에 선택 인자 `postprocess`(최적화 해의 결정론적 후처리)를
추가했다. 기본값 None에서는 원본과 동작이 같다. `brachyplan/agent/lm_client.py`의 `parse_json_loose()`는
모델이 객체가 아닌 JSON(배열·문자열)을 내면 `LMStudioError`를 던지도록 바꿨다. 그 밖의 파일은 원본 그대로다.

## 임상 판단용 요약 (검토 화면 오른쪽)

- 판정 한 줄: 통과·경고·거절, HR-CTV D90, limit까지 여유가 가장 적은 장기.
- 여유 막대: 지표마다 aim(가는 선)·limit(굵은 선)과 남은 Gy. 전체 dwell time을 같은 비율로
  늘릴 때 어느 장기가 먼저 limit에 닿는지와 D90 +1 Gy당 장기 선량 증가.
- 이번 회차에 줄 수 있는 선량: 총 EQD2 aim·limit에서 역산한 회당 물리선량과 이번 계획의 값.
- 카테터별 시간·비율·변화·TRAK.
- voxel 누적과 비교: 판정은 DVH 합산이고 voxel 누적은 참고값이다. 3 Gy 이상 차이는 강조한다.
- 보고 지표: D50, D98, D0.1cm³, D2cm³의 회당 선량과 총 EQD2.
- 계획 간격: EBRT 계획일부터 BT 계획일까지의 날수. 실제 치료 시작·종료일이 아니다.
- 선량 목록의 "조정 전후 차이": 조정안 − 초기안(1 fx 물리선량). 붉은색은 늘어난 곳, 푸른색은 줄어든 곳.

## Dwell time 변경의 안전 장치

- 변경 안전 점검 (`ebrtbt/safety.py`, 기준은 설정의 `safety` 절): 총 시간 변화(주의 ±20 %, 차단 ±50 %),
  카테터별 시간 변화, 한 위치가 3배 이상(또는 1/3 이하)으로 바뀐 곳, 가장 긴 dwell(초기안 최댓값의 2배 주의, 4배 차단),
  새로 켜지거나 꺼진 위치, 빈 카테터, 아주 짧은 dwell. "기준 초과"이면 확정할 때 사유를 적어야 한다.
  기준값은 임시 기본값이므로 기관 기준에 맞춰 바꾼다.
- 확정 전 확인: 저장될 총 시간·바뀐 위치 수·최대 증감을 보여 주고, 확인 표시를 해야 확정된다.
- 저장 파일 재확인: 내보낸 RTPLAN을 다시 읽어 (1) dwell time이 확정한 값과 같은지,
  (2) 시간·식별자 외의 항목(위치, 선원 세기 등)이 원본과 같은지, (3) UNAPPROVED인지 본다.
  하나라도 다르면 파일 이름에 `.REJECTED`를 붙이고 내보내지 않는다. 결과와 SHA-256은 확정 기록에 남는다.
- 수동 입력·대조표: 카테터별로 위치(mm), 초기 시간, 최종 시간, 변화, 파일에서 다시 읽은 값을 보여 준다.
  인쇄(확인 칸 포함)와 CSV 저장이 된다. TPS에 불러오거나 손으로 입력한 뒤 대조하는 데 쓴다.

## 계획 작업표 (work sheet)

검토 화면의 "계획 작업표" 단추. 처방, 1 fx 선량 요약(표적 Volume·D98·D90·D50, OAR Volume·D5cc·D2cc·D1cc·D0.1cc),
EBRT를 포함한 EQD2와 EMBRACE aim·limit, Point A와 기준점 선량을 초기안·조정안·편집안으로 나란히 보여 준다.
aim 미달은 노란 칸, limit 위반은 붉은 칸. 값은 열 때마다 같은 TG-43 계산으로 다시 구한다. 인쇄할 수 있다.
