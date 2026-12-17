# 데이터 넣는 방법

케이스 하나가 폴더 하나입니다. 폴더 이름이 케이스 ID가 됩니다.

```
data/
  P001/
    case.json            (선택) 아래 참조
    ebrt/                EBRT 계획 CT + RTSTRUCT + RTPLAN + RTDOSE   (하위 폴더 허용)
    bt/
      fx1/               BT 1회차: CT + RTSTRUCT + RTPLAN            (*.dcm, 폴더 바로 아래)
      fx2/
      ...
```

## 필요한 파일

| 폴더 | 파일 | 필수 | 용도 |
|---|---|---|---|
| `bt/fxN/` | RTPLAN (brachy, dwell 위치 포함) | 필수 | TG-43 선량 계산, 초기 dwell time |
| `bt/fxN/` | RTSTRUCT | 필수 | HR-CTV, 방광, 직장 등 DVH |
| `bt/fxN/` | CT | DIR에 필요 | EBRT CT와 정합 |
| `ebrt/` | RTDOSE (3D 선량 격자, PLAN 합산본) | voxel 누적·환자별 DVH에 필요 | EBRT 선량 |
| `ebrt/` | RTPLAN | 권장 | 분할수 읽기 (없으면 case.json 값 사용) |
| `ebrt/` | RTSTRUCT | 권장 | 환자별 EBRT DVH 합산, contour 기반 정합 |
| `ebrt/` | CT | DIR에 필요 | BT CT와 정합 |

`ebrt/` 폴더가 아예 없어도 동작합니다. 그때는 처방 균일 가정(EMBRACE 표준)만 씁니다.

- BT RTDOSE는 필요 없습니다. 선량은 RTPLAN에서 TG-43으로 직접 계산합니다.
- 이번에 계획할 fraction은 `--fraction N`으로 지정합니다. N보다 앞 번호 폴더는
  "이미 조사한 fraction"으로 보고, 그 RTPLAN의 dwell time을 실제 조사된 값으로 취급합니다.
- 순차 boost처럼 EBRT 계획이 여러 개면 RTPLAN과 RTDOSE를 모두 넣으면 됩니다.
  RTDOSE가 참조하는 RTPLAN의 분할수로 phase별 EQD2를 계산해 더합니다.

## 구조물 이름

아래 표준 이름으로 자동 매핑됩니다 (대소문자·공백·밑줄 무시).

| 표준 이름 | 인식하는 예 |
|---|---|
| `HR_CTV` | HR-CTV, CTV_HR, HRCTV, CTV-T HR |
| `IR_CTV` | IR-CTV, CTV_IR |
| `GTV` | GTV, GTVres, GTV-T |
| `Bladder` / `Rectum` / `Sigmoid` / `Bowel` | Bladder, Rectum, Sigmoid colon, Bowel bag, Small bowel … |

기관에서 다른 이름을 쓰면 `config/default.json`의 `roi_aliases`에 추가하십시오
(키는 영숫자만 소문자로: `"ctvhr1": "HR_CTV"`). 가드는 `HR_CTV`, `Bladder`, `Rectum`이
없으면 "검증 불가"로 거절합니다.

Point A, ICRU recto-vaginal point는 RTPLAN/RTDOSE에 dose point로 들어 있으면
`point_aliases`의 이름과 맞춰 읽습니다. 없으면 `not_evaluated`로 표시됩니다.

## case.json (선택)

```json
{
  "bt_planned_fractions": 5,
  "ebrt": {"dose_gy": 45.0, "fractions": 25},
  "clinical_context": "FIGO IIB, 초기 종양 5 cm ... (text LLM·VLM에 전달되는 자유 텍스트)"
}
```

- `ebrt`는 **균일 가정에 쓰는 골반 처방**입니다. SIB나 림프절 boost의 높은 처방을
  넣지 마십시오. 그 부분은 RTDOSE에서 voxel별로 반영됩니다.
- 생략하면 `config/default.json`의 기본값(45 Gy/25 fx, BT 5 fx)을 씁니다.

## 익명화

이 폴더에 넣기 전에 식별 정보(이름, 등록번호, 생년월일, 기관명, 날짜)를 제거하십시오.
`clinical_context`와 폴더 이름에도 등록번호를 쓰지 마십시오. `data/`와 `output/`은
`.gitignore`로 저장소에서 제외되어 있습니다.

## 합성 케이스

환자 데이터 없이 시험하려면:

```
python tools/make_synthetic_case.py --out data/SYN001 --boost
```
