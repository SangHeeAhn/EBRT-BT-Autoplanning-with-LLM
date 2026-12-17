# EBRT + BT 누적 EQD2 기반 BT 계획 조정 (연구용)

프로젝트 설명·실행 방법은 `README.md`, 데이터 구조는 `data/README.md`를 본다.

## 환자 데이터
- `data/`, `output/`, `incoming/`, `outgoing/`의 내용은 환자 데이터다. 외부 서비스로 보내지 않는다.
- 환자 이름·ID를 출력하지 않는다. 합성 케이스(SYN001)는 더 이상 쓰지 않는다.
- Python은 conda 환경 `C:/Users/rodlm/.conda/envs/brachy/python.exe`를 쓴다.

## 웹 화면
- 소스는 `frontend/`(React + Tailwind + shadcn/ui), 빌드 결과는 `webapp_dist/`.
  `app_server.py`는 `webapp_dist/`가 있으면 그것을, 없으면 의존성 없는 `webapp/`을 서빙한다.
- 고친 뒤 `cd frontend && npm run build`. Python 쪽을 고쳤으면 서버도 다시 띄운다.
- 프로젝트 루트 `.gitignore`가 모든 파일을 기본 제외하므로 Tailwind가 소스를 못 찾는다.
  `frontend/src/index.css`의 `@source` 줄을 지우지 않는다.

## UI 디자인 규칙
- 레퍼런스: Claude.ai, Linear, Vercel 대시보드 스타일 (미니멀, 중립톤)
- 스택: React + Tailwind + shadcn/ui, 아이콘은 lucide-react
- 색: zinc/neutral 회색 + 강조색 1개(파랑, `--primary`)만. 그라데이션·보라색·네온 금지
- 폰트: Pretendard(한글) / 숫자는 tabular-nums
- 레이아웃: 좌측 사이드바(케이스·fraction) / 중앙(선량분포·DVH) / 우측 패널(EQD2 합산·EMBRACE 검증, dwell time, 확정)
- 카드: 1px 테두리, rounded-xl, 그림자 최소, 넉넉한 여백 (`.panel`)
- 글자와 패널 너비는 화면 폭에 비례한다 (`html { font-size: clamp(...) }`, 패널 너비는 `clamp(rem, vw, rem)`)
- 라이트/다크 모드 모두 지원
- 예외: 선량 컬러워시와 등선량선 색은 TPS 관례 유지, EMBRACE limit 위반은 눈에 띄게 (붉은 배지·붉은 칸)
- 오프라인 환경: CDN 사용 금지, 모든 폰트·라이브러리는 npm 번들
- UI를 고친 뒤에는 화면을 캡처해 확인하고 어색한 부분을 고친다. 캡처에 환자 이름·ID가 보이지 않게 한다
