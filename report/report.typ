#import "template.typ": *

#show: setup.with(
  title: "스마트폰 영상으로 만드는 파노라마: 단계별 선택의 비교",
  author: "이름",
  byline: [컴퓨터비전 텀 프로젝트 (2026-2) · 이름 / 학번 · #link("https://github.com/<user>/<repo>")[GitHub]],
)

// 쪽수 예산 (총 10쪽): 1장 0.5 · 2장 1 · 3장 5.5 · 4장 1.5 · 5장 0.5 · 6장 0.5 · 참고문헌 0.3
// 숫자는 모두 report/generated/data.json(= results/*/stats.json)에서 가져온다. 본문에 숫자를 직접 쓰지 않는다.

= 촬영 설정

#let cap = data.capture
#let row(label, f) = (label, ..("set1", "set2").map(s => if cap.at(s) == none { [–] } else { [#f(cap.at(s))] }))

#figure(caption: [촬영 조건과 `extract_frames.py`의 점검 결과(`summary.json`).], kind: table, table(
  columns: 3, align: (left, right, right),
  table.header([*항목*], [*Set 1 (회전)*], [*Set 2 (옆으로 걷기)*]),
  ..row("해상도 / fps", s => [#s.resolution.at(0)×#s.resolution.at(1) / #s.fps]),
  ..row("전체 프레임 (길이)", s => [#s.frames (#calc.round(s.frames / s.fps, digits: 1) s)]),
  ..row("회전 범위 추정", s => if s.sweep_deg_estimate == none [–] else [#s.sweep_deg_estimate°]),
  ..row("패닝 속도 중앙값 / 상위 10%", s => if s.pan_speed_deg_per_s == none [–] else [
    #s.pan_speed_deg_per_s.median / #s.pan_speed_deg_per_s.p90 °/s]),
  ..row("선명한 프레임", s => [#s.sharp_frames / #s.frames]),
  ..row("선택 방식 → 사용 프레임 수", s => [#s.selection.mode → #s.saved.len()]),
  ..row("경고", s => if s.warnings.len() == 0 [없음] else [#s.warnings.len()건]),
))

#todo[휴대폰 기종, 렌즈(1× 메인), 손떨림 보정 ON/OFF, AE/AF 잠금 방법, 가정한 수평 화각(`--hfov`), 촬영 장소와 장면 특징을 한두 문장으로. Set 2의 1 m 이내 물체가 무엇인지.]

= 파이프라인 개요

#todo[파이프라인 그림 1개 (프레임 → 검출 → 기술 → 매칭 → RANSAC → 체이닝 → 워핑 → 블렌딩). 아래 초안은 구현 후 실제 코드와 맞는지 확인하고 본인 말로 고칠 것.]

*검출.* Harris는 고정 스케일 $sigma$에서 구조 텐서 $M = G_sigma * mat(I_x^2, I_x I_y; I_x I_y, I_y^2)$의 응답 $R = det M - k (tr M)^2$을 비최대 억제한다. SIFT 검출기는 옥타브마다 $s+3$장의 가우시안 영상을 만들고, 인접한 영상의 차(DoG)에서 26-이웃 극값 가운데 $|D|$가 대비 임계값을 넘는 점을 남긴다.

*기술.* 36-bin 기울기 방향 히스토그램의 최고점을 주 방향으로 삼고, 그 방향으로 돌린 16×16 창을 4×4 셀로 나누어 셀마다 8-bin 히스토그램을 만든 뒤(128차원) 단위 길이로 정규화한다.

*매칭과 호모그래피.* 최근접 거리 $d_1$과 차근접 거리 $d_2$의 비가 $d_1 < r d_2$일 때만 대응으로 남긴다. 호모그래피는 대응점마다 두 행을 쌓은 $A h = 0$을 SVD로 풀고($h$ = 최소 특이값의 오른쪽 특이벡터), 계산 전 좌표를 중심 0, 평균 거리 $sqrt(2)$로 정규화한다(Hartley). RANSAC은 4점 표본으로 모델을 세우고 전달 오차가 $tau$ 미만인 점을 inlier로 센 뒤, 최다 inlier 집합 전체로 $H$를 다시 추정한다. 필요한 반복 수는 $N = log(1-p) slash log(1-w^4)$이다.

*체이닝, 워핑, 블렌딩.* 인접 쌍의 $H_(i -> i+1)$을 곱해 모든 프레임을 기준 프레임으로 보낸다. 캔버스의 각 화소를 $H^(-1)$로 되돌려 원본에서 쌍선형 보간으로 값을 가져오고(역방향 워핑), 겹침 영역에서는 $alpha I_1 + (1 - alpha) I_2$로 섞는다.

#panorama-figure("set1", [Set 1 최종 파노라마.])

= 비교 실험

공통 설정: 별도 언급이 없으면 메인 추출(`--every 30`), 비율 0.75, RANSAC 500회, $tau = 3$ px, 정규화 + 재추정, 역방향 쌍선형 워핑, 띠 폭 50 px, 가운데 기준 프레임. 모든 실험은 `python run.py --exp <이름>`으로 재현된다.

== E1a 검출기: Harris vs SIFT
#prediction(date: "2026-12-13")[
  + SIFT가 키포인가 많기 때문에 정답수와 정밀도가 높을것이다
  + 축소배율이 커지면 해리스에서는 정확도가 낮아지고 sift는 괜찮을 것이다
]
#exp-table("E1a", [인접 프레임과 1.5×/2×/3× 축소 사본에서의 정답 매칭 수와 정밀도.])
#exp-figure("E1a", "fig_scale.png", [축소 배율에 따른 정답 매칭 수.], width: 70%)
#let e1a = stats("E1a")
#let e1a-row(name) = if e1a == none { none } else { e1a.table.rows.find(r => r.at(0) == name) }
#let ed = if e1a == none { none } else { e1a.sift_edge_diagnostic }
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e1a != none [
*결과.* 인접 쌍에서 SIFT의 정답 수는 Harris보다 많았지만(#e1a-row("SIFT").at(2) 대 #e1a-row("Harris").at(2)), 정밀도는 더 낮았다(#fmt(e1a-row("SIFT").at(3)) 대 #fmt(e1a-row("Harris").at(3))). 예측 1은 정답 수만 맞았다. 축소 사본에서 Harris는 배율이 커질수록 단조롭게 나빠져 예측 2와 같았다. 반면 SIFT는 2×에서만 좋았고(정밀도 #fmt(e1a-row("SIFT").at(7))), 1.5×와 3×에서는 정밀도가 Harris보다도 낮아 예측 2가 빗나갔다.

*정밀도 차이: 에지 위의 점.* 같은 13쌍에서 SIFT 키포인트의 #calc.round(ed.share_edge_like_keypoints * 100)%가 Lowe의 에지 검사($r = 10$)를 통과하지 못하는 에지형 점이었다(커튼 주름, 벽과 가구의 경계). 에지 위에서는 DoG 헤시안의 고유값 하나만 커서 에지 방향으로 위치가 정해지지 않고, 에지를 따라 비슷한 디스크립터가 반복된다. 실제로 에지형 점에서 시작한 매칭의 정밀도는 #fmt(ed.edge_like.precision), 나머지는 #fmt(ed.not_edge.precision)로 Harris와 비슷했다. Harris는 $R = det M - k (tr M)^2$가 두 고유값이 모두 클 때만 크기 때문에 이런 점이 애초에 남지 않는다.

*스케일 변화: 검출기보다 디스크립터의 한계.* Harris는 창 크기가 고정이라, 이미지를 줄이면 같은 장면이 다른 크기의 창에 담겨 응답 위치와 디스크립터가 함께 달라진다. SIFT 검출기는 스케일 공간에서 점을 찾지만, 강의 버전 디스크립터 창은 옥타브 안에서 16 px로 고정이고 위치도 옥타브 격자에 맞춰진다. 2×는 원본의 한 옥타브와 격자와 창이 정확히 맞아 성능이 높지만, 1.5×와 3×($2^(1.58)$)는 옥타브 사이에 놓여 창 크기와 위치가 어긋난다. 이 결과는 E1b에서 창 크기를 $sigma$에 비례시키는 개선과 서브픽셀 보정을 넣을 동기가 된다.
]

== E1b SIFT 개선
#prediction(date: "2026-12-13")[
  + 스케일(1.5×, 3×)을 가장 많이 개선할 항목: scale_window
  + 회전(15°, 30°)을 가장 많이 개선할 항목: orientation_interp
  + clip은 효과 없을 것
]
#exp-table("E1b", [강의 버전에서 개선을 하나씩 더할 때의 정답 매칭 수와 정밀도(축소, 회전 사본). 각 행의 동기가 된 실패를 함께 적는다.])
#exp-table("E1b", [최종 버전에서 개선을 하나씩 뺄 때의 변화(ablation).], key: "ablation")
#exp-figure("E1b", "fig_ablation.png", [개선 항목별 효과.], width: 80%)
#todo[항목마다: 관찰한 실패 → 추가한 것 → 출처(예: @lowe2004 4절) → 전후 수치. 효과가 없었던 항목도 포함.]

== E2 비율 검사
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E2", [비율별 매칭 수, inlier 비율, 필요 RANSAC 반복 수.])
#exp-figure("E2", "fig_ratio.png", [비율별 매칭 시각화(초록: inlier, 빨강: outlier).])
#todo[해석.]

== E3 호모그래피 추정
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E3", [4점 모델 / 전체 inlier 재추정 × 정규화 유무에 따른 체크포인트 재투영 오차(px).])
#exp-figure("E3", "fig_reproj.png", [쌍별 재투영 오차.], width: 80%)
#todo[해석: 정규화하지 않은 $A$의 열 크기 차이와 조건수, "최선의 표본 ≠ 최선의 호모그래피".]

== E4 RANSAC 반복 수와 임계값
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E4", [반복 20/100/500 × $tau$ = 1/3/10 px: inlier 수의 평균과 분산(10회).])
#exp-figure("E4", "fig_heatmap.png", [inlier 수 평균과 분산.], width: 80%)
#todo[해석.]

== E5 워핑
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E5", [순방향/역방향 × 최근접/쌍선형: 구멍 화소 수.])
#exp-figure("E5", "fig_holes.png", [확대 영역에서의 구멍 비교.])
#todo[해석.]

== E6 블렌딩
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E6", [띠 폭별 이음새 가시성과 고스팅 지표.])
#exp-figure("E6", "fig_bands.png", [같은 영역에서 띠 폭 0, 10, 50, 200 px, 전체 겹침.])
#todo[해석: 지표의 정의도 함께.]

== E7 프레임 간격
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E7", [간격 5/15/30/60 프레임: 쌍당 inlier, 마지막 프레임 누적 오차.])
#exp-figure("E7", "fig_interval.png", [간격에 따른 inlier와 누적 오차.], width: 80%)
#todo[해석: 누적 오차 측정 방법(공통 키프레임 체크포인트)도 함께.]

== E8 기준 프레임
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E8", [첫 프레임 / 가운데 기준: 양 끝 프레임의 면적 확대율, 캔버스 크기.])
#exp-figure("E8", "fig_reference.png", [두 기준 프레임으로 만든 파노라마.])
#todo[해석.]

== E9 시차 (Set 2)
#prediction(date: none)[#todo[실행 전에 작성.]]
#exp-table("E9", [Set 2 쌍별 매칭 수, inlier 비율, 체크포인트 오차.])
#exp-figure("E9", "fig_parallax.png", [Set 2 결과와 어긋난 부분 확대.])
#todo[어디서, 어떻게 깨지는지 기술.]

= 결과 분석과 논의

== 단계별로 가장 잘 동작한 선택
#todo[단계별 최선의 선택과 그 이유. 표 하나로 요약해도 좋음.]

== 강의 예상과 다른 결과
#todo[강의가 예측하는 것과 달랐던 결과와 그 원인.]

== 강의에서 다루지 않았지만 필요했던 것
#todo[E1b 외의 추가 요소마다: 관찰한 증상 / 추가한 것 / 배운 곳 / 제거했을 때의 결과.]

== Set 2가 실패하는 이유
#todo[호모그래피는 평면 장면이거나 카메라가 광학 중심을 기준으로 순수 회전할 때만 성립한다. 어느 가정이 깨졌고, 그것이 E9 결과의 어디에 나타나는지.]

== 평면 파노라마는 충분한가
#todo[평면 투영의 한계(끝 프레임 늘어남, E8), 휴대폰 파노라마 기능과의 차이(원통/구면 투영, 세로 슬릿 합성, 자이로 등), 다음에 시도할 것.]

= 작업 로그

#for day in data.log [
  *#day.date* \
  #list(..day.items.map(i => md(i)))
]

= AI 사용 기록

#figure(caption: [생성형 AI 사용 기록(`AI_USE.md`).], kind: table, table(
  columns: (auto, auto, 1fr, 1fr, 1fr), align: left,
  table.header([*날짜*], [*도구*], [*질문*], [*유지/수정과 이유*], [*발견한 오류*]),
  ..data.ai_use.map(r => (r.date, r.tool, r.asked, r.kept, r.error).map(md)).flatten(),
))
#todo[AI 출력에서 직접 찾은 오류 최소 1건을 구체적으로(무엇이 틀렸고 어떻게 알았는지).]

#bibliography("refs.yml", title: "참고문헌", style: "ieee")
