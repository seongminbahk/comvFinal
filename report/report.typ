#import "template.typ": *

#show: setup.with(
  title: "스마트폰 영상으로 만드는 파노라마: 단계별 선택의 비교",
  author: "박성민",
  byline: [컴퓨터비전 텀 프로젝트 (2026-2) · 박성민 (12224071) · #link("https://github.com/seongminbahk/comvFinal")[github.com/seongminbahk/comvFinal]],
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

iPhone 13 mini의 1× 메인 렌즈로 가로 방향 4K 30 fps 영상을 찍었다. 손떨림 보정은 기본 보정만 켜 두었고(향상된 보정은 끔), 촬영 전 화면을 길게 눌러 AE/AF를 잠가 프레임 사이 노출과 초점이 바뀌지 않게 했다. 프레임 점검에 쓴 수평 화각은 70°로 가정했다(`--hfov`). 장면은 방 벽면이다. Set 1은 제자리에서 몸을 돌려 찍었고, Set 2는 약 1 m를 옆으로 걸으며 찍었으며 카메라 1 m 안에 의자를 두었다.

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
#exp-figure("E1a", "fig_scale.png", [축소 배율에 따른 정답 매칭 수.], width: 60%)
#let e1a = stats("E1a")
#let e1a-row(name) = if e1a == none { none } else { e1a.table.rows.find(r => r.at(0) == name) }
#let ed = if e1a == none { none } else { e1a.sift_edge_diagnostic }
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e1a != none [
*결과.* 인접 쌍에서 SIFT의 정답 수는 Harris보다 많았지만(#(e1a-row("SIFT").at(2)) 대 #(e1a-row("Harris").at(2))), 정밀도는 더 낮았다(#(fmt(e1a-row("SIFT").at(3))) 대 #(fmt(e1a-row("Harris").at(3)))). 예측 1은 정답 수만 맞았다. 축소 사본에서 Harris는 배율이 커질수록 단조롭게 나빠져 예측 2와 같았다. 반면 SIFT는 2×에서만 좋았고(정밀도 #(fmt(e1a-row("SIFT").at(7)))), 1.5×와 3×에서는 정밀도가 Harris보다도 낮아 예측 2가 빗나갔다.

*정밀도 차이: 에지 위의 점.* 같은 13쌍에서 SIFT 키포인트의 #calc.round(ed.share_edge_like_keypoints * 100)%가 Lowe의 에지 검사($r = 10$)를 통과하지 못하는 에지형 점이었다(커튼 주름, 벽과 가구의 경계). 에지 위에서는 DoG 헤시안의 고유값 하나만 커서 에지 방향으로 위치가 정해지지 않고, 에지를 따라 비슷한 디스크립터가 반복된다. 실제로 에지형 점에서 시작한 매칭의 정밀도는 #(fmt(ed.edge_like.precision)), 나머지는 #(fmt(ed.not_edge.precision))로 Harris와 비슷했다. Harris는 $R = det M - k (tr M)^2$가 두 고유값이 모두 클 때만 크기 때문에 이런 점이 애초에 남지 않는다.

*스케일 변화: 검출기보다 디스크립터의 한계.* Harris는 창 크기가 고정이라, 이미지를 줄이면 같은 장면이 다른 크기의 창에 담겨 응답 위치와 디스크립터가 함께 달라진다. SIFT 검출기는 스케일 공간에서 점을 찾지만, 강의 버전 디스크립터 창은 옥타브 안에서 16 px로 고정이고 위치도 옥타브 격자에 맞춰진다. 2×는 원본의 한 옥타브와 격자와 창이 정확히 맞아 성능이 높지만, 1.5×와 3×($2^(1.58)$)는 옥타브 사이에 놓여 창 크기와 위치가 어긋난다. 이 결과는 E1b에서 창 크기를 $sigma$에 비례시키는 개선과 서브픽셀 보정을 넣을 동기가 된다.
]

== E1b SIFT 개선
#prediction(date: "2026-12-13")[
  + 스케일(1.5×, 3×)을 가장 많이 개선할 항목: scale_window
  + 회전(15°, 30°)을 가장 많이 개선할 항목: orientation_interp
  + clip은 효과 없을 것
]
#exp-table("E1b", [강의 버전에서 개선을 하나씩 더할 때 사본별 정답 수/정밀도, 합계와 평균, 실제 인접 쌍 정밀도. 채택 규칙: 정답 합이 늘고 정밀도 평균이 0.02 넘게 떨어지지 않을 것.], size: 7.5pt)
#exp-table("E1b", [최종 버전에서 개선을 하나씩 뺄 때의 변화(ablation).], key: "ablation_table")
#exp-figure("E1b", "fig_ablation.png", [개선 항목별 효과.], width: 70%)
#let e1b = stats("E1b")
#let st(name) = e1b.steps.find(s => s.improvement == name).result
#let ab(name) = e1b.ablation.find(a => a.removed == name).result
#let cp(name, lab) = st(name).copies.at(lab)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e1b != none [
*결과.* 강의 버전(정답 합 #(st("baseline").total_correct), 정밀도 평균 #(fmt(st("baseline").mean_precision)))에서 개선 8개를 차례로 시험해 #e1b.steps.filter(s => s.accepted and s.step > 0).len()개를 채택했다. 최종 버전은 정답 합 #(st("clip").total_correct), 정밀도 평균 #(fmt(st("clip").mean_precision))이다. 실제 인접 13쌍의 정밀도도 #(fmt(st("baseline").adjacent_precision))에서 #(fmt(st("clip").adjacent_precision))로 올라, 합성 사본에서만 통하는 개선은 아니었다. 모든 출처는 @lowe2004 이다.

*창 크기를 σ에 비례 (scale_window, 6.1절; 예측 1 적중).* E1a에서 본 실패(1.5×, 3× 붕괴)를 겨냥했다. 정답 수가 1.5×에서 #(cp("baseline", "1.5x").correct) → #(cp("scale_window", "1.5x").correct), 3×에서 #(cp("baseline", "3.0x").correct) → #(cp("scale_window", "3.0x").correct)로 늘었다. 창이 σ에 비례하면 사본의 점도 원본과 같은 장면 영역을 담는다. 2×는 오히려 #(cp("baseline", "2.0x").correct) → #(cp("scale_window", "2.0x").correct)로 줄었는데, 고정 16 px 창이 2×에서는 우연히 옥타브와 정확히 맞았기 때문이다.

*주 방향 보간 (orientation_interp, 5절; 예측 2 부분 적중).* 진단해 보니 강의 버전의 주 방향 오차 중앙값은 15°에서 #(fmt(cp("baseline", "15deg").orient_err_median_deg, digits: 1))°, 30°와 90°에서는 0°였다. 36-bin(10° 간격) 히스토그램에서 30°와 90°는 bin 경계에 맞아 양자화 오차가 상쇄되지만, 15°는 bin 반 칸만큼 어긋난다. 포물선 보간 후 15°의 오차는 #(fmt(cp("orientation_interp", "15deg").orient_err_median_deg, digits: 1))°, 정답 수는 #(cp("scale_window", "15deg").correct) → #(cp("orientation_interp", "15deg").correct)로 늘었다. 30°에는 효과가 거의 없었다. 15°를 가장 많이 끌어올린 것은 오히려 다중 방향(#(cp("orientation_interp", "15deg").correct) → #(cp("multi_orientation", "15deg").correct))과 삼선형 보간(→ #(cp("trilinear", "15deg").correct))이었다.

*채택하지 않은 개선.* 서브픽셀 보정(refine, 4절)은 위치 오차 중앙값을 #(fmt(cp("scale_window", "1.5x").loc_err_median_px)) px에서 #(fmt(cp("refine", "1.5x").loc_err_median_px)) px로 줄이고 정밀도도 올렸다(#(fmt(st("scale_window").mean_precision)) → #(fmt(st("refine").mean_precision))). 하지만 수렴하지 않는 점을 버려 정답 합이 #(st("scale_window").total_correct) → #(st("refine").total_correct)로 줄어, 정답 수를 우선한 채택 규칙에서 탈락했다. 에지 제거(edge_ratio, 4.1절)도 정밀도는 가장 높았지만(#(fmt(st("edge_ratio").mean_precision))) 정답 합이 절반 이하로 줄었다. 가우시안 가중치(gaussian_weight)는 정답 수와 정밀도가 모두 떨어졌다.

*클리핑 (clip, 6.1절; 예측 3).* 정답 합 #(st("clip").total_correct - st("trilinear").total_correct)개 증가, 정밀도 평균 #(fmt(st("clip").mean_precision - st("trilinear").mean_precision))로 사실상 효과가 없었다. 규칙상으로는 채택됐지만 3×에서는 정밀도가 #(fmt(cp("trilinear", "3.0x").precision)) → #(fmt(cp("clip", "3.0x").precision))로 오히려 떨어졌다. 사본에는 조명 변화가 없으니 예상대로다.

*하나씩 빼기.* 기여가 가장 큰 것은 scale_window(#(ab("scale_window").total_correct - st("clip").total_correct))와 multi_orientation(#(ab("multi_orientation").total_correct - st("clip").total_correct))이다. trilinear를 빼면 정답은 #(ab("trilinear").total_correct - st("clip").total_correct)개 줄지만 정밀도는 #(fmt(st("clip").mean_precision)) → #(fmt(ab("trilinear").mean_precision))로 오른다. 경계 근처 값을 이웃 bin에 나눠 담으면 같은 점의 디스크립터는 가까워지지만, 서로 다른 점의 디스크립터도 함께 가까워지는 trade-off로 보인다.
]

== E2 비율 검사
#prediction(date: "2026-12-13")[
  + 엄격할수록 다 적어진다
  + 검사를 끄면 무조건 매칭된다(부정확)
  + 비율에 비해서 크게 달라지지 않고 0.7정도면 좋음
]
#exp-table("E2", [비율별 13쌍 합계. $w$ = 정답 매칭 / 매칭(정답 판정은 기준 호모그래피 3 px 이내), $N$ 이론 = $log(1-0.99) slash log(1-w^4)$, 실제 반복 = 적응형 RANSAC(신뢰도 0.99)이 멈춘 횟수, 재투영 오차는 체크포인트 기준(px).], size: 7.5pt)
#exp-figure("E2", "fig_ratio.png", [가장 약한 쌍(6-7, 커튼과 벽)에서 비율별 매칭(초록: 정답, 빨강: 오답, 최대 250개 표시).], width: 85%)
#let e2 = stats("E2")
#let e2r(k) = e2.table.rows.find(r => r.at(0) == k)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e2 != none [
*예측 1 (엄격할수록 다 적어진다): 대부분 적중, $w$는 반대.* 비율을 0.9 → 0.75 → 0.6으로 엄격하게 하면 매칭 수(#(e2r("0.9").at(1)) → #(e2r("0.75").at(1)) → #(e2r("0.6").at(1))), 정답 수, 필요 반복 수가 모두 줄었다. 하지만 오답이 정답보다 빨리 줄어 $w$는 #(fmt(e2r("0.9").at(3))) → #(fmt(e2r("0.75").at(3))) → #(fmt(e2r("0.6").at(3)))로 올랐다. 반복 수가 준 것도 이 $w$ 상승 때문이다. $N$은 $w^4$에 의존하므로 $w$가 조금만 올라도 크게 줄어든다.

*예측 2 (끄면 부정확): 매칭은 부정확, 결과는 아님.* 검사를 끄면 모든 점이 매칭되어 $w$가 #(fmt(e2r("끔").at(3))) (최저 쌍 #(fmt(e2r("끔").at(4))))로 떨어지고, 최저 쌍에 필요한 반복이 이론상 #(e2r("끔").at(6))회, 실제로 #(e2r("끔").at(8))회였다. 기본 설정 500회에 거의 닿는다. 그런데도 최종 재투영 오차는 가장 작았다(#(fmt(e2r("끔").at(9))) px). RANSAC이 충분히 반복하면 오답은 걸러지고, 비율 검사가 버렸던 애매하지만 맞는 매칭(정답 #(e2r("끔").at(2))개로 가장 많음)이 재추정에 쓰이기 때문이다. 비율 검사의 이득은 정확도보다 *계산량*에 있다.

*예측 3 (크게 다르지 않음): 적중.* 재투영 오차 중앙값은 모든 비율에서 #(fmt(e2r("끔").at(9)))–#(fmt(e2r("0.75").at(9))) px로, 체크포인트 자체 정확도(약 1 px)와 구별하기 어려운 차이다. 0.6–0.75는 반복 수를 10분의 1 수준으로 줄이면서 정확도는 유지한다. 이후 실험은 0.75를 쓴다.
]

== E3 호모그래피 추정
#prediction(date: "2026-12-13")[
  + 재추정이 더 오차가 더 적다
  + 정규화는 4점 모델에서 차이를 만든다
]
#exp-table("E3", [조건별 체크포인트 재투영 오차(px, 시드 10개 평균 후 13쌍 통계). cond(A)는 4점 모델이면 RANSAC이 고른 표본, 재추정이면 inlier 전체로 만든 행렬의 조건수.], size: 7.5pt)
#exp-figure("E3", "fig_reproj.png", [쌍별 재투영 오차(로그 축). 정규화 없는 재추정만 0-1 쌍에서 크게 벗어난다.], width: 75%)
#let e3 = stats("E3")
#let e3r(k) = e3.table.rows.find(r => r.at(0) == k)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e3 != none [
*예측 1 (재추정이 더 정확): 정규화했을 때만 적중.* 정규화한 재추정은 중앙값 #(fmt(e3r("재추정, 정규화").at(1))) px로 4점 모델(#(fmt(e3r("4점, 정규화").at(1))) px)보다 작고, 시드 간 표준편차도 #(fmt(e3r("4점, 정규화").at(5))) → #(fmt(e3r("재추정, 정규화").at(5))) px로 줄었다. inlier 약 #(e3.inliers_median)개로 최소자승을 풀어 점 하나하나의 위치 잡음이 평균되기 때문이다. "최선의 표본"이 "최선의 호모그래피"는 아니다. 그러나 정규화 없이 재추정하면 평균 #(fmt(e3r("재추정, 정규화 없음").at(2))) px, 최대 #(fmt(e3r("재추정, 정규화 없음").at(3))) px(0-1 쌍)로 네 조건 중 가장 나빴다.

*예측 2 (정규화는 4점 모델에서 차이): 반대.* 4점 모델에서는 정규화 유무의 차이가 0.01 px 미만이었다. 점이 4개면 방정식 8개에 미지수 8개라 해가 하나로 정해지고, $A$의 조건수가 #(e3r("4점, 정규화 없음").at(6))로 커도 SVD가 그 해를 정확히 찾는다. 차이는 재추정에서 났다. 픽셀 좌표 그대로면 $A$의 열 크기가 $1$부터 $x x' approx 10^5$까지 벌어져 조건수가 #(e3r("재추정, 정규화 없음").at(6))이고, 정규화하면 #(e3r("재추정, 정규화").at(6))이다. 과결정 최소자승에서 $||A h||$를 최소화하면 큰 열에 해당하는 항만 맞추고 작은 열(이동 성분)은 사실상 무시한다. 0-1 쌍에서는 이 H가 자기 inlier에서도 잔차 중앙값이 6–31 px(시드별)로, 3 px 안에 있던 점을 맞추지 못했다. 정규화는 "4점일 때"가 아니라 "점이 많을 때" 필요하다.
]

== E4 RANSAC 반복 수와 임계값
#prediction(date: "2026-12-13")[
  + 반복수를 늘리면 평균은 올라가고 표준편차는 적어진다, 보통 상황과 어려운 상황에서 증가하고 적어지는 속도가 다르다
  + 크면 인라이어 수는 늘어나지만 오차는 커진다
]
#let e4 = stats("E4")
#exp-table("E4", [칸마다 "inlier 평균 ± 표준편차(10회) / 체크포인트 오차 중앙값(px)", 괄호는 오차 10 px 초과 비율. 보통 = 인접 13쌍, 비율 0.75($w$ #(fmt(e4.normal_w_range.at(0)))–#(fmt(e4.normal_w_range.at(1)))). 어려움 = 비율 검사를 끈 가장 어려운 쌍 #(e4.hard_pair) ($w$ = #(fmt(e4.hard_w)), 매칭 #(e4.hard_matches)개). 재추정과 정규화 사용.], size: 7.5pt)
#exp-figure("E4", "fig_heatmap.png", [inlier 수 표준편차와 오차 중앙값(px). 왼쪽 둘은 보통, 오른쪽 둘은 어려움.], width: 90%)
#let e4c(k) = e4.cells.at(k)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e4 != none [
*예측 1 (반복을 늘리면 평균 ↑, 표준편차 ↓, 속도는 상황마다 다름): 적중.* $tau$ = 3 px에서 보통 상황은 20회부터 이미 오차 #(fmt(e4c("normal/20/3").err_median)) px로 성공했고, 500회까지 표준편차가 #(fmt(e4c("normal/20/3").inliers_std, digits: 1)) → #(fmt(e4c("normal/500/3").inliers_std, digits: 1))로 줄었다. 어려운 상황은 20회에서 10번 중 #(calc.round(e4c("hard/20/3").fail_rate * 10))번 실패했고(표준편차 #(fmt(e4c("hard/20/3").inliers_std, digits: 1))), 500회에서야 안정되었다. 깨끗한 4점 표본을 뽑을 확률 $w^4$가 보통 상황은 약 0.4, 어려운 상황은 #(fmt(calc.pow(e4.hard_w, 4), digits: 3))이라, 20회 안에 한 번도 못 뽑을 확률이 각각 거의 0과 약 77%다. E2의 이론 $N$(341회)과도 맞는다.

*예측 2 ($tau$가 크면 inlier ↑, 오차 ↑): 반만 적중.* inlier 수는 예측대로 늘었다(보통 500회에서 #(fmt(e4c("normal/500/1").inliers_mean, digits: 0)) → #(fmt(e4c("normal/500/3").inliers_mean, digits: 0)) → #(fmt(e4c("normal/500/10").inliers_mean, digits: 0))). 하지만 오차는 $tau$ = 3에서 가장 작았고 *양쪽 모두* 나빠졌다(#(fmt(e4c("normal/500/1").err_median)) / #(fmt(e4c("normal/500/3").err_median)) / #(fmt(e4c("normal/500/10").err_median)) px). $tau$ = 10은 틀린 매칭까지 재추정에 넣어 H를 끌어당긴다. $tau$ = 1은 키포인트 위치 오차(약 0.9 px, E1b)보다 크게 여유가 없어 맞는 매칭까지 버리고, 남은 inlier가 실행마다 달라져 500회에서도 표준편차가 가장 컸다. 반대로 $tau$ = 10은 대부분의 H에서 inlier 집합이 같아 표준편차가 0에 가까웠다. 이 표준편차는 "안정"이 아니라 "판정이 둔감함"을 뜻한다. 결론: $tau$는 위치 잡음의 2–3배인 3 px, 반복 수는 최악의 쌍에 맞춰 500회(또는 적응형)가 적절하다.
]

== E5 워핑
#prediction(date: "2026-12-13")[
  + 순방향에서 가장 많이 생김 늘어나는 정도 가 클때 많이 생김
  + 최근접은 계단 모양이 생김 쌍선형은 살짝 흐려지지만 계단 현상 사라짐
]
#exp-table("E5", [Set 1 실제 캔버스(기준 프레임 7)로 보낸 프레임별 구멍 비율(footprint 안에서 값을 받지 못한 화소). 면적 비 괄호는 국소 면적 배율 $|det J|$의 최소–최대. 역방향 칸의 PSNR은 OpenCV 바이큐빅 워핑(교차 검증용)과 비교한 값.], size: 7.5pt)
#exp-figure("E5", "fig_holes.png", [프레임 0을 2배 이상 확대하는 영역(콘센트)의 같은 90×90 px 부분. 빨강: 구멍.], width: 85%)
#let e5 = stats("E5")
#let e5m(f, k) = e5.frames.at(str(f)).methods.at(k)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e5 != none [
*예측 1 (순방향, 늘어날수록 많음): 적중.* 역방향은 두 보간 모두 구멍이 0이었다. 캔버스 화소가 스스로 원본 위치를 물어보므로 빠지는 화소가 없다. 순방향 최근접은 면적이 가장 많이 늘어나는 프레임 0에서 #(calc.round(e5m(0, "forward/nearest").hole_ratio * 100))%, 거의 그대로인 프레임 6에서도 #(calc.round(e5m(6, "forward/nearest").hole_ratio * 100, digits: 1))%였다. 배율이 1이어도 회전과 반올림 때문에 두 원본 화소가 같은 칸에 떨어지고 옆 칸은 비기 때문이다. 순방향 쌍선형은 한 점을 주변 4칸에 나눠 써서 국소 배율 약 2배까지는 구멍을 막지만(프레임 6: 0%), 프레임 0의 왼쪽 끝처럼 배율이 #(fmt(e5.frames.at("0").local_scale_max, digits: 1))배에 이르면 4칸으로 덮을 수 없어 #(calc.round(e5m(0, "forward/bilinear").hole_ratio * 100))%가 비었다.

*예측 2 (최근접은 계단, 쌍선형은 흐림): 적중.* 그림에서 역방향 최근접은 콘센트 테두리가 계단 모양이고, 쌍선형은 매끄럽지만 흐리다. 바이큐빅 기준 PSNR은 쌍선형이 모든 프레임에서 7–10 dB 높았다(프레임 0: #(fmt(e5m(0, "inverse/nearest").psnr_vs_cubic_db, digits: 1)) → #(fmt(e5m(0, "inverse/bilinear").psnr_vs_cubic_db, digits: 1)) dB). 시간은 프레임당 #(fmt(e5.seconds_median.at("inverse/nearest"))) 대 #(fmt(e5.seconds_median.at("inverse/bilinear")))초로, 4배의 읽기 비용이 파노라마 전체에서는 몇 초 차이다. 파이프라인은 역방향 쌍선형을 쓴다.
]

== E6 블렌딩
#prediction(date: "2026-12-13")[
  + 넓히면 이음새 가시성은 좋아지고 고스팅은 반대방향
  + 오차가 달라서 띠 폭이 다르다
]
#exp-table("E6", [띠 폭별 블렌딩 단계 평균. 이음새 가시성 = 겹침 가운데 선 ±3 px의 밝기 기울기 / 겹침 전체의 기울기(1이면 안 보임). 고스팅 = 겹침에서 $4 alpha (1 - alpha) |I_1 - I_2|$의 평균 × 1000(밝기 0–1 기준, 딱 자르면 0).], size: 7.5pt)
#exp-figure("E6", "fig_bands.png", [같은 영역의 띠 폭별 결과. 위: Set 1, 아래: Set 2(의자, 시차). 각 세트에서 두 프레임 차이가 가장 큰 이음새 부분.], width: 72%)
#let e6 = stats("E6")
#let e6b(k, b) = e6.sets.at(k).bands.at(b)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e6 != none [
*예측 1 (넓히면 이음새는 좋아지고 고스팅은 나빠짐): 고스팅은 적중, 이음새는 일정 폭까지만.* 고스팅은 띠 폭에 따라 단조 증가했다(Set 2: 0 → #(fmt(e6b("2", "50").ghosting * 1000, digits: 1)) → #(fmt(e6b("2", "all").ghosting * 1000, digits: 1))). 이음새 가시성은 0 px에서 가장 나빴고(Set 1 #(fmt(e6b("1", "0").seam_visibility)), Set 2 #(fmt(e6b("2", "0").seam_visibility))) 띠를 넓히면 좋아졌지만, Set 1은 50 px, Set 2는 200 px에서 가장 좋았고 그보다 넓히면 오히려 약간 나빠졌다. 띠가 넓으면 밝기 차이는 숨겨지지만, 섞인 두 영상의 어긋난 윤곽이 이음새 주변에도 겹쳐 기울기를 만든다. 강의 방식(겹침 전체, 평균 #(fmt(e6b("1", "all").overlap_width, digits: 0)) px)은 겹침이 프레임 폭과 비슷해 사실상 파노라마 전체가 두 영상의 평균이 된다. 그림 위 줄 오른쪽에서 토마토 윤곽이 두 겹으로 보인다.

*예측 2 (정렬 오차가 다르니 최적 띠 폭도 다름): 적중.* 정렬이 약 1 px인 Set 1은 띠 50 px에서 이음새와 고스팅이 모두 작다. Set 2는 겹침의 밝기 차이가 Set 1의 약 #(calc.round(e6.sets.at("2").mean_abs_diff / e6.sets.at("1").mean_abs_diff, digits: 1))배이고, 그 대부분이 의자의 시차에서 온다. 그림 아래 줄처럼 0–10 px에서는 의자가 이음새에서 잘리고, 50 px 이상에서는 반투명한 의자가 두 개 보인다. 어떤 띠 폭도 시차 자체를 없애지 못한다. 띠 폭은 "잘림"과 "이중상" 중 무엇을 볼지 고르는 것이고, 해결은 이음새를 물체 밖으로 옮기거나(이음새 탐색) 시차를 줄이는 촬영(E9)에 있다. 파이프라인은 50 px을 쓴다.
]

== E7 프레임 간격
#prediction(date: "2026-12-13")[
  + 간격넓히면 인라이너수는 적어짐
  + 간격이 넓을때 오차가 커짐
]
#exp-table("E7", [간격별 결과. 누적 오차 = 우리 체인이 끝 프레임(원본 0, 360)을 기준 프레임(원본 180)으로 보낸 결과를, 끝 프레임에서 기준 프레임으로 *한 번에* 구한 OpenCV 호모그래피(교차 검증용)와 비교한 거리. 끝 프레임 화소 단위, 두 프레임이 겹치는 부분의 격자점 평균.], size: 7.5pt)
#exp-figure("E7", "fig_interval.png", [간격별 쌍당 inlier(왼쪽)와 양 끝 누적 오차(오른쪽). 점선은 OpenCV로 간격 60 프레임을 3번 이은 체인의 같은 오차.], width: 65%)
#let e7 = stats("E7")
#let e7r(k) = e7.table.rows.find(r => r.at(0) == k)
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e7 != none [
*예측 1 (간격을 넓히면 inlier 감소): 적중.* 쌍당 inlier 중앙값이 간격 5에서 #(e7r(5).at(3)), 60에서 #(e7r(60).at(3))로, 최소값은 #(e7r(5).at(4)) → #(e7r(60).at(4))로 줄었다. 회전이 커질수록 겹침이 줄고 시점 차이로 디스크립터가 덜 비슷해진다. 그래도 가장 약한 쌍도 150개가 넘어 RANSAC에는 충분했다.

*예측 2 (간격이 넓으면 누적 오차 증가): 뚜렷한 경향 없음.* 끝까지 곱하는 횟수는 36번에서 3번으로 12배 차이지만, 오차는 모든 간격에서 #(fmt(calc.min(..e7.table.rows.map(r => calc.min(r.at(6), r.at(7)))), digits: 1))–#(fmt(calc.max(..e7.table.rows.map(r => calc.max(r.at(6), r.at(7)))), digits: 1)) px 범위에 있었고, 간격에 따라 한 방향으로 움직이지 않았다. OpenCV로 이은 체인도 같은 크기(#(fmt(e7.opencv_chain_error_px.every60.at("0"), digits: 1)), #(fmt(e7.opencv_chain_error_px.every60.at("360"), digits: 1)) px)였다. 쌍마다의 오차가 곱셈으로 쌓이는 것이 지배적이라면 36번 곱한 간격 5가 훨씬 나빴어야 한다. 남은 몇 px은 체인 길이가 아니라, 손으로 든 촬영의 작은 평행 이동과 렌즈 왜곡처럼 하나의 호모그래피로 설명되지 않는 부분에서 온다고 해석한다(정답으로 쓴 직접 호모그래피도 30° 떨어진 두 프레임을 같은 모델로 맞춘 근사다). 정확도에 차이가 없으니 시간(#(fmt(e7r(5).at(8), digits: 1))초 대 #(fmt(e7r(30).at(8), digits: 1))초)과 inlier 여유를 함께 보면 간격 30이 적절하다.
]

== E8 기준 프레임
#prediction(date: "2026-12-13")[
  + 첫 프레임 기준이면 크기가 커짐 길어지고
  + 가운데 기준이면 양쪽으로 늘어나서 처음을 기준으로 잡으면 오른쪽으로 늘어나게됨 해상도도 낮아짐
]
#exp-table("E8", [같은 쌍별 호모그래피를 첫 프레임 또는 가운데 프레임으로 이은 결과. 기준에서 가까운 프레임부터 넣으며, 네 모서리 중 하나라도 기준 카메라의 뒤(90° 너머)로 가면 멈춘다.], size: 7.5pt)
#exp-figure("E8", "fig_reference.png", [두 기준의 파노라마(같은 축척)와 프레임별 면적 확대율(로그 축).], width: 68%)
#let e8 = stats("E8")
#let e8f = e8.refs.first
#let e8m = e8.refs.middle
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e8 != none [
*예측 1 (첫 프레임 기준이면 크고 길어짐): 적중, 그리고 그 이상.* 첫 프레임 기준 캔버스는 #(e8f.canvas_hw.at(1))×#(e8f.canvas_hw.at(0)) px(#(fmt(e8f.canvas_mpx, digits: 1)) Mpx)로 가운데 기준(#(e8m.canvas_hw.at(1))×#(e8m.canvas_hw.at(0)), #(fmt(e8m.canvas_mpx, digits: 1)) Mpx)의 약 #(calc.round(e8f.canvas_mpx / e8m.canvas_mpx, digits: 1))배인데, 이것도 #(e8f.frames_fitted.len())프레임만 넣은 크기다. 프레임 10의 오른쪽 위 모서리가 기준 카메라에서 90°를 넘어 평면에 투영할 수 없었다($w' < 0$). 약 65°를 돌린 영상에서 마지막 프레임의 먼 가장자리는 65° + 화각의 절반 ≈ 100°에 있고, 평면 투영은 $1 slash cos theta$로 늘어나다가 90°에서 무한대가 된다. 즉 첫 프레임 기준으로는 이 영상의 파노라마를 아예 만들 수 없다.

*예측 2 (첫 프레임 기준은 오른쪽으로 늘어나고 해상도가 낮아짐): 적중.* 면적 확대율 최대값이 가운데 기준 #(fmt(e8m.max_stretch_fitted, digits: 1))배(양 끝으로 나뉨)에서 첫 프레임 기준 #(fmt(e8f.max_stretch_fitted, digits: 1))배(프레임 9)로 커졌다. 원본 화소 하나가 캔버스 화소 29개로 퍼지니 그 부분은 흐리고, 캔버스 대부분이 정보 없이 늘어난 영역이 된다(그림 위). 가운데 기준은 왜곡을 양쪽으로 나눠 최대 각도를 절반으로 줄인다. 그래도 프레임 0은 3.4배 늘어나므로, 65°보다 넓은 장면이라면 평면 대신 원통 투영이 필요하다.
]

== E9 시차 (Set 2)
#prediction(date: "2026-12-13")[
  + inliner는 주로 배경이 아니라 특정 모서리에 많다
  + 약 10px정도, 블렌딩으로 숨기기 어렵다
]
#exp-table("E9", [비율 검사를 통과한 매칭을 RANSAC 호모그래피에 대한 잔차로 나눈 비율. 근접 = 3–30 px(다른 깊이의 점이 조금 어긋난 것으로 보이는 매칭). inlier 분포 = 프레임을 8×4 칸으로 나눴을 때 inlier가 있는 칸의 비율.], size: 7.5pt)
#exp-figure("E9", "fig_parallax.png", [왼쪽: Set 2 쌍 0-1의 매칭(초록 inlier, 파랑 근접, 빨강 오매칭). 오른쪽: 파노라마의 의자 부분(띠 50 px).], width: 92%)
#let e9 = stats("E9")
#let e9r(k) = e9.table.rows.find(r => r.at(0) == k)
#let e9m = e9.misalignment_px
#todo[아래 해석은 Claude 초안. 본인 말로 검토, 수정 후 이 상자 삭제.]
#if e9 != none [
*예측 1 (inlier는 배경 전체가 아니라 특정 영역에 몰림): 적중.* Set 2의 inlier는 프레임 8×4 칸 중 #(calc.round(e9r("Set 2 쌍 0-1").at(5) * 100))–#(calc.round(e9r("Set 2 쌍 1-2").at(5) * 100))%에만 있었다(Set 1은 #(calc.round(e9r("Set 1 (13쌍 중앙값)").at(5) * 100))%). 그림에서 inlier는 뒤쪽 벽의 토마토 그림과 벽–바닥 경계, 즉 *가장 먼 평면*에 모였다. 그보다 가까운 상자, 모니터, 앞쪽 바닥의 매칭은 3–30 px 어긋난 "근접"이 되었고, 그 비율이 Set 1의 #(calc.round(e9r("Set 1 (13쌍 중앙값)").at(3) * 100))%에 비해 #(calc.round(e9r("Set 2 쌍 0-1").at(3) * 100))%로 높았다. 카메라가 회전만 했다면 거리와 관계없이 하나의 H를 따라야 하므로, 이는 옆으로 걸은 평행 이동이 만든 시차다. 가장 가까운 의자는 검은 무늬 없는 면이라 매칭이 거의 없고, 있는 것도 오매칭이었다. RANSAC은 의자를 볼 수조차 없었다.

*예측 2 (약 10 px, 블렌딩으로 숨기기 어려움): 크기는 과소평가, 결론은 적중.* 매칭이 있는 중간 거리 물체의 어긋남은 중앙값 #(fmt(e9r("Set 2 쌍 0-1").at(6), digits: 1)) px로 예측과 비슷했다. 하지만 의자에서 두 프레임을 워핑한 뒤 가장 잘 맞는 이동을 직접 찾아보니 #(e9m.chair_shift.at(0)), #(e9m.chair_shift.at(1)) px, 즉 약 #(calc.round(e9m.chair_px)) px 어긋나 있었다(같은 방법으로 inlier 주변 배경은 #(calc.round(e9m.background_px)) px). Set 2는 옆으로 걸으며 찍어 프레임 사이(원본 0, 205, 351)에 카메라가 수십 cm 평행 이동했고, 1 m 안의 의자는 먼 벽보다 훨씬 크게 움직인다. E6에서 본 것처럼 띠 폭 0–10 px에서는 의자가 잘리고, 50 px 이상에서는 반투명한 의자 두 개가 된다. #(calc.round(e9m.chair_px)) px 어긋남은 어떤 띠로도 숨길 수 없다.
]

= 결과 분석과 논의

#todo[아래 4장은 Claude 초안. 실험 결과를 본인 말로 다시 설명할 수 있는지 확인하고 고친 뒤 이 상자 삭제.]

== 단계별로 가장 잘 동작한 선택
#figure(caption: [단계별 최종 선택(파이프라인 기본값)과 근거가 된 실험.], kind: table, table(
  columns: (auto, auto, 1fr), align: left,
  table.header([*단계*], [*선택*], [*근거*]),
  [검출], [SIFT (대비 0.01)], [E1a: 인접 쌍 정밀도는 Harris가 높지만, 축소 사본에서 Harris는 거의 실패한다. E1b 이후 SIFT는 모든 배율에서 Harris보다 정답이 많다.],
  [기술], [E1b 최종 (5개 개선)], [E1b: 정답 합 2배 이상, 정밀도 평균 0.52 → 0.75. 스케일 창과 방향 보간이 핵심.],
  [매칭], [비율 0.75], [E2: 정확도는 비율과 무관(약 1.1–1.3 px)하고, 0.75는 실제 반복 수를 끔 대비 6–8분의 1로 줄인다.],
  [호모그래피], [정규화 + 재추정], [E3: 오차 중앙값 최소, 시드 간 흔들림 4분의 1. 정규화 없는 재추정은 최악.],
  [RANSAC], [500회, $tau$ = 3 px], [E4: $tau$ = 1과 10 모두 오차 증가. 500회는 $w$ = 0.34인 최악의 쌍도 안정.],
  [워핑], [역방향 쌍선형], [E5: 구멍 0, 바이큐빅에 가장 가까움, 최근접과 시간 차이 작음.],
  [블렌딩], [띠 50 px], [E6: Set 1에서 이음새 가시성 최소, 고스팅은 겹침 전체의 약 3%.],
  [간격 / 기준], [30 프레임 / 가운데], [E7: 정확도는 간격과 무관, 시간은 간격 5의 7분의 1. E8: 첫 프레임 기준은 90°를 넘어 불가능.],
))

== 강의 예상과 다른 결과
- *비율 검사를 끄는 것이 가장 정확했다(E2).* 비율 검사는 정확도보다 RANSAC 계산량을 줄이는 장치였다. 반복을 충분히 하면 RANSAC이 오답을 걸러내고, 비율 검사가 버린 애매한 정답까지 재추정에 쓰인다.
- *정규화는 4점이 아니라 재추정에서 필요했다(E3).* 4점이면 해가 하나로 정해져 조건수가 커도 같은 해가 나온다. 과결정 최소자승에서만 열 크기 차이가 해를 왜곡한다.
- *인접 프레임에서는 Harris가 SIFT보다 정밀했다(E1a).* SIFT 키포인트의 약 60%가 에지형이고 정밀도가 낮다. SIFT의 장점은 스케일이 바뀔 때만 드러났다.
- *강의 디스크립터는 2×에서만 잘 됐다(E1a–b).* 고정 16 px 창은 2× 축소 때 옥타브 하나와 정확히 맞는다. 15° 회전에서만 약한 것도 10° bin 양자화 때문이다.
- *체인 길이는 누적 오차를 지배하지 않았다(E7).* 36번 곱해도 3번 곱한 것과 오차가 같았다. 남은 몇 px은 하나의 호모그래피로 설명되지 않는 장면 쪽 오차다.

== 강의에서 다루지 않았지만 필요했던 것
#figure(caption: [E1b 외에 추가한 요소. "제거하면"은 해당 실험의 측정값.], kind: table, table(
  columns: (auto, 1fr, 1fr, auto, 1fr), align: left,
  table.header([*요소*], [*증상*], [*추가한 것*], [*출처*], [*제거하면*]),
  [좌표 정규화], [정규화 없는 재추정이 0-1 쌍에서 크게 틀림], [중심 0, 평균 거리 $sqrt(2)$로 이동·축척], [@hartley1997], [E3: 0-1 쌍 오차 약 36 px, 조건수 $10^8$],
  [inlier 재추정], [4점 모델의 오차가 시드마다 흔들림], [최다 inlier 전체로 DLT 재추정], [과제 힌트, @hartley2004], [E3: 중앙값 1.11 → 1.37 px, 흔들림 4배],
  [가운데 기준과 90° 검사], [첫 프레임 기준 캔버스 폭주], [가운데 기준, w′ 부호 검사], [직접 유도], [E8: 14장 중 10장만, 캔버스 6.8배],
  [대비 임계값 낮춤], [방 안 프레임에서 키포인트 181개], [0.03 → 0.01], [@lowe2004 의 값에서 조정], [키포인트 약 3–7분의 1],
  [중앙 띠 블렌딩], [겹침 전체 블렌딩의 이중상], [겹침 가운데에 폭 50 px 띠], [과제 문서], [E6: 고스팅 약 30배],
  [평가 기준 검증], [5점 호모그래피가 점 영역 밖에서 틀림], [OpenCV 교차 검증 기준, 확대 클릭 도구], [과제 허용 범위], [E2: 맞는 매칭 25–50%를 오답으로 셈],
))

== Set 2가 실패하는 이유
호모그래피는 장면이 한 평면이거나 카메라가 광학 중심을 중심으로 회전만 할 때 두 영상의 대응을 정확히 설명한다. Set 2는 옆으로 걸으며 찍어 카메라가 평행 이동했으므로 두 가정이 모두 깨진다. 평행 이동 $t$에서 깊이 $Z$인 점은 약 $f t slash Z$만큼 움직이므로 깊이마다 다른 변환이 필요하다. E9에서 RANSAC은 점이 가장 많은 먼 벽 평면을 골랐고(inlier는 프레임의 일부 칸에만), 그보다 가까운 상자와 모니터는 3–30 px 어긋났으며, 1 m 안의 의자는 약 145 px 어긋나 E6의 어떤 띠 폭으로도 숨길 수 없었다.

== 평면 파노라마는 충분한가
이 영상(약 65°)에서는 가운데 기준으로 충분했지만 끝 프레임이 3.4배 늘어났다(E8). 평면 투영은 기준에서 90°에 가까워질수록 무한히 늘어나므로, 약 $180° - $ 화각보다 넓게 돌린 영상은 평면 하나에 담을 수 없다. 휴대폰 파노라마는 원통이나 구면 투영을 쓰고, 자이로로 회전을 추정하며, 화면 가운데의 좁은 세로 띠만 이어 붙여 시차와 늘어남을 줄이고, 노출을 보정한다. 다음에는 초점거리를 추정해 원통 투영으로 워핑하고, 이음새를 물체 밖으로 옮기는 이음새 탐색과 프레임 간 노출 보정을 시도하겠다.

= 작업 로그

실패한 것과 바꾼 것만 요약했다. 전체 기록은 저장소의 `LOG.md`에 있다.

#[
#set text(size: 8.5pt)
#set par(leading: 0.55em)
#for day in data.log [
  *#day.date* \
  #list(..day.items.map(i => md(i)))
]
]

= AI 사용 기록

#show table: set text(size: 7.5pt)
#figure(caption: [생성형 AI 사용 기록(`AI_USE.md`).], kind: table, table(
  columns: (auto, auto, 1fr, 1fr, 1fr), align: left,
  table.header([*날짜*], [*도구*], [*질문*], [*유지/수정과 이유*], [*발견한 오류*]),
  ..data.ai_use.map(r => (r.date, r.tool, r.asked, r.kept, r.error).map(md)).flatten(),
))
*직접 찾은 AI 오류.* E9 초안은 Set 2의 평행 이동을 "의도치 않은 손 움직임"으로 설명했지만, Set 2는 일부러 약 1 m 옆으로 걸으며 찍었다. 촬영 조건은 본인만 알기에 읽다가 바로 발견해 고쳤다.

#bibliography("refs.yml", title: "참고문헌", style: "ieee")
