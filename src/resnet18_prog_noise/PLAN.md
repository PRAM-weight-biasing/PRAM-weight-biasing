# ResNet-18 / CIFAR-10: programming error split 실험

대상: 리뷰어 코멘트 14번 (combined nonideality에서 DCM의 robustness). 최종 논문의 Fig. S7은 `results/final_paper/figS_pgm_noise.png`다.

## 1. 이 실험으로 답하려는 질문

| # | 리뷰어 질문 | 답하는 단계 |
|---|---|---|
| Q1 | 어떤 nonideality 조건에서 DCM이 naive보다 분명히 좋은가? | 2·3단계 |
| Q2 | programming error를 켜면 DCM이 왜 크게 떨어지는가? | 3.4절의 weight 오차 계산 |
| Q3 | programming error가 어느 수준일 때 DCM의 우위가 사라지는가? | 2·3단계 |
| Q4 | DCM은 DRR(또는 다른 보완 기법)과 같이 써야 하는가? hybrid(DCM·pDCM + DRR)가 필요한가? | 2·3단계의 DRR-40% × (naive, DCM, pDCM 66%), 4단계의 DRR 비율 split |

## 2. 지금 가지고 있는 데이터

Fig. S7의 데이터다: ResNet-18, ideal IO, GDC on, 30회 반복. S7은 Original / DRR-40% × Naive + GDC / DCM / pDCM 66%의 6개 패널에 노이즈를 하나씩 더한 4개 곡선(drift only → + drift coeff. variation → + read noise → + program noise)을 시간축으로 그린다. 아래는 같은 데이터를 1개월 시점에서 본 것이다 (띠는 ±1 표준편차, 오른쪽 숫자는 + program noise에서의 값, pDCM 33%는 S7에 없는 선).

![지금 가지고 있는 데이터: 노이즈를 하나씩 더했을 때의 1개월 정확도](figures/plan_existing_data.png)

- Original에서 DCM − naive는 drift only +4.6%p, + drift coeff. variation +1.4%p, + read noise −2.7%p, + program noise −6.8%p다.
- **DCM은 program noise를 켜기 전, read noise만 켠 단계에서 이미 naive보다 낮다.** 그래서 programming error split만으로는 Q1에 답할 수 없고 read noise split이 같이 필요하다.
- program noise의 영향은 t = 1 s에서 이미 보인다 (+ read noise → + program noise에서 DCM 91.27 → 86.87, naive 92.52 → 91.65). drift와 무관하게 programming 직후에 생기는 손실이다.
- DRR-40%도 같은 순서다. + program noise에서 가장 높은 것은 DRR-40% + naive(86.0)이고, DCM + DRR-40%(79.2)과 pDCM 66% + DRR-40%(82.2)은 Original + naive(84.8)보다 낮다.

없는 데이터: program noise의 중간 수준, read noise가 없는 [p, 0, 1], read noise의 중간 수준. 노이즈 표기는 [prog, read, drift]다.

## 3. Split 설계

### 3.1 programming error 수준 (제안)

**p ∈ {0, 0.25, 0.5, 0.75, 1, 1.5}**

- p는 `prog_noise_scale`이다. p = 1이 aihwkit PCM 모델의 기본 크기이고, σ_prog는 p에 비례한다.
- 사전 점검(3.3절)에서 DCM과 naive의 crossover가 1일·1개월 시점은 p = 0.5~1 사이, 1년 시점은 p = 1 부근이었다. 그래서 0.5와 1 사이에 0.75를 넣고, 1년 시점의 crossover를 끼우기 위해 1.5까지 간다.
- 0.25 간격이면 crossover를 양쪽 점으로 끼워서 선형 보간할 수 있다. 상한 1.5는 drift coefficient 변동 split(0, 0.25, 0.5, 1, 1.5)과 같다.
- 답변서에는 p 대신 물리량(σ_prog, G_max 대비 %)으로 쓴다. 아래 그림이 환산 기준이다.

![p = 1일 때 conductance에 따른 programming noise](figures/plan_sigma_prog.png)

- 곡선은 σ_prog(G) = 0.263 + 1.965·(G/G_max) − 1.173·(G/G_max)² µS다 (`src/module/noise_pcm.py`).
- 점은 각 매핑에서 weight 0에 해당하는 두 소자의 conductance다. naive는 0.1 µS, DCM은 10.0 µS에 놓인다.

### 3.2 조건과 방법

![split 조건](figures/plan_split_design.png)

- **A [p, 0, 1]**: 주 조건. 논문 본문 조건([0, 0, 1])에 programming error만 더한다. crossover p\*를 여기서 구한다.
- **B [p, 1, 1]**: S7의 combined 조건. read noise가 있을 때 programming error의 추가 손실을 본다. p = 0에서 이미 DCM이 낮아 crossover를 찾는 조건이 아니므로 4수준(0, 0.25, 0.5, 1)만 둔다.
- **R [0, r, 1]**: read noise split. DCM이 naive보다 낮아지는 read noise 수준을 구한다.
- **C [p, 0, 0]** (그림에 없음): drift coefficient 변동이 없을 때 programming error만의 영향. A와 점 단위로 비교하도록 A와 같은 6수준(0, 0.25, 0.5, 0.75, 1, 1.5)을 쓴다.
- 빈 원(기존 30회 데이터가 있는 조건)도 같은 10개 seed로 다시 돌려, split의 모든 점을 같은 seed로 맞춘다.
- **방법은 S7과 같은 6개다**: Original, DRR-40%(lr 1e-4) × Naive + GDC, DCM, pDCM 66%.

### 3.3 사전 점검 (수준을 정하기 위한 pilot)

Original, ideal IO, 조건 A, **3회 반복(seed 42~44)**. p = 0의 빈 원은 기존 30회 평균이다.

![pilot: 조건 A에서 naive와 DCM](figures/plan_pilot.png)

- DCM − naive의 부호가 1일·1개월 시점은 p = 0.5와 1 사이에서 바뀐다. 1년 시점은 p = 1에서도 +0.26%p다.
- t = 1 s의 DCM − naive는 p = 0.25 / 0.5 / 1에서 −0.06 / −0.41 / −1.86%p다.
- 3회 반복이고 1개월 표준편차가 0.8~1.8%p라서 차이의 크기는 유의하지 않다. crossover가 있는 구간을 잡는 용도로만 쓴다.

### 3.4 programming error에 약한 이유 (Q2): weight 오차 계산

Original ResNet-18에서 weight → (G+, G−) → programming noise → weight로 되돌려 상대 오차 ‖ΔW‖/‖W‖를 구했다 (t = 0, programming noise만).

![programming 직후의 weight 상대 오차](figures/plan_weight_error.png)

- 같은 p에서 DCM의 weight 오차는 naive의 약 2.6배다. DCM의 p = 0.39가 naive의 p = 1과 같은 오차다.
- DCM은 작은 weight도 두 소자를 약 10 µS에 두고 (naive는 0.1 µS), σ_prog는 G가 클수록 크다 (3.1절 그림). 소자의 평균 σ_prog(p = 1)는 naive 0.31, pDCM 33% 0.53, pDCM 66% 0.71, DCM 0.86 µS다.
- 오차는 DCM 비율 순서(naive < pDCM 33% < pDCM 66% < DCM)로 커진다. S7의 + program noise에서 naive > pDCM 66% > DCM인 것과 방향이 같다.
- weight 오차가 정확도 하락의 원인이라는 것은 이 계산만으로는 확인되지 않는다. 2단계에서 정확도가 같은 순서로 떨어지는지 본다.

## 4. 공통 설정

| 항목 | 값 |
|---|---|
| 네트워크 | ResNet-18 / CIFAR-10 (`model/pruned/`의 기존 체크포인트) |
| 반복 횟수 | 10회, seed = 42 + rep (42~51). 논문 ResNet-18 데이터는 같은 seed 규칙의 30회다 |
| 시점 | 9개: 1 s, 1 min, 100 s, 1 h, 1 day, 1개월, 1년, 3년, 1e9 s |
| conductance 범위 | G = [0.1, 25] µS |
| drift 보상 | naive는 GDC, DCM 계열은 고정 alpha = (1 + t/20)^0.024282 |
| IO | ideal (S7과 동일) |
| 소자 모델·매핑 | 논문과 동일: ν(G) `log_rev`, DCM 1개월 프로파일 |

## 5. 실험 단계

1단계(weight 수준의 원인 분석)는 하지 않는다. 3.4절의 계산으로 대신한다.

### 2단계. programming error split (Q3, Q4)

- 조건 A·B, 방법 6개.
- hybrid의 효과: 같은 p에서 DCM + DRR-40%, pDCM 66% + DRR-40%를 DCM 단독, DRR-40% 단독(naive)과 비교한다.
- crossover p\*: DCM(또는 pDCM 66%)의 평균 정확도가 Naive + GDC와 같아지는 p. 인접한 두 수준을 선형 보간해 1일·1개월·1년 시점마다 구한다.
- "분명한 우위"의 기준: 정확도 차이가 차이의 표준오차(10회)의 2배보다 클 때.

**결과** (10회 반복, seed 42~51)

모델별로 나눠 그린 것이다. 위 행이 조건 A [p, 0, 1], 아래 행이 조건 B [p, 1, 1]이고 띠는 ±1 표준편차다.

![2단계: Original 모델의 매핑별 정확도](figures/stage2_accuracy_original.png)

![2단계: DRR-40% 모델의 매핑별 정확도](figures/stage2_accuracy_drr40.png)

두 모델을 한 그림에 겹친 것이다 (모델 간 비교용). 색은 매핑, 실선은 Original, 점선은 DRR-40%이고 띠는 Original의 ±1 표준편차다.

![2단계: 두 모델을 겹친 정확도](figures/stage2_accuracy_vs_prog.png)

![2단계: 조건 A에서 같은 모델의 Naive + GDC 대비 정확도 차이](figures/stage2_diff_vs_naive.png)

띠는 seed별 차이의 ±2 표준오차, 세로 막대는 crossover p\*다.

조건 A [p, 0, 1], Original

- **DCM의 crossover는 p\* = 0.55(1일), 0.82(1개월), 1.02(1년)다.** σ_prog의 최댓값으로 환산하면 G_max의 2.4%, 3.6%, 4.4%다 (p = 1이 4.3%).
- 차이가 2 표준오차보다 큰 구간은 더 좁다: 1일은 p = 0, 1개월은 p ≤ 0.25, 1년은 p ≤ 0.5.
- 1개월 기준 DCM − naive는 p = 0 / 0.5 / 0.75 / 1 / 1.5에서 +1.4 / +1.0 / +0.3 / −0.8 / −4.8%p다.
- **pDCM 66%는 더 오래 버틴다.** p\* = 0.96(1일), 1.38(1개월), 1년은 1.5에서도 +1.1%p다. 모든 p에서 DCM보다 높다 (1개월, p = 1에서 88.1 vs 86.1).
- programming 직후(t = 1 s)의 손실이 매핑 순서대로 크다. p = 0 → 1 → 1.5에서 naive 93.1 → 92.2 → 91.1, pDCM 66% 93.1 → 90.7 → 86.9, DCM 93.1 → 89.8 → 83.7. 3.4절의 weight 오차 순서와 같다.

조건 B [p, 1, 1], Original

- **DCM은 모든 p에서 naive보다 낮다.** 1개월 기준 차이는 p = 0에서 −2.6%p, p = 1에서 −7.1%p다.
- pDCM 66%도 naive보다 낮다 (−0.5 → −2.6%p). p = 0의 차이는 2 표준오차 안이다.
- naive는 p = 0 → 1에서 86.8 → 84.8로 2.0%p만 떨어지고, DCM은 84.3 → 77.7로 6.5%p 떨어진다.

Hybrid (Q4)

- **DRR-40%는 naive를 가장 많이 올린다.** 조건 A 1개월에서 naive는 모든 p에서 약 +1.0%p 오른다 (p = 0에서 88.2 → 89.3). DCM은 p ≤ 0.5에서 변화가 없고 p = 1에서 +0.7, p = 1.5에서 +2.3%p 오른다. pDCM 66%는 p ≤ 1에서 ±0.25%p 이내, p = 1.5에서 +1.1%p다.
- 조건 A에서 가장 높은 방법: 1개월은 p ≤ 1에서 pDCM 66%(Original과 + DRR-40%가 0.25%p 이내로 같다), p = 1.5에서 DRR-40% + naive(86.1)다. 1년은 p ≤ 0.5에서 pDCM 66%(Original과 + DRR-40%가 0.1%p 이내로 같다), p ≥ 0.75에서 pDCM 66% + DRR-40%다 (p = 1 / 1.5에서 86.8 / 84.2. Original pDCM 66%는 86.3 / 82.9, DRR-40% + naive는 85.6 / 83.7).
- 조건 B에서는 모든 p에서, 1일·1개월·1년 시점 모두 DRR-40% + naive가 가장 높다 (1개월 88.1 → 86.0). DCM + DRR-40%(84.8 → 79.5)는 Original + naive(86.8 → 84.8)보다 낮다.

기존 30회 평균과의 비교 (1개월, Original): [0,0,1], [0,1,1], [1,1,1]에서 naive·DCM·pDCM 66% 모두 0.5%p 이내로 같다.

### 3단계. read noise split (Q1)

- 조건 R, 방법 6개. 2단계와 같은 방식으로 r\*를 구한다.
- 2·3단계를 합쳐 "DCM > naive인 조건"을 정리한다 (prog × read × 시점).

**결과** (10회 반복, seed 42~51)

![3단계: Original 모델의 매핑별 정확도](figures/stage3_accuracy_original.png)

![3단계: DRR-40% 모델의 매핑별 정확도](figures/stage3_accuracy_drr40.png)

![3단계: 같은 모델의 Naive + GDC 대비 정확도 차이](figures/stage3_diff_vs_naive.png)

띠는 seed별 차이의 ±2 표준오차, 세로 막대는 crossover r\*다. 두 모델을 겹친 그림은 `figures/stage3_accuracy_vs_read.png`다.

- **Original에서 DCM의 crossover는 r\* = 0.34(1일), 0.50(1개월), 0.66(1년)이다.** programming error의 p\*(0.55, 0.82, 1.02)보다 낮다. 같은 scale이면 read noise가 DCM에 더 불리하다.
- 차이가 2 표준오차보다 큰 구간: 1일·1개월은 r = 0뿐이고, 1년은 r ≤ 0.25다.
- 1개월 기준 DCM − naive는 r = 0 / 0.25 / 0.5 / 0.75 / 1에서 +1.4 / +0.9 / 0.0 / −1.0 / −2.6%p다.
- pDCM 66%는 r\* = 0.64(1일), 0.85(1개월)이고, 1년은 r = 1에서도 +0.3%p다.
- DRR-40%에서는 crossover가 더 낮다. DCM은 r\* = 0.14(1개월), 0.25(1년)이고 1일은 r = 0에서 이미 naive와 같다. pDCM 66%는 r\* = 0.34 / 0.49 / 0.46이다. DRR-40%가 naive를 올리는 폭(1개월 +1.0~1.3%p)이 DCM·pDCM 66%를 올리는 폭보다 크기 때문이다.

### 4단계. DRR 비율 split

검증할 가설: drift 자체는 DCM이 보정하고 noise는 DRR이 보정한다. 그렇다면 noise 수준에 따라 최적의 pDCM 비율과 DRR 비율이 달라진다.

- 모델 5개: Original, DRR-20%, 40%, 60%, 80% (lr 1e-4).
- 매핑 4개: Naive + GDC, pDCM 33%, pDCM 66%, DCM. 모델 × 매핑 20개 조합을 모두 채운다.
- Original과 DRR-40%의 Naive + GDC, pDCM 66%, DCM은 2·3단계 결과를 쓴다. 나머지 14개 조합을 새로 돌린다.
- 조건: 2·3단계와 같은 13개 (A 6수준, B 4수준, R 3수준). 10회 반복.
- 볼 것:
  - noise 수준마다 가장 높은 DRR 비율이 달라지는가.
  - DRR의 이득(같은 매핑의 Original 대비)이 noise 수준이 커질수록 커지는가. noise가 0일 때도 같은 크기라면 noise를 보정하는 것이 아니다.
  - noise 수준마다 가장 높은 (pDCM 비율, DRR 비율) 조합이 무엇인가.
- 그림: noise 수준에 따른 정확도 (선 = DRR 비율, 열 = 매핑), noise 수준에 따른 DRR 이득, noise 조건별 매핑 × DRR 비율 정확도 지도.

**기존 30회 데이터의 네 조건에서 미리 보이는 것** (1개월, `test_results_v4.xlsx`)

- naive: DRR의 이득이 noise와 무관하게 같다. Original 대비 DRR-20~60%의 이득은 [0,0,0] +1.4~1.7, [0,0,1] +1.2, [0,1,1] +1.4~1.5, [1,1,1] +1.3%p다. noise가 전혀 없는 [0,0,0]에서도 같은 크기다.
- naive: DRR-20%, 40%, 60%가 네 조건 모두 0.3%p 이내로 같다. DRR-80%만 낮다.
- DCM: DRR의 이득이 noise가 커질수록 커진다. DRR-20%의 이득은 [0,0,0] −0.7, [0,0,1] 0.0, [0,1,1] +0.8, [1,1,1] +2.0%p다.
- DCM: noise가 있는 조건에서는 낮은 비율이 좋다. [1,1,1]에서 DRR-20% 79.9, 40% 79.3, 60% 78.8, Original 78.0, 80% 73.5다.

**weight 오차 계산** (1단계에 해당. t = 0, programming noise만, p = 1)

![DRR 비율에 따른 programming 직후의 weight 상대 오차](figures/stage4_weight_error_vs_drr.png)

- DRR은 weight 수준의 programming 오차를 줄이지 않는다. DCM에서 Original 0.390, DRR-20% 0.364, 40% 0.386, 60% 0.400, 80% 0.504다.
- 매핑 사이의 차이(naive 0.15, DCM 0.39)가 DRR 비율 사이의 차이보다 훨씬 크다.
- DRR-80%는 모든 매핑에서 오차가 가장 크다 (DCM에서 Original의 1.29배).

**결과** (10회 반복, seed 42~51, 1개월 시점. 조건 13개 × 모델 5개 × 매핑 4개)

![4단계: noise 조건별 매핑 × DRR 비율 정확도](figures/stage4_map_1month.png)

빨간 테두리가 그 조건에서 가장 높은 조합이다.

![4단계: DRR의 이득 (같은 매핑의 Original 대비)](figures/stage4_drr_gain_1month.png)

위에서부터 조건 A [p, 0, 1], B [p, 1, 1], R [0, r, 1]이다. 띠는 seed별 차이의 ±2 표준오차다. 정확도 자체는 `figures/stage4_accuracy_1month.png`, 1년 시점은 `figures/stage4_*_1year.png`다.

가장 높은 조합

- **noise가 작으면 pDCM 66%, 크면 naive + DRR이다.** [p, 0, 1]의 p ≤ 0.75와 [0, 0.25, 1]에서는 pDCM 66% + Original이 가장 높다 (DRR-20·40%와 0.25%p 이내). p = 1에서는 pDCM 66% + DRR-40%(88.3)다. p = 1.5, r ≥ 0.5, 조건 B 전체에서는 naive + DRR-60%다 (DRR-20·40·60%가 0.4%p 이내).
- pDCM 33%는 어느 조건에서도 가장 높지 않다. noise가 작을 때는 pDCM 66%보다, 클 때는 naive + DRR보다 낮다.
- 1년 시점은 pDCM 66%가 가장 높은 구간이 더 넓다. [p, 0, 1]에서 p = 1.5까지 pDCM 66% 계열이 가장 높다 (p ≥ 0.75에서는 + DRR-40%).

DRR의 이득

- **naive: noise 수준과 거의 무관하게 일정하다.** DRR-20·40·60%의 이득은 13개 조건 모두 +0.9~1.4%p다 (DRR-20%, p = 0 → 1.5에서 +1.1 → +1.2).
- **DCM: noise가 커질수록 커진다.** DRR-20%의 이득은 p = 0 / 1 / 1.5에서 −0.1 / +0.6 / +2.4%p, r = 1에서 +0.9%p, [1, 1, 1]에서 +2.6%p다.
- pDCM 66%는 DRR-20·40% 기준으로 p ≤ 0.75에서 이득이 없고(−0.3 ~ 0.0) p = 1.5에서 +0.9~1.0%p다. pDCM 33%는 +0.2 → +0.9%p다.
- **DRR 비율: 80%는 항상 손해다** (DCM에서 −2.0 → −4.0%p). DCM 계열은 noise가 클 때 20% ≥ 40% > 60% 순이다 ([1, 1, 1]에서 +2.6 / +1.8 / +1.1). naive는 20·40·60%가 같다.

가설에 대한 판정

- 맞는 부분: 최적 매핑은 noise 수준에 따라 달라진다 (pDCM 66% → naive). DCM 계열에서는 DRR의 이득이 noise와 함께 커진다.
- 맞지 않는 부분: naive에서 DRR의 이득은 noise 수준과 무관하다. 기존 30회 데이터에서는 noise가 전혀 없는 [0, 0, 0]에서도 같은 크기다. 최적 DRR 비율도 noise 수준에 따라 움직이지 않는다 (naive는 20~60% 어느 것이나, DCM 계열은 20~40%, 80%는 쓰지 않는다).

### 5단계. programming error만 (drift coefficient 변동 없음)

- 조건 C [p, 0, 0], 방법 6개. drift coefficient 변동이 없을 때 DCM이 견디는 programming error 수준을 본다.
- 조건 A [p, 0, 1]와 같은 6수준이므로, 두 조건의 차이가 곧 drift coefficient 변동의 영향이다.

**결과** (10회 반복, seed 42~51)

![5단계: Original 모델의 매핑별 정확도](figures/stage5_accuracy_original.png)

![5단계: DRR-40% 모델의 매핑별 정확도](figures/stage5_accuracy_drr40.png)

![5단계: 같은 모델의 Naive + GDC 대비 정확도 차이](figures/stage5_diff_vs_naive.png)

실선과 띠(seed별 차이의 ±2 표준오차)가 조건 C, 가는 점선이 2단계의 조건 A다. 세로 막대는 조건 C의 crossover p\*다.

조건 C [p, 0, 0], Original

- **drift coefficient 변동이 없으면 DCM은 p = 1까지 naive보다 분명히 높다.** crossover는 p\* = 1.07(1일)이고, 1개월·1년은 p = 1.5에서도 naive보다 높다 (+1.0, +4.3%p). 조건 A에서는 0.55, 0.82, 1.02였다.
- 차이가 2 표준오차보다 큰 구간: 1일은 p ≤ 0.75, 1개월은 p ≤ 1, 1년은 p ≤ 1.5. 조건 A에서는 p = 0, p ≤ 0.25, p ≤ 0.5였다.
- 1개월 기준 DCM − naive는 p = 0 / 0.5 / 0.75 / 1 / 1.5에서 +4.6 / +4.1 / +3.8 / +3.2 / +1.0%p다 (조건 A: +1.4 / +1.0 / +0.3 / −0.8 / −4.8).
- pDCM 66%는 p\* = 1.42(1일)이고, 1개월·1년은 p = 1.5에서 +2.7, +5.6%p다.
- DCM과 pDCM 66%의 순서가 p에 따라 바뀐다. 1개월은 p ≤ 0.5에서 DCM이 높고(p = 0에서 93.1 vs 92.7) p ≥ 1에서 pDCM 66%가 높다 (p = 1.5에서 88.7 vs 87.0). 1년은 p ≤ 0.75에서 DCM이 높다. 조건 A에서는 모든 p에서 pDCM 66%가 높았다.

조건 A와의 비교 (drift coefficient 변동의 영향), Original

- **DCM이 조건 A에서 일찍 우위를 잃는 주된 이유는 drift coefficient 변동이다.** p = 0에서 DCM − naive는 조건 C가 +2.1 / +4.6 / +7.4%p(1일 / 1개월 / 1년), 조건 A가 +0.6 / +1.4 / +2.6%p다. programming error가 없어도 변동만으로 우위의 약 2/3가 사라진다.
- 변동은 DCM의 정확도를 낮추고 naive는 거의 낮추지 않는다. 1개월, p = 0에서 DCM은 93.1 → 89.6(−3.5%p), naive는 88.5 → 88.2(−0.25%p)다.
- programming error가 우위를 줄이는 폭은 두 조건에서 비슷하다. p = 0 → 1에서 DCM − naive는 조건 C가 1.7 / 1.4 / 1.25%p, 조건 A가 2.3 / 2.1 / 2.4%p 줄어든다. 조건 A에서는 남은 우위가 작아 같은 손실에도 부호가 바뀐다.
- programming 직후(t = 1 s)의 정확도는 두 조건이 0.01%p 이내로 같다. drift coefficient 변동은 시간이 지난 뒤에만 영향을 준다.

Hybrid

- 조건 C에서는 DRR-40%가 DCM 계열에 보태는 것이 없다. 1개월, p ≤ 1에서 DCM과 pDCM 66%의 변화는 ±0.4%p 이내이고, p = 1.5에서 +0.7, +0.4%p다. naive는 모든 p에서 +1.2~1.4%p 오른다.
- 그래서 DRR-40%에서는 DCM − naive가 더 작다 (p = 0에서 +1.5 / +2.8 / +4.3%p). crossover는 p\* = 1.04(1일)이고, 1개월·1년은 p = 1.5에서도 naive보다 높다 (+0.4, +2.5%p. 1개월의 차이는 2 표준오차 안이다).
- 조건 C에서 가장 높은 방법(1개월): p ≤ 0.5는 Original + DCM(93.1 → 92.5), p = 0.75와 1은 pDCM 66%(Original과 + DRR-40%가 0.1%p 이내로 같다. 91.9, 91.2), p = 1.5는 pDCM 66% + DRR-40%(89.1)다.

## 6. 결정 사항

| 항목 | 현재 안 | 대안 |
|---|---|---|
| programming error 수준 (조건 A) | 0, 0.25, 0.5, 0.75, 1, 1.5 | 1.25 추가 (1년 시점의 crossover를 더 좁게 잡을 때) |
| 조건 B의 수준 | 0, 0.25, 0.5, 1 | A와 같은 6수준 |
| 조건 C의 수준 | A와 같은 6수준 | 0.5, 1만 |
| read noise split | 포함 (0.25, 0.5, 0.75) | 제외하고 programming error만 |
| 반복 횟수 | 10회 (모든 단계) | 30회로 확장 (11~30번째만 추가로 돈다) |
| 방법 (2·3단계) | S7과 같은 6개 (Original, DRR-40% × Naive + GDC, DCM, pDCM 66%) | pDCM 33% 추가 |
| 4단계의 매핑 | Naive + GDC, pDCM 33%, pDCM 66%, DCM | — |
| IO | ideal만 (S7과 동일) | non-ideal(DAC 7 / ADC 9 bit) 추가 |
| hardware-aware training | 실험하지 않고 답변서에서 한계로 언급 | HWA 학습 모델 추가 (코드가 없어 새로 작성해야 한다) |

## 7. 최종 산출물

1. programming error 수준에 따른 정확도 그림과 crossover p\* (σ_prog / G_max로 환산한 값 포함). 패널 구성과 범례 이름은 S7을 따른다.
2. DCM이 naive보다 좋은 nonideality 조건 정리.
3. weight 오차 그림 (Q2의 근거, 3.4절).
4. hybrid(DCM·pDCM 66% + DRR-40%)가 programming error와 combined 조건에서 DCM 단독, DRR 단독보다 나은지에 대한 결론.

---

## 부록. 실행 메모 (작업자용)

### 폴더 구조

```
src/resnet18_prog_noise/
├── PLAN.md                이 문서
├── plot_plan.py           이 문서의 그림 5장
├── run_inference.py       2~5단계 실행 스크립트
├── plot_split.py          2·3·5단계 그림, crossover 표 출력
├── plot_stage4.py         4단계 그림, 최고 조합·DRR 이득 표 출력
├── weight_error.py        모델·매핑별 weight 오차 계산 (CPU)
├── plot_supp.py           reviewer 답변용 supplementary figure (figS_prog_noise_split.png)
├── figures/               그림 png
├── logs/                  chain_stage2.sh ~ chain_stage5.sh(예약 스크립트), 실행 로그 (git 제외)
└── results/               결과 xlsx, raw/ 아래에 반복별 csv (git 제외). pilot_A_3rep.csv, precalc_weight_error.csv
```

- 기존 파일은 수정하지 않는다. `densenet121.inference_dn.DenseNetInference`(저장 경로 지정, 반복별 저장·이어 돌리기)를 그대로 import하고 모델만 ResNet-18로 바꾼다.

### 실행 명령 (`src/`에서 실행)

```bash
# 이 문서의 그림
python -m resnet18_prog_noise.plot_plan

# 2단계: 조건 A, B 전체 (조건마다 10회)
nohup setsid resnet18_prog_noise/logs/chain_stage2.sh > resnet18_prog_noise/logs/chain_stage2.log 2>&1 &

# 조건 하나만 (기본값: Original, DRR-40% × naive, pDCM66, DCM, 10회)
python -m resnet18_prog_noise.run_inference --noise 0.25 0 1

# 3단계: 조건 R 전체
nohup setsid resnet18_prog_noise/logs/chain_stage3.sh > resnet18_prog_noise/logs/chain_stage3.log 2>&1 &

# 4단계: DRR 비율 5개 × 매핑 4개 중 새 조합 14개, 조건 13개 (인자 = 기다릴 3단계 chain의 pid)
nohup setsid resnet18_prog_noise/logs/chain_stage4.sh <pid> > resnet18_prog_noise/logs/chain_stage4.log 2>&1 &
python -m resnet18_prog_noise.weight_error

# 5단계: 조건 C 전체
nohup setsid resnet18_prog_noise/logs/chain_stage5.sh > resnet18_prog_noise/logs/chain_stage5.log 2>&1 &

# 4단계 그림 (기본 1개월)
python -m resnet18_prog_noise.plot_stage4
python -m resnet18_prog_noise.plot_stage4 --time "1 year"

# 2·3·5단계 그림 (끝나지 않은 조건은 빼고 그린다)
python -m resnet18_prog_noise.plot_split

# reviewer 답변용 supplementary figure
python -m resnet18_prog_noise.plot_supp
```

### 동작 메모

- 2절 그림의 데이터는 `z_data_processing/test_results_v4.xlsx`에서 읽는다. `results/final_paper/`의 xlsx에는 program noise 0인 행만 있다. S7 그림에서 읽은 값(Original DCM, + program noise, t = 1 s ≈ 86.9)이 이 파일의 ideal IO 행(86.87)과 맞는다.
- 그림의 색과 표식은 `src/densenet121/plot_stages.py`와 같다 (naive 회색 점선, pDCM 33% 파랑, pDCM 66% 노랑, DCM 초록).
- 반복 1회(9개 시점, ideal IO)는 35~40초다 (Original, naive·DCM, 3.3절 pilot에서 측정).
- 3.3절 pilot은 `InferenceModel.HWinference`를 직접 호출했고, 평균·표준편차만 `results/pilot_A_3rep.csv`에 옮겨 적었다.
- 그림은 모두 `results/raw/*.csv`(반복별 값)에서 그린다. `results/`는 저장소 최상위 `.gitignore`의 `results` 규칙으로 git에서 제외된다.
- 반복 하나가 끝날 때마다 `results/raw/*.csv`에 저장하고, 다시 실행하면 저장된 반복은 건너뛴다. 반복은 seed(42 + rep)에만 의존하므로 `--n-rep 30`으로 다시 실행하면 11~30번째만 돈다.
- 2단계의 조건 순서: 새 조건(A의 p = 0.25~1.5, B의 p = 0.25, 0.5) 먼저, 기존 S7 조건([0,0,1], [0,1,1], [1,1,1]) 재실행은 마지막.
- 4단계의 실행 순서: (1) DRR-20/60/80% × naive, DCM → (2) DRR-20/60/80% × pDCM 66% → (3) 모델 5개 × pDCM 33%. 각 차수가 13개 조건을 모두 돈다.
- 5단계의 실행 순서: p = 0.5, 1, 0, 0.25, 0.75, 1.5. [0, 0, 0]은 noise가 없어 10회가 모두 같은 값이다 (표준편차 0).
- 4단계 결과는 2·3단계와 같은 파일(`results/raw/*.csv`)에 모델 행으로 추가된다. `plot_split.py`는 Original과 DRR-40%만 읽는다.
- 3.4절의 계산은 `module.g_converter`와 `module.noise_pcm`을 직접 호출해 구했다 (aihwkit tile을 거치지 않음). 값은 `results/precalc_weight_error.csv`에 있다.
