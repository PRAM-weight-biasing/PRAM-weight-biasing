# ResNet-18 / CIFAR-10: stuck-at fault 실험

대상: 리뷰어 코멘트 15번 (stuck-at fault와 DRR-induced sparsity).

## 1. 이 실험으로 답하려는 질문

| # | 리뷰어 질문 | 답하는 단계 |
|---|---|---|
| Q1 | stuck-at-high, stuck-at-low 비율에 따라 DCM, DRR, hybrid의 정확도가 어떻게 변하는가? | 2단계 |
| Q2 | DCM pair의 한쪽 소자가 stuck되면 drift 상쇄가 깨지는가? (fault로 인한 손실이 시간에 따라 커지는가) | 2단계의 시간축 |
| Q3 | DRR이 남은 weight의 fault 민감도를 높이는가? | 2단계의 DRR 비율 비교 |
| Q4 | fault 분포(극성 혼합, 뭉친 fault)에 따라 결과가 달라지는가? | 3단계 |

2단계까지의 답 (근거는 6절의 2단계 결과):

- Q1: SA-high는 DCM 비율이 클수록 잘 버티고, SA-low는 반대로 naive가 잘 버틴다. 1%p 손실이 나는 비율은 SA-high 0.01~0.1%, SA-low 0.1% 이하~1.5%다. SA-high에서는 DCM + DRR(hybrid)이 가장 높다.
- Q2: SA-high 손실은 시간에 따라 커지지만 DCM에서 가장 덜 커지고(0.3%: 3.0 → 3.8%p, naive는 8.8 → 29.9%p), SA-low 손실은 DCM에서 시간에 따라 줄어든다.
- Q3: DRR 모델의 fault 손실은 대부분의 조건에서 Original보다 작다. 예외는 naive + SA-low 10% 이상의 장기 시점이다 (1~3%p 더 큼). 또한 DRR 체크포인트는 재학습 뒤 sparse하지 않다.

## 2. Fault 모델

| 항목 | 설정 |
|---|---|
| stuck-at-low (SA-low) | 소자가 G = 0.1 µS (= G_min)에 고정. RESET 상태에서 움직이지 않는 소자 |
| stuck-at-high (SA-high) | 소자가 G = 25 µS (= G_max)에 고정. SET 상태에서 움직이지 않는 소자 |
| fault 단위 | 소자 1개. G+와 G−를 따로 뽑는다 (weight 하나에 소자 2개) |
| fault 비율 f | 전체 소자 중 stuck된 소자의 비율. 모든 layer에 같은 f |
| 위치 | **무작위.** 소자마다 독립인 균일 난수 u를 하나 뽑아 u < f이면 stuck (모든 소자가 같은 확률 f) |
| stuck 소자의 programming noise | 적용하지 않는다 (값이 fault로 정해진다) |
| stuck 소자의 drift·read noise | 다른 소자와 같은 소자 모델을 따른다. SA-high는 ν(G_max) ≈ 0.024 |
| fault 보정 | 없음. fault 위치를 모르고 그대로 추론한다고 가정 |

- 반복(seed)마다 fault 위치를 새로 뽑는다. 10회 반복이면 서로 다른 무작위 배치 10개의 평균이다.
- 같은 seed에서는 f, fault 종류, 매핑, 모델이 달라도 같은 난수 u를 쓴다. f가 커지면 fault 집합이 기존 집합을 포함하고, 방법 간 비교는 같은 fault 위치에서 한다.
- SA-high의 ν 0.024는 DCM 계열이 쓰는 고정 alpha의 ν(0.024282)와 같은 값이다. 그래서 SA-high 소자 자체는 alpha로 정확히 보상되고, 상쇄가 깨지는 것은 pair의 상대 소자(약 10 µS, ν가 더 크다) 쪽이다.

## 3. Fault 비율 (제안)

### 3.1 사전 계산: fault만 있을 때의 weight 오차

weight → (G+, G−) → 소자의 f를 stuck 값으로 교체 → weight로 되돌려 상대 오차 ‖ΔW‖/‖W‖를 구했다 (t = 0, 다른 noise 없음, CPU 계산). 점선은 programming noise p = 1의 weight 오차다 (`resnet18_prog_noise/PLAN.md` 3.4절: naive 0.15, DCM 0.39).

![fault만 있을 때의 weight 상대 오차](figures/plan_weight_error.png)

- **SA-high는 naive가 가장 약하다.** f = 0.1%에서 naive 0.34, pDCM 33% 0.30, pDCM 66% 0.25, DCM 0.21이다. DCM의 오차는 모든 f에서 naive의 0.63배다.
- **SA-low는 반대로 DCM이 가장 약하다.** f = 1%에서 naive 0.10, pDCM 33% 0.20, pDCM 66% 0.32, DCM 0.45다. DCM의 오차는 naive의 4~5배다.
- 두 fault 모두 오차가 DCM 비율 순서(naive, pDCM 33%, pDCM 66%, DCM)로 변하고, 방향이 서로 반대다.
- 이유: naive는 대부분의 소자가 0.1 µS 근처에 있어 SA-low가 되어도 거의 변하지 않고, SA-high가 되면 24.9 µS가 변한다. DCM은 대부분의 소자가 약 10 µS에 있어 SA-low에서 약 10 µS, SA-high에서 약 15 µS가 변한다.
- 같은 f에서 SA-high / SA-low 오차의 비는 naive가 약 11배(f = 1%에서 1.08 / 0.10), DCM이 약 1.5배(0.68 / 0.45)다.
- 오차는 √f에 비례한다. programming noise p = 1과 같은 오차가 되는 f는 아래와 같다.

| | SA-high: 오차 0.15 | SA-high: 오차 0.39 | SA-low: 오차 0.15 | SA-low: 오차 0.39 |
|---|---|---|---|---|
| naive | 0.02% | 0.13% | 2.2% | 15% |
| DCM | 0.05% | 0.34% | 0.11% | 0.74% |

- DRR-20%, 40%, 60%의 오차는 Original의 0.92~1.11배로 거의 같다. 이 모델들의 정확도가 fault에 더 크게 떨어진다면 오차의 크기가 아니라 민감도 차이다.
- DRR-80%는 오차 자체가 크다. SA-high에서 Original의 1.24~1.33배, SA-low에서 DCM 1.3배, naive 1.0~1.1배다 (실험에는 넣지 않는다).
- 이 계산은 오차의 크기만 본다. stuck fault는 소수의 weight에 큰 오차가 몰리는 형태라, Gaussian programming noise와 같은 오차에서 정확도 손실이 같다는 보장은 없다. 1단계 pilot에서 확인한다.

### 3.2 수준

| fault | f (%) | 근거 |
|---|---|---|
| SA-high | 0.01, 0.03, 0.1, 0.3, 1, 3 | naive의 오차가 0.11 → 1.83, DCM이 0.07 → 1.15. p = 1 수준의 오차(0.15~0.39)가 0.02~0.34% 사이에 있다 |
| SA-low | 0.1, 0.3, 1, 3, 10, 20 | DCM의 오차가 0.14 → 1.84, naive가 0.03 → 0.45. DCM은 0.1~1%, naive는 2~15%에서 p = 1 수준이 된다 |
| 공통 | 0 | 모든 조건의 기준 |

- 0.1, 0.3, 1, 3%는 두 fault에 공통이라 같은 f에서 SA-high와 SA-low를 직접 비교할 수 있다.
- 로그 간격(1, 3, 10)이다. 오차가 √f에 비례하므로 한 칸마다 오차가 약 1.8배 커진다.
- 1단계 pilot 결과에 따라 양 끝 수준(SA-high 0.01%·3%, SA-low 0.1%·20%)은 조정한다.

## 4. Noise 조건

표기는 [prog, read, drift]다. **세 번째 값은 drift coefficient ν의 소자 간 변동(σ_ν)의 배율이고, 평균 drift는 0으로 두어도 항상 들어간다** (`src/module/noise_pcm.py`의 `sig_drift = sig_orig * drift_noise_scale`). drift 자체의 영향은 시간축(1 s와 1일·1개월·1년의 비교)에서 본다.

| 조건 | 내용 | 보는 것 |
|---|---|---|
| [0, 0, 0] | fault + 평균 drift | fault 단독의 영향 (t = 1 s), drift와 fault의 상호작용 (시간축) |
| [1, 1, 1] | + prog, read, ν 변동 | 모든 noise가 있을 때의 fault 영향 (S7의 combined 조건) |

- 두 조건 모두 S7의 조건과 같다.
- noise를 하나씩 나눈 조건([0, 0, 1], [1, 1, 0])은 넣지 않는다. 두 조건의 fault 손실이 다르게 나와 원인을 나눠 봐야 하면 추가한다.

## 5. 공통 설정

| 항목 | 값 |
|---|---|
| 네트워크 | ResNet-18 / CIFAR-10 (`model/pruned/`의 기존 체크포인트) |
| 모델 | 4개: Original, DRR-20%, 40%, 60% (lr 1e-4). DRR-80%는 넣지 않는다 |
| 매핑 | 4개: Naive + GDC, pDCM 33%, pDCM 66%, DCM |
| 방법 | 모델 × 매핑 16개 조합 전부 |
| 반복 횟수 | 10회, seed = 42 + rep (42~51). fault 위치도 같은 seed에서 정한다 |
| 시점 | 4개: 1 s, 1일, 1개월, 1년 (1단계의 f = 0 대조와 pilot은 S7과 같은 9개 시점) |
| conductance 범위 | G = [0.1, 25] µS |
| drift 보상 | naive는 GDC, DCM 계열은 고정 alpha = (1 + t/20)^0.024282 |
| IO | ideal |
| 소자 모델·매핑 | 논문과 동일: ν(G) `log_rev`, DCM 1개월 프로파일 |

## 6. 실험 단계

### 1단계. 구현 검증과 pilot

- f = 0에서 `resnet18_prog_noise`의 같은 seed 결과와 정확도가 같은지 확인한다 ([0, 0, 1], [1, 1, 1]).
- tile에서 읽은 weight의 오차가 3.1절의 계산과 같은지 확인한다.
- pilot: Original, naive·DCM, [0, 0, 0], 3회 반복, 3.2절의 모든 수준. 정확도가 변하는 구간이 수준 범위 안에 들어오는지 보고 양 끝 수준을 조정한다.

**결과: noise model 검증** (CPU, weight 수준. `verify_fault_model.py`)

- f = 0이면 기존 noise model과 bit 단위로 같다 (매핑 4개, noise [1, 1, 1]과 [0, 0, 0], programming과 1 s~1년의 drift).
- f > 0이어도 stuck 소자가 없는 pair의 weight는 f = 0과 bit 단위로 같다. fault를 넣어도 다른 소자의 noise 난수는 바뀌지 않는다.
- stuck 소자의 비율은 설정한 f와 같고, f가 커지면 기존 fault 집합을 포함한다. SA-low와 SA-high는 같은 f에서 같은 위치를 쓴다.
- aihwkit tile을 거친 ResNet-18에서도 f = 0의 weight가 기존 계산과 같고 (naive와 DCM, tile 21개, 1 s와 1개월), fault 직후의 weight 오차가 3.1절의 계산과 맞는다 (naive SA-high 0.1%: 0.347 vs 0.338, DCM SA-low 1%: 0.456 vs 0.454. fault 위치의 seed가 달라 생기는 차이다).

**결과: stuck pair 하나의 시간 변화** (weight 0인 pair에서 G− 소자가 stuck, noise 없음. 값은 layer 최대 weight 대비 오차)

| 매핑 | G− stuck | 상대 소자 G+ (µS) | t = 0 | 1일 | 1개월 | 1년 |
|---|---|---|---|---|---|---|
| naive | low | 0.10 | 0.000 | 0.000 | 0.000 | 0.000 |
| naive | high | 0.10 | −1.000 | −0.818 | −0.753 | −0.709 |
| pDCM 33% | low | 3.34 | 0.130 | 0.101 | 0.092 | 0.085 |
| pDCM 33% | high | 3.34 | −0.870 | −0.900 | −0.911 | −0.918 |
| pDCM 66% | low | 6.68 | 0.264 | 0.224 | 0.210 | 0.200 |
| pDCM 66% | high | 6.68 | −0.736 | −0.778 | −0.793 | −0.803 |
| DCM | low | 10.02 | 0.398 | 0.356 | 0.339 | 0.328 |
| DCM | high | 10.02 | −0.602 | −0.646 | −0.663 | −0.675 |

- DCM 계열은 고정 alpha로 보상한 뒤의 값이고, naive는 보상 전의 값이다 (naive의 GDC는 tile 전체의 출력으로 정해져서 pair 하나로는 계산할 수 없다).
- **DCM 계열에서 SA-high pair의 오차는 시간에 따라 커진다** (DCM −0.602 → −0.675, 1년에 12% 증가). stuck 소자는 alpha로 정확히 보상되는데 상대 소자는 ν가 더 커서 더 많이 줄어들기 때문이다. Q2에서 말한 "상쇄가 깨지는" 효과의 크기다.
- SA-low pair의 오차는 반대로 시간에 따라 줄어든다 (DCM 0.398 → 0.328). 남은 상대 소자가 alpha보다 빨리 drift한다.
- 정확도에서 이 차이가 보이는지는 2단계의 시간축에서 확인한다.

**결과: GPU에서 f = 0 대조** (`check_f0.py`)

- Original, naive와 DCM, noise [0, 0, 1]과 [1, 1, 1], 3회 반복, 9개 시점의 정확도 108개가 `resnet18_prog_noise`의 같은 seed 결과와 모두 같다 (최대 차이 0.000%p).

**결과: pilot** (Original, noise [0, 0, 0], 3회 반복)

![stage 1 pilot](figures/stage1_pilot.png)

- **3.2절의 수준이 정확도가 변하는 구간을 덮는다.** 두 fault 모두 가장 낮은 수준에서 손실이 0.5%p 미만이고, 가장 높은 수준에서 한 매핑 이상이 chance 수준(10%)에 닿는다. 수준은 그대로 쓴다.
- **유리한 매핑이 fault 종류에 따라 반대다** (3.1절의 예측과 같다).
  - SA-high: DCM이 높다. 1 s에서 0.3%는 naive 84.3% / DCM 90.0%, 1%는 39.5% / 77.1%다.
  - SA-low: naive가 높다. 1 s에서 3%는 naive 91.4% / DCM 73.3%, 10%는 81.1% / 18.3%다.
- 1 s에서 정확도가 1%p 떨어지는 f (인접 수준의 log 보간): SA-high는 naive 0.06%, DCM 0.11%. SA-low는 naive 1.5%, DCM 0.2%.
- **fault 손실의 시간 변화** (같은 매핑의 f = 0 대비 손실, 1 s → 1년):
  - SA-high: 두 매핑 모두 커진다. DCM 1%는 15.9 → 21.3%p, naive 0.3%는 8.8 → 28.2%p다. naive 쪽이 더 많이 커진다.
  - SA-low: 두 매핑 모두 줄어든다. DCM 3%는 19.7 → 11.7%p, naive 20%는 39.5 → 25.0%p다.
  - DCM의 방향은 위 stuck pair 표와 같다 (SA-high 오차는 커지고 SA-low 오차는 줄어든다).
- 3회 반복이라 중간 수준의 표준편차가 크다 (SA-high 1%에서 naive 9.5%p, DCM 7.0%p). 수치는 2단계의 10회 반복에서 확정한다.

### 2단계. fault 비율 split (Q1, Q2, Q3)

- 방법 16개(모델 4 × 매핑 4) × fault 2종(SA-high, SA-low) × 각 6수준 × noise 2조건. fault 위치는 무작위다.
- 볼 것:
  - f에 따른 정확도 (1 s, 1일, 1개월, 1년). 방법별로 f\*를 구한다: 같은 방법의 f = 0 대비 정확도가 1%p 떨어지는 f (인접한 두 수준을 log f로 보간).
  - 매핑: 같은 모델에서 pDCM 33%, pDCM 66%, DCM과 naive의 차이, 그 부호가 바뀌는 f (seed별 차이의 ±2 표준오차 기준). 3.1절의 예측은 SA-high에서 DCM 비율이 클수록 유리, SA-low에서 작을수록 유리다.
  - Q2: fault 손실 Δ(f, t) = 정확도(f = 0, t) − 정확도(f, t)가 시간에 따라 커지는지. DCM의 Δ가 naive보다 빨리 커지면 fault가 상쇄 조건을 깨는 것이다. [0, 0, 0]에서 본다.
  - DRR 비율: 같은 매핑에서 DRR-20%, 40%, 60%와 Original의 차이. f = 0에서의 차이(DRR의 이득)가 f가 커질 때 유지되는지, 줄어드는지 본다. 줄어들면 DRR이 fault 민감도를 높이는 것이다 (Q3).
    - DRR 모델은 sparse하지 않다. 재학습한 체크포인트(`FT_0.0001_50/best_model_param.pth`)에서 정확히 0인 weight는 DRR-20% 0.07%, 40% 0.07%, 60% 0.09%, 80% 0.29%다. pruning된 weight가 재학습에서 다시 0이 아닌 값이 됐고, 대신 작은 weight가 많다 (|w| / layer 최댓값 < 0.001인 비율: Original 2.6%, DRR-40% 22.6%, DRR-80% 42.7%).
    - 그래서 "0인 weight"와 "남은 weight"를 나눠 fault를 넣는 실험은 하지 않고, DRR 비율에 따른 정확도 변화로 답한다.
  - hybrid: fault 종류와 f마다 가장 높은 (매핑, DRR 비율) 조합. pDCM·DCM + DRR을 DCM 단독, DRR 단독(naive)과 비교한다.
  - noise와의 관계: fault 손실이 [0, 0, 0]과 [1, 1, 1]에서 같은지 (손실이 더해지는지, 더 커지는지).
- 그림 (`plot_stage2.py`): 모델별 정확도 `stage2_accuracy_*.png`, 매핑별로 DRR 비율을 비교한 정확도 `stage2_accuracy_by_drr_*.png`, 1년 시점의 매핑 × DRR 비율 `stage2_1year_mapping_x_drr.png`, Naive + GDC 대비 차이 `stage2_diff_vs_naive_*.png`, Original 대비 DRR의 차이 `stage2_drr_noise*.png`, 매핑 × 모델 정확도 지도 `stage2_best_noise*.png`, 시점에 따른 fault 손실 `stage2_loss_vs_time.png`.

**결과: fault 비율에 따른 정확도 (Q1)** (Original. DRR 모델은 `stage2_accuracy_drr20.png`, `_drr40.png`, `_drr60.png`)

![Original: fault 비율에 따른 정확도](figures/stage2_accuracy_original.png)

- **유리한 매핑이 fault 종류에 따라 반대다.** noise [0, 0, 0]에서 SA-high는 DCM 비율이 클수록, SA-low는 작을수록 정확도가 높다 (3.1절의 예측과 같다).
  - SA-high 1%, 1 s: naive 37.1%, pDCM 33% 52.3%, pDCM 66% 66.2%, DCM 76.4%.
  - SA-low 10%, 1 s: naive 79.0%, pDCM 33% 67.2%, pDCM 66% 39.5%, DCM 16.6%.
- **noise [1, 1, 1]에서는 f = 0에서 이미 naive가 가장 높다** (1 s: naive 91.5%, DCM 86.2%). 그래서 SA-high에서도 낮은 f에서는 naive가 높고, f가 커지면 순서가 뒤집힌다.
  - 1 s: f = 0.3%에서 네 매핑이 같아지고(81.1~81.6%), 1%에서 naive 34.8%, DCM 64.6%다.
  - 1년: 0.3%부터 DCM 계열이 높다 (naive 51.5%, pDCM 66% 69.8%, DCM 67.0%).
- SA-low는 [1, 1, 1]의 모든 f와 시점에서 naive가 가장 높다.
- [0, 0, 0]의 1년에서는 SA-low여도 f ≤ 1%까지 pDCM 66%와 DCM이 naive보다 4~7%p 높다 (drift에서 얻는 이득이 fault 손실보다 크다). 3%에서 pDCM 66%는 naive와 같고 DCM은 4.3%p 낮으며, 10%부터는 둘 다 naive보다 낮다.

**결과: f\*** (Original. 같은 방법의 f = 0 대비 정확도가 1%p 떨어지는 stuck 소자 비율, %. 전체는 `results/stage2_fstar.csv`)

| noise | fault | 시점 | Naive + GDC | pDCM 33% | pDCM 66% | DCM |
|---|---|---|---|---|---|---|
| [0, 0, 0] | SA-high | 1 s | 0.047 | 0.062 | 0.096 | 0.11 |
| [0, 0, 0] | SA-high | 1년 | 0.031 | 0.028 | 0.073 | 0.10 |
| [0, 0, 0] | SA-low | 1 s | 1.3 | 0.60 | 0.33 | 0.19 |
| [0, 0, 0] | SA-low | 1년 | 1.5 | 0.31 | 0.39 | 0.27 |
| [1, 1, 1] | SA-high | 1 s | 0.039 | 0.039 | 0.053 | 0.082 |
| [1, 1, 1] | SA-high | 1년 | 0.011 | 0.011 | 0.023 | 0.033 |
| [1, 1, 1] | SA-low | 1 s | 1.1 | 0.46 | 0.20 | 0.11 |
| [1, 1, 1] | SA-low | 1년 | 0.52 | 0.29 | 0.17 | < 0.1 |

- SA-high는 0.01~0.1%, SA-low는 0.1% 이하~1.5%에서 1%p 손실이 난다. 같은 매핑에서 SA-high의 f\*가 SA-low보다 작고, 그 비는 naive가 약 30~50배, DCM이 약 1.3~3배다.
- f\*는 각 방법의 f = 0이 기준이다. [1, 1, 1]에서 f = 0의 정확도 자체가 매핑마다 다른 것은 반영하지 않는다.
- noise가 있으면 같은 f의 fault 손실이 더 크다. 1 s의 손실을 [0, 0, 0] → [1, 1, 1]로 비교하면 SA-high 1%에서 naive 55.9 → 56.7%p, DCM 16.7 → 21.6%p, SA-low 3%에서 naive 1.9 → 2.5%p, DCM 21.9 → 31.6%p다. noise의 손실과 fault의 손실이 단순히 더해지는 것보다 크고, DCM에서 차이가 크다.
- DRR 모델의 f\*는 대부분 Original의 0.8~1.8배다. naive의 SA-low 1년([0, 0, 0])만 Original 1.5%, DRR 0.64~0.78%로 절반 수준이다.

**결과: Naive + GDC 대비 차이** (Original, 같은 seed끼리의 차이)

![Original: Naive + GDC 대비 정확도 차이](figures/stage2_diff_vs_naive_original.png)

- [1, 1, 1], SA-high, 1 s의 DCM − naive: f ≤ 0.1%에서 −5.4 ~ −4.4%p, 0.3%에서 −0.1 ± 1.3%p, 1%에서 +29.8 ± 2.7%p. 부호가 바뀌는 f는 약 0.3%다.
- 같은 조건의 1년: 0.1%에서 −0.5 ± 4.0%p, 0.3%에서 +15.5 ± 3.7%p. 부호가 바뀌는 f가 약 0.1%로 내려온다.
- [1, 1, 1], SA-low, 1 s의 DCM − naive는 0.1%에서 −6.0%p, 1%에서 −14.2%p, 3%에서 −34.4%p다. pDCM 33%는 같은 수준에서 −1.7, −2.6, −4.5%p로 naive에 가깝다.
- 두 fault 모두에서 pDCM은 naive와 DCM의 사이에 DCM 비율 순서대로 놓인다.

**결과: fault 손실의 시간 변화 (Q2)** (Original, noise [0, 0, 0]. 손실 = 같은 방법의 f = 0 대비)

![시점에 따른 fault 손실](figures/stage2_loss_vs_time.png)

- **SA-high의 손실은 모든 매핑에서 시간에 따라 커지지만, DCM 비율이 클수록 덜 커진다.** 0.3%에서 1 s → 1년: naive 8.8 → 29.9%p, pDCM 33% 6.2 → 11.5%p, pDCM 66% 4.4 → 5.8%p, DCM 3.0 → 3.8%p.
- **SA-low의 손실은 DCM과 pDCM 66%에서 시간에 따라 줄어든다.** 3%에서 DCM 21.9 → 13.1%p, pDCM 66% 9.5 → 7.8%p. naive는 변하지 않고(1.9 → 1.5%p), pDCM 33%는 커진다(4.0 → 9.0%p).
- 즉 fault가 상쇄 조건을 깨서 손실이 시간에 따라 불어나는 현상은 DCM과 pDCM 66%에서 작다. 1단계의 stuck pair 표에서 본 SA-high pair 오차의 증가(1년에 12%)는 정확도로는 0.8%p(3.0 → 3.8%p)다.
- 손실이 시간에 따라 크게 커지는 매핑은 naive(SA-high)와 pDCM 33%(두 fault)다. 둘 다 f = 0의 정확도가 drift로 떨어지는 매핑이다 (1년에 naive 85.7%, pDCM 33% 88.3%, pDCM 66% 92.3%, DCM 93.1%). pDCM 33%에서는 fault의 weight 오차 자체는 시간에 따라 커지지 않으므로(아래 해석의 그림), fault가 없어도 있는 drift 오차(1년에 0.13)가 더해져서 손실이 커지는 것이다.
- [1, 1, 1]에서도 방향이 같다. SA-high 0.3%: naive 10.3 → 29.8%p, DCM 5.1 → 7.6%p. SA-low 3%: DCM 31.6 → 22.9%p.

**결과: DRR 비율 (Q3)** (noise [1, 1, 1]. [0, 0, 0]은 `stage2_drr_noise000.png`)

![Original 대비 DRR 모델의 정확도 차이](figures/stage2_drr_noise111.png)

- **DRR 모델이 fault에 더 민감하다는 결과는 나오지 않았다.** 같은 매핑의 Original과 비교한 1,248개 조건(매핑 4 × DRR 3 × noise 2 × 시점 4 × fault 수준 13) 중 728개에서 DRR이 높고 234개에서 낮다 (± 2 SEM 기준).
- 낮은 234개는 두 종류다.
  - [0, 0, 0]의 낮은 f에서 −0.5 ~ −0.7%p. S/W 정확도의 차이가 그대로 보이는 것이다 (noise가 없어 반복 간 변동이 거의 없다).
  - naive의 SA-low 10~20%에서 −1 ~ −2%p. [1, 1, 1]에서 DRR이 낮은 22개는 전부 naive다.
- **같은 모델의 f = 0 대비 손실도 DRR 쪽이 작다.** [1, 1, 1], 1 s 기준으로 Original / DRR-20% / 40% / 60% 순서:
  - SA-high 1%: DCM 21.6 / 15.1 / 16.2 / 17.5%p, naive 56.7 / 39.9 / 42.4 / 45.8%p.
  - SA-low 3%: DCM 31.6 / 24.0 / 23.4 / 26.6%p, naive 2.5 / 2.5 / 2.3 / 2.6%p.
- DRR 비율이 클수록 손실이 조금씩 커지지만 60%도 Original보다 작다.
- **예외는 naive + SA-low의 장기 시점이다.** 1년, SA-low 10%의 손실이 [0, 0, 0]에서 Original 12.5%p, DRR 15.5~15.7%p, [1, 1, 1]에서 15.2%p, 16.6~17.1%p다. DRR이 f = 0에서 갖는 이득(+2~3%p)이 f ≥ 10%에서 없어진다.
- DRR의 영향이 매핑의 영향보다 훨씬 작은 이유는 아래 해석에 정리했다.

**결과: 매핑 × DRR 조합 (hybrid)** (noise [1, 1, 1]. [0, 0, 0]은 `stage2_best_noise000.png`)

![매핑 × 모델의 평균 정확도](figures/stage2_best_noise111.png)

- **SA-high에서는 DCM 계열과 DRR의 이득이 더해진다.** 1%에서 DCM + DRR-20%가 가장 높다 (1 s 72.0%, 1년 53.2%). DCM 단독은 64.6%, 40.7%, DRR 단독(naive + DRR-20%)은 51.2%, 18.1%다.
- SA-high 0.3%는 pDCM 66% + DRR-20%가 가장 높고 (83.7%, 73.2%), 0.1% 이하는 naive 계열이 가장 높다.
- **SA-low에서는 모든 수준에서 naive 계열이 가장 높다.** DCM 계열 자체가 SA-low에 약해서 DRR을 더해도 naive보다 낮다 (3%, 1년: naive + DRR-60% 80.6%, DCM + DRR-20% 60.5%).
- [0, 0, 0]에서는 SA-high 0.1%, 0.3%, 1%에서 모두 DCM이 가장 높고 (1%: DCM + DRR-20% 79.6%, 75.6%), SA-low는 naive가 가장 높다. SA-low 1%의 1년만 pDCM 66%가 가장 높다 (89.8%).
- [1, 1, 1]의 SA-high 0.3% 이상에서 가장 높은 DRR 비율은 20%이고, 같은 매핑의 DRR-40%와의 차이는 0.5~2.3%p다.

### 해석: DCM은 왜 SA-high에 강하고, DRR은 왜 영향이 작은가

fault가 만드는 weight 오차를 tile에서 직접 읽어 확인했다 (`analyze_weight_error.py`. 추론과 같은 코드로 analog 모델을 만들고, 보상 계수 alpha를 곱한 weight를 fault가 없는 경우와 비교. noise [0, 0, 0], seed 42).

![fault가 만드는 weight 오차의 시간 변화](figures/stage2_weight_error_vs_time.png)

**DCM이 SA-high에 강한 이유**

- **stuck 소자 하나가 만드는 오차가 작다.** SA-high는 소자를 25 µS로 고정한다. naive는 대부분의 소자가 0.1 µS에 있어 24.9 µS가 변하고, DCM은 약 10 µS에 있어 약 15 µS만 변한다. weight로는 layer 최대 weight의 1.0배와 0.6배다 (1단계의 stuck pair 표).
- 그래서 같은 f에서 weight 오차가 DCM이 naive의 0.63배다 (SA-high 0.3%, 1 s: naive 0.590, pDCM 33% 0.518, pDCM 66% 0.445, DCM 0.371).
- **이 오차의 차이가 정확도의 차이를 그대로 설명한다.** 오차는 √f에 비례하므로, 같은 오차가 되는 f는 (오차 비)⁻²배다. [0, 0, 0], 1 s에서 naive 대비 예측과 실측:

| | pDCM 33% | pDCM 66% | DCM |
|---|---|---|---|
| 예측: (weight 오차 비)⁻² | 1.3배 | 1.8배 | 2.6배 |
| 실측: 같은 손실(1, 5, 30%p)이 나는 f의 비 | 1.3~1.4배 | 1.9~2.1배 | 2.2~2.7배 |

- **시간이 지나면 차이가 더 벌어진다. naive에서는 GDC가 stuck 소자의 오차를 증폭하기 때문이다.**
  - SA-high 소자(25 µS)는 ν가 0.024로 작아서 1년에 0.71배로만 줄어든다. 정상 소자는 더 빨리 줄어들어, GDC가 1년에 출력을 2.05배로 키운다 (SA-high 0.3%에서 tile 평균 alpha의 실측값. fault가 없으면 2.15배).
  - 그 결과 stuck 소자의 오차는 0.71 × 2.05 ≈ 1.46배가 된다. 실제로 naive의 weight 오차가 0.590 → 0.881로 1.49배 커진다.
  - DCM 계열의 고정 alpha(1년에 1.41배)는 SA-high 소자의 drift를 정확히 상쇄한다 (0.71 × 1.41 = 1.0). 오차는 0.371 → 0.415로 1.12배만 커진다.
  - 1년의 오차 비는 0.415 / 0.881 = 0.47이고 예측되는 f의 비는 4.5배다. 실측은 3.8~3.9배다 (5%p, 30%p 손실 기준).
- **SA-low에서는 같은 이유로 반대가 된다.** SA-low는 소자를 0.1 µS로 고정하는데, naive의 소자는 대부분 이미 0.1 µS라서 변하지 않고 DCM의 소자는 약 10 µS를 잃는다. SA-low 3%의 weight 오차는 naive 0.175, DCM 0.774다.
- 다만 SA-low에서는 weight 오차만으로 정량적으로 맞지 않는다. 오차 비로 예측한 DCM의 f는 naive의 0.05배인데 실측은 0.15~0.26배다. DCM은 오차의 크기에 비해 SA-low를 3~5배 더 견딘다. 이유는 확인하지 않았다.

**DRR의 영향이 작은 이유**

- **stuck 소자의 오차 크기는 그 weight의 값이 아니라 layer의 최대 weight로 정해진다.** conductance 범위가 layer의 최대 weight에 맞춰져 있어서, stuck 소자 하나는 어떤 weight에 걸리든 최대 weight의 일정 비율(naive SA-high 1.0배, DCM SA-high 0.6배)만큼 오차를 만든다.
- 따라서 network의 상대 오차는 √(2f) × (최대 weight / weight의 rms)다. 이 비가 Original 7.95, DRR-20% 7.43, DRR-40% 7.88, DRR-60% 8.16으로 거의 같다 (Original 대비 0.93, 0.99, 1.03배).
- tile에서 읽은 fault 오차도 같은 비율이다 (naive, SA-high 0.3%, 1 s: Original 0.590, DRR-20% 0.551, DRR-40% 0.588, DRR-60% 0.611). **DRR은 fault가 만드는 오차의 크기를 바꾸지 않는다.**
- **DRR이 줄이는 것은 drift 오차이고, 그 크기가 fault 오차보다 훨씬 작다.** fault가 없을 때의 1년 drift 오차가 naive에서 Original 0.176, DRR 0.150~0.153이다. 줄어드는 양(0.02~0.03)이 SA-high 0.3%의 fault 오차(0.59~0.88)의 3~4%다. DCM은 drift 오차가 원래 0.004라서 DRR이 줄일 것이 없다.
- DRR 체크포인트가 sparse하지 않다는 점도 같은 방향이다. "남은 weight에 중요도가 몰린다"는 전제가 성립하지 않는다.
- **정확도로 보면 DRR은 곡선을 f 방향으로 1.1~1.3배 옮긴다** (같은 손실이 나는 f의 Original 대비 비, 전 조건의 중앙값: DRR-20% 1.16~1.28배, DRR-40% 1.08~1.22배, DRR-60% 1.09~1.16배). 매핑의 영향(SA-high에서 DCM 2.2~2.7배, SA-low에서 0.15~0.26배)보다 훨씬 작다.
  - 급락 구간에서 DRR이 5~17%p 높게 보이는 것은 곡선의 기울기가 커서다. f로는 1.1~1.3배의 차이다.
  - DRR-20%의 이동 중 1.15배는 위의 오차 비(0.93배)로 설명된다. DRR-40%, 60%는 오차가 Original과 같거나 큰데도(예측 1.01배, 0.94배) 1.1~1.2배를 더 견딘다. 이 부분의 이유는 확인하지 않았다.

### 3단계. fault 분포 (Q4)

- **극성 혼합**: SA-high : SA-low = 1 : 1, 전체 f = 0.1, 0.3, 1, 3%. 손실이 두 fault를 따로 넣었을 때의 합과 같은지 본다.
- **뭉친 fault (선택)**: output line 하나의 G+ (또는 G−) 소자 전체가 stuck. line을 확률 f로 무작위로 뽑아 소자 기준 기대 비율을 f로 맞춘다. SA-high 0.1, 1% / SA-low 1, 10%. 같은 f의 무작위 fault(2단계)와 비교한다.
- 방법 16개, noise [1, 1, 1] (2단계의 같은 f와 비교한다).

## 7. 결정 사항

| 항목 | 현재 안 | 대안 |
|---|---|---|
| SA-high 수준 | 0.01, 0.03, 0.1, 0.3, 1, 3% (pilot: 3%에서 naive 10%, DCM 36%. 유지) | 3% 제외 |
| SA-low 수준 | 0.1, 0.3, 1, 3, 10, 20% (pilot: 20%에서 naive 54%, DCM 10%. 유지) | naive가 chance에 닿는 것까지 보려면 30% 추가 |
| noise 조건 | [0,0,0], [1,1,1] | [0,0,1], [1,1,0]을 더한 2 × 2 |
| 시점 | 1 s, 1일, 1개월, 1년 | S7과 같은 9개 시점 |
| SA-low 값 | 0.1 µS (= G_min) | 0 µS (open). 차이는 전체 범위의 0.4% |
| SA-high 소자의 drift | 소자 모델의 ν(G_max) ≈ 0.024 | drift 없음 (ν = 0). DCM의 고정 alpha가 이 소자를 과보상하게 된다 |
| fault 보정 | 없음 | pair의 상대 소자를 다시 programming해서 보정 (fault 위치를 안다고 가정) |
| 극성 혼합 비율 | 1 : 1 | 문헌의 측정 비율 (인용할 문헌 확인 필요) |
| 뭉친 fault의 단위 | output line (행) | input line (열) 추가 |
| 방법 | 모델 4개 × 매핑 4개 = 16개 | DRR-80% 추가 (20개), 또는 S7과 같은 6개 (Original, DRR-40% × Naive + GDC, pDCM 66%, DCM) |
| fault 위치 | 소자별 독립 무작위 (2·3단계 공통) | 뭉친 fault는 3단계의 선택 항목으로만 |
| 반복 횟수 | 10회 | 30회 |
| IO | ideal | non-ideal(DAC 7 / ADC 9 bit) 추가 |

## 8. 최종 산출물

1. SA-high, SA-low 비율에 따른 정확도 그림과 방법별 f\* (1%p 손실 기준).
2. fault 종류별로 어느 매핑이 유리한지 정리 (weight 오차 그림이 근거).
3. fault 손실의 시간 변화 (DCM의 상쇄 조건이 fault로 깨지는지에 대한 답).
4. DRR이 fault 민감도를 높이는지에 대한 결론 (DRR 비율 비교).
5. fault 종류·수준별로 가장 높은 (pDCM 비율, DRR 비율) 조합.
6. fault 분포(극성 혼합, 뭉친 fault)에 따른 차이.

### Supplementary figure (리뷰어 코멘트 15)

![Supplementary figure: stuck-at faults](figures/figS_stuck_fault.png)

구성 (`plot_supp.py`. 2단계 결과만 사용. 방법 이름과 색은 본문 Fig. 7, DRR 비율의 색은 Fig. 6과 같다):

| 패널 | 내용 | 답하는 질문 |
|---|---|---|
| (a), (d) | 1개월 정확도 vs stuck 소자 비율, drift만 (noise [0, 0, 0]) | DCM, DRR, hybrid의 fault별 거동 |
| (b), (e) | 같은 그림, 모든 noise (noise [1, 1, 1], Fig. S7의 "+ program noise" 조건) | 실제 조건에서도 같은지 |
| (c), (f) | DRR 비율별 1개월 정확도 (실선 = Naive + GDC, 점선 = DCM, 모든 noise) | DRR이 fault 민감도를 높이는지 |

- 윗줄은 stuck-at-high, 아랫줄은 stuck-at-low다. 선은 10회 반복(매번 새 무작위 위치)의 평균이다.
- 방법: Original = Naive + GDC, DRR = Naive + GDC + DRR-40%, DCM, DCM+DRR = DCM + DRR-40%, pDCM+DRR = pDCM 66% + DRR-40%.
- fault 손실의 시간 변화(DCM의 상쇄가 fault로 깨지는지)는 이 그림에 넣지 않았다. `stage2_loss_vs_time.png`와 2단계 결과의 수치로 답한다.
- fault 분포는 무작위 배치 한 가지다. 극성 혼합(3단계)을 돌리면 패널을 추가한다.

Caption:

> **Fig. S#. Inference accuracy of ResNet-18 (CIFAR-10) under stuck-at faults.** A given percentage of the PCM cells is fixed at G_max = 25 µS (stuck-at-high, **a–c**) or at G_min = 0.1 µS (stuck-at-low, **d–f**). Faulty cells are chosen at random, independently for the two devices of each differential pair, and no fault-aware correction is applied. Each point is the accuracy at 1 month, averaged over 10 random fault placements. **(a, d)** Accuracy versus the percentage of stuck cells with drift only (no programming noise, read noise or drift-coefficient variation). **(b, e)** Same as (a, d) with programming noise, read noise and drift-coefficient variation included. **(c, f)** Accuracy for DRR pruning ratios of 20, 40 and 60% with Naive + GDC (solid lines) and DCM (dashed lines), under the conditions of (b, e). In (a, b, d, e), Original denotes Naive + GDC without DRR, DRR uses a pruning ratio of 40%, and pDCM uses a DCM ratio of 66%. The dashed horizontal line (Baseline) is the software accuracy (93.07%).

---

## 부록. 실행 메모 (작업자용)

### 폴더 구조

```
src/resnet18_stuck_fault/
├── PLAN.md                  이 문서
├── weight_error_fault.py    3.1절의 계산과 그림 (CPU)
├── noise_fault.py           FaultNoiseModel (TestNoiseModel + stuck 소자)
├── run_inference.py         단계별 추론 실행
├── verify_fault_model.py    1단계: noise model 검증 (CPU)
├── check_f0.py              1단계: GPU에서 f = 0 결과를 resnet18_prog_noise의 같은 seed 결과와 비교
├── plot_pilot.py            1단계: pilot 그림
├── plot_stage2.py           2단계: 그림과 f* 표 (10회가 다 찬 조건만 그린다. 실행 중에도 돌릴 수 있다)
├── analyze_weight_error.py  2단계 해석: fault가 만드는 weight 오차의 시간 변화 (CPU, 약 40분)
├── plot_supp.py             리뷰어 코멘트 15의 supplementary figure (figures/figS_stuck_fault.png)
├── figures/                 그림 png
├── logs/                    chain_stage1.sh, chain_stage2.sh(예약 스크립트), 실행 로그
└── results/                 2단계 결과 xlsx, raw/ 아래에 반복별 csv, precalc_weight_error.csv (git 제외)
    └── stage1/              1단계 결과 (9개 시점)
```

### 실행 명령 (`src/`에서 실행)

```bash
# 3.1절의 계산과 그림
python -m resnet18_stuck_fault.weight_error_fault

# 1단계: noise model 검증 (CPU)
python -m resnet18_stuck_fault.verify_fault_model

# 1단계: GPU f = 0 대조 + pilot (인자 = 끝나기를 기다릴 chain의 pid)
nohup setsid resnet18_stuck_fault/logs/chain_stage1.sh <pid> > resnet18_stuck_fault/logs/chain_stage1.log 2>&1 &
python -m resnet18_stuck_fault.check_f0
python -m resnet18_stuck_fault.plot_pilot

# 2단계 그림과 f* 표 (results/stage2_fstar.csv)
python -m resnet18_stuck_fault.plot_stage2

# 2단계 해석: 보상 후 weight 오차 (results/analysis_weight_error_vs_time.csv)
python -m resnet18_stuck_fault.analyze_weight_error

# supplementary figure (figures/figS_stuck_fault.png)
python -m resnet18_stuck_fault.plot_supp

# 2단계 전체 (방법 16개, noise 2조건, 4개 시점. 인자 = 끝나기를 기다릴 pid, 없으면 바로 시작)
nohup setsid resnet18_stuck_fault/logs/chain_stage2.sh > resnet18_stuck_fault/logs/chain_stage2.log 2>&1 &

# 조건 하나 (--levels는 stuck 소자의 %, 0은 fault 없음. --times는 초 단위, 생략하면 9개 시점. 10회)
python -m resnet18_stuck_fault.run_inference --noise 1 1 1 --fault high --levels 0 0.01 0.03 0.1 0.3 1 3 \
    --models original drr20 drr40 drr60 --times 1 86400 2592000 31104000
python -m resnet18_stuck_fault.run_inference --noise 1 1 1 --fault low --levels 0.1 0.3 1 3 10 20 \
    --models original drr20 drr40 drr60 --times 1 86400 2592000 31104000
python -m resnet18_stuck_fault.run_inference --noise 1 1 1 --fault mix --levels 0.1 0.3 1 3 \
    --models original drr20 drr40 drr60 --times 1 86400 2592000 31104000
```

### 구현 메모

- aihwkit 0.9.2의 inference tile은 programming 뒤에 weight만 저장하고, drift를 적용할 때마다 weight → conductance로 다시 변환한다 (`aihwkit/simulator/tiles/inference.py`의 `programmed_weights`, `apply_drift_noise`). 소자별 상태가 남지 않으므로, stuck 소자가 있는 pair는 (G+, G−)와 ν를 `drift_noise_parameters`에 같이 넣어 두고 소자별로 따로 drift시킨다.
- fault가 없는 pair는 기존 계산을 그대로 탄다. f = 0에서 기존 결과와 같아야 하고, noise 난수도 f와 무관하게 같아야 한다. fault 위치의 난수는 별도의 generator(seed = 42 + rep, tile 순서)로 뽑는다.
- `TestNoiseModel`을 상속해 `apply_programming_noise`, `apply_drift_noise`를 바꾸고, `InferenceModel._SetConfig`를 상속한 클래스에서 noise model만 교체한다. `module/`의 기존 파일은 수정하지 않는다.
- stuck 소자의 ν와 read noise 난수는 전역 난수 상태를 저장했다가 되돌리는 구간 안에서 뽑는다. 그래서 fault가 없는 소자의 난수 순서가 f와 무관하다.
- 결과 파일 이름은 기존 형식 뒤에 `_fault-{low|high|mix}-{f %}`가 붙는다. f = 0은 fault 종류와 무관하게 `_fault-none-0` 하나다.
- 1단계 결과(9개 시점)는 `results/stage1/`에, 2단계 결과(4개 시점)는 `results/`에 둔다. 한 폴더에는 한 가지 시점 구성만 저장할 수 있다.
- 시점마다 seed를 다시 고정하므로, 한 시점의 정확도는 다른 시점을 같이 돌리는지와 무관하다. 4개 시점으로 돌린 4개 조건(naive·DCM, [0, 0, 0] SA-high 1%와 [1, 1, 1] f = 0, rep 0)이 9개 시점 결과와 일치했다.
- 반복별 저장과 이어 돌리기는 `densenet121.inference_dn.DenseNetInference`의 방식을 쓴다.
- 2단계의 실행 순서: (1) S7의 6개 방법(Original, DRR-40% × naive, pDCM 66%, DCM) → (2) DRR-20/60% × naive, pDCM 66%, DCM → (3) 모델 4개 × pDCM 33%. 각 묶음 안에서 noise [0, 0, 0], [1, 1, 1] 순서.
- DRR 재학습에 mask가 없다는 것은 체크포인트의 0 비율(위 수치)과 `tests/retrain_model_resnet.py`에 mask 코드가 없는 것으로 확인했다.
- 3.1절의 수치는 `results/precalc_weight_error.csv`에 있다 (모델 5개 × 매핑 4개 × fault 2종 × 10수준, fault 위치 seed 0).
