# DenseNet-121 / CIFAR-10 일반화 실험

대상: 리뷰어 코멘트 5번(더 깊은 네트워크로의 확장성, DRR의 손익)과 6번(아키텍처 일반화, 동일한 pDCM 비율·DRR pruning 비율의 유효성)

## 1. 이 실험으로 답하려는 질문

| # | 질문 | 답하는 단계 |
|---|---|---|
| Q1 | DCM / pDCM의 이득이 DenseNet-121에서도 유지되는가? | 3·5단계 |
| Q2 | DRR(pruning + 재학습)이 깊고 weight가 적은 네트워크에서도 이득인가, 아니면 정확도 손실이 더 큰가? | 1·2단계 |
| Q3 | ResNet-18의 최적값(pruning 0.6, pDCM 33/66)이 그대로 유효한가? | 2·4단계 |
| Q4 | hybrid(pDCM + DRR)의 정확도–전력 trade-off가 같은 경향인가? | 4·5·6단계 |

한계: 데이터셋이 여전히 CIFAR-10이므로 5번의 "more complex tasks"에는 답하지 못한다. 답변서에 한계로 명시한다.

## 2. 원칙

- **기존 파일은 수정하지 않는다.** 새 파일은 모두 `src/densenet121/` 안에만 만든다.
- 기존 코드는 import해서 그대로 쓴다: `module.inference.InferenceModel`, `module.g_converter`, `module.noise_pcm`, `module.get_power`, `module.myModule`.
- 소자 모델·매핑은 ResNet-18과 완전히 동일하게 둔다: ν(G) `log_rev`, DCM 1개월 프로파일 계수, α = (1+t/20)^0.024282, G = 0.1~25 µS.
- 결과와 체크포인트도 이 폴더 안에 저장한다. 기존 `InferenceModel`은 `../results/`에 네트워크 이름 없이 저장하므로, 그대로 쓰면 같은 조건의 ResNet-18 결과 파일을 덮어쓴다. 저장 경로를 override해서 막는다.

## 3. 공통 설정

| 항목 | 값 |
|---|---|
| 반복 횟수 | 10회, seed = 42 + rep |
| 시점 | 9개: 1 s, 1 min, 100 s, 1 h, 1 day, 1개월, 1년, 3년, 1e9 s |
| conductance 범위 | G = [0.1, 25] µS |
| 노이즈 [prog, read, drift] | [0, 0, 1] (5단계에서만 drift 값을 바꾼다) |
| drift 보상 | GDC on |
| IO | ideal, non-ideal(DAC 7 bit / ADC 9 bit) 두 조건 모두 |
| DRR 모델의 fine-tuning lr | 1e-4로 고정 |
| 매핑 표기 | naive, pDCM33(`distortion_f = 2/3`), pDCM66(`distortion_f = 1/3`), DCM(`distortion_f = 0`) |

non-ideal IO에는 랜덤 노이즈가 없고 양자화와 클리핑만 있다. conv 층은 aihwkit GPU 버그를 피하기 위해 explicit unfold로 계산한다 (5절).

## 4. 실험 단계와 결과

### 1단계. DRR 모델 생성

- 사전학습 DenseNet-121(94.06%)에 layer별 L1 unstructured pruning: p ∈ {0.2, 0.4, 0.6, 0.8}.
- 재학습은 ResNet-18과 동일: Adam, weight decay 5e-4, ReduceLROnPlateau(patience 5), BN 고정(γ·β와 running 통계 모두), 50 epoch, batch 200, 마스크 없음.
- lr ∈ {1e-4, 5e-5, 1e-5} → 총 12개 모델.
- 대조 모델 1개: pruning 없이(p = 0) 같은 재학습만 한 모델, lr 1e-4. DRR의 이득이 pruning에서 오는지 재학습에서 오는지 가르기 위한 것이다.

**결과** (S/W 정확도 %, vanilla 94.06. 재학습 후 값은 50 epoch 중 best)

| pruning | pruning 직후 | lr 1e-4 | lr 5e-5 | lr 1e-5 |
|---|---|---|---|---|
| 0 (대조) | 94.06 | 93.74 | — | — |
| 0.2 | 94.05 | 93.94 | 94.01 | 94.00 |
| 0.4 | 93.32 | 93.74 | 93.84 | 93.97 |
| 0.6 | 85.17 | 93.69 | 93.58 | 93.71 |
| 0.8 | 30.88 | 90.68 | 93.37 | 92.71 |

재학습 후 0으로 남는 weight는 2.0~5.1%다.

### 2단계. DRR 평가와 최적 pruning 비율

- naive 매핑. ideal IO가 ResNet-18 Fig. 5와 같은 조건이다.
- 대상: vanilla + DRR 12개 모델 + 대조 모델(p = 0, lr 1e-4).
- ideal IO는 13개 모델을 모두 돌렸다. non-ideal IO는 vanilla, lr 1e-4의 4개, lr 5e-5의 p0.2·p0.4·p0.6만 돌렸다 (lr을 1e-4로 고정하기로 해서 나머지는 돌리지 않았다).
- 판정: p\*가 0.6인가, p\* 모델이 vanilla보다 장기 정확도가 높은가, p\*가 IO 조건에 따라 달라지는가.

**결과**

![2단계: DRR 모델의 시간에 따른 정확도](figures/stage2_drr_accuracy_vs_time.png)

- lr 1e-4에서는 두 IO 조건 모두 p = 0.4가 가장 좋다 → p\* = 0.4. 1개월 정확도는 ideal IO에서 vanilla 83.36 → 88.16, non-ideal IO에서 72.04 → 85.54다.
- **이득의 대부분은 pruning이 아니라 재학습에서 온다.** pruning 없이 재학습만 한 대조 모델의 1개월 정확도가 ideal IO 88.12, non-ideal IO 84.76이다. vanilla 대비 p = 0.4 개선폭의 99%(ideal), 94%(non-ideal)에 해당한다. 1년 시점에서는 95%, 93%다.
- **p = 0.4가 대조 모델보다 나은 정도** (같은 seed끼리의 차이, 평균 ± 표준편차): ideal IO는 1개월 +0.04 ± 0.36, 1년 +0.38 ± 0.62 %p로 구분되지 않는다. non-ideal IO는 1개월 +0.78 ± 0.58, 1년 +1.54 ± 0.88 %p다 (10회 중 9회, 10회가 양수).
- p = 0.2, 0.6, 0.8은 대조 모델보다 낮다 (non-ideal IO 1개월 −1.58, −3.87, −5.83 %p). 순서가 p에 대해 단조롭지 않고 모델마다 재학습을 1회만 했으므로, p = 0.4의 추가 이득이 pruning의 효과인지 재학습 run 사이의 편차인지는 이 데이터로 가를 수 없다.

### 3단계. 매핑(DCM) 비교

- vanilla 모델에 naive / pDCM33 / pDCM66 / DCM.
- naive는 2단계 결과를 그대로 쓴다.

**결과**

![3단계: vanilla 모델의 매핑별 정확도](figures/stage3_mapping_accuracy_vs_time.png)

- DCM과 pDCM66은 두 IO 조건 모두 naive보다 높고, IO 조건에 따른 차이가 0.1%p 이내다.
- pDCM33은 ideal IO에서 naive보다 낮다 (1개월 75.88 vs 83.36). non-ideal IO에서는 naive보다 3.6%p 높다.
- naive는 non-ideal IO에서 1개월 기준 11.3%p 더 떨어진다.

**DCM split, drift noise 0** (노이즈 [0, 0, 0]. 랜덤 항이 없어 2회 반복의 값이 모든 조건에서 같았다. 데이터는 5단계의 x = 0)

![3단계: drift noise 0에서 DCM split별 정확도](figures/stage3_dcm_split_drift_noise0.png)

- DCM은 drift noise가 없으면 1e9 s까지 S/W 정확도(94.06)를 유지한다. drift noise 1에서 DCM이 떨어지는 것(1개월 89.89)은 전부 drift coefficient 변동 때문이다.
- pDCM은 DCM 비율이 낮을수록 noise가 없어도 떨어진다: 1e9 s에서 pDCM66 −4.0%p, pDCM33 −45%p.
- naive(GDC)는 noise 0에서 noise 1보다 낮다 (ideal IO 1개월 80.82 vs 83.36). DCM 계열과 방향이 반대다 (5단계 그림 참고).
- 점선(naive, 고정 alpha)은 naive에 DCM 계열과 같은 고정 alpha를 쓴 곡선으로, 논문 그림의 "Naive (pDCM 0%)"에 해당한다. ideal IO만 돌렸다. 1시간 84.5, 1일 54.4, 1개월 19.1이고 1년 이후는 10%(무작위 수준)다.

### 4단계. Hybrid

- DRR 모델 2개: p\* = 0.4 모델, 그리고 ResNet-18의 최적값인 p = 0.6 모델.
- 매핑 4종. naive는 2단계 결과를 그대로 쓴다.
- ResNet-18의 Fig. 6c/7a에 대응하는 비교다 (vanilla+naive, DRR-only, DCM-only, pDCM, pDCM+DRR).

**결과**

![4단계: DRR 모델 × 매핑](figures/stage4_hybrid_accuracy_vs_time.png)

- 모든 매핑과 두 IO 조건에서 DRR 모델이 vanilla보다 높고, p0.4가 p0.6보다 높다.
- DRR의 이득은 매핑이 약할수록 크다: 1개월 기준 naive +4.8%p(ideal) / +13.5%p(non-ideal), pDCM33 +7.2%p, pDCM66 +0.9%p, DCM +0.4%p. pDCM66과 DCM의 이득은 표준편차(0.8~1.0%p)보다 작다.
- 가장 높은 조합은 DCM + DRR p0.4(1개월 90.30, 1년 88.52)이고, pDCM66 + DRR p0.4(90.09, 87.78)가 0.2~0.7%p 차이로 뒤따른다.
- pDCM33 + DRR(83.03)은 DRR 단독(naive + DRR p0.4, ideal IO 88.16)보다 낮다.

### 5단계. Noise resiliency: drift coefficient 변동 split

- drift coefficient(ν) 변동의 크기를 바꿔가며 각 방법이 얼마나 버티는지 본다. 노이즈 [prog, read, drift] = [0, 0, x], x ∈ {0, 0.25, 0.5, 1, 1.5}. x = 1은 2~4단계 결과를 쓴다.
- ResNet-18(데이터 시트 `6c_7a`)과 같은 split이다. read noise 추가 조건([0, 1, 1])은 넣지 않는다.
- 방법 8개: 모델 2개(vanilla, p\* = 0.4 DRR 모델) × 매핑 4종(naive, pDCM33, pDCM66, DCM).
  - vanilla × naive가 baseline, vanilla × DCM 계열이 매핑 단독, DRR × naive가 DRR 단독, DRR × DCM 계열이 hybrid다.
  - p = 0.6 DRR 모델의 hybrid는 x = 1(4단계)만 있다.
- x = 0은 랜덤 항이 없는 조건이라 2회만 돌린다.
- 그림은 1일·1개월·1년 시점을 보여 준다 (데이터는 9개 시점 전부 있다). 색은 매핑, 실선은 vanilla, 점선은 DRR 모델이다.

**결과**

![5단계: drift coefficient 변동 크기에 따른 정확도](figures/stage5_drift_variability.png)

1개월 기준 (x = 0 → 1 → 1.5, IO 조건에 따른 차이는 naive를 빼면 0.2%p 이내)

- **DCM 계열은 변동이 커질수록 떨어진다.** vanilla + DCM 94.0 → 89.9 → 81.1, vanilla + pDCM66 92.7 → 89.2 → 82.8, vanilla + pDCM33 82.5 → 75.9 → 70.4.
- **DRR + naive는 변동에 거의 평평하다.** ideal IO 88.3 → 88.2 → 86.9. x = 1.5에서는 vanilla + DCM(81.1)보다 높다.
- **Hybrid는 큰 변동에서 DCM 단독보다 덜 떨어진다.** DCM + DRR 93.6 → 90.3 → 84.3, pDCM66 + DRR 93.1 → 90.1 → 85.3. x ≤ 0.5에서는 DCM 단독이 0.1~0.4%p 높고, x = 1.5에서는 hybrid가 2.4~3.2%p 높다 (표준편차 2.0~2.4%p).
- **x = 1.5에서 가장 높은 것은 DRR + naive(ideal IO 86.9)이고**, non-ideal IO에서는 pDCM66 + DRR(85.1)이다.
- **vanilla + naive는 변동이 커지면 오히려 오른다** (ideal IO 80.8 → 83.4 → 82.0, non-ideal IO 66.0 → 72.0 → 71.2). 원인은 확인하지 않았다.
- x = 0의 2회 반복은 16개 조건 모두 값이 같았다.

### 6단계. 전력

- array만의 proxy energy다. S/W 모델의 activation과 t = 0의 conductance를 쓰고, drift와 ADC·DAC 전력은 포함하지 않는다.
- 식은 `module/get_power.py`의 최종 버전(2026-05-08, ResNet-18 논문 값에 쓴 것)과 같다: 펄스 폭 인코딩, E = V_read² · t_max · Σ(입력선의 펄스 비율 × 그 선에 연결된 G+ + G−의 합), V_read 0.2 V, t_max 10 ns.
- 모델: vanilla + 대조 모델(p = 0) + DRR 4개(모두 lr 1e-4). 매핑: naive(singlepair), pDCM33 / pDCM66 / DCM(mapped, 1개월 프로파일).
- 입력 scale 두 가지로 계산한다.
  - **batch max**: 펄스 비율 = |x| / (batch 안에서 그 layer 입력의 최댓값). `get_power.py`와 같은 방식이고, 같은 입력에서 값이 9자리까지 일치한다.
  - **벡터별 max**: 펄스 비율 = |x| / (입력 벡터 하나의 최댓값. conv는 patch 하나, linear는 샘플 하나). 추론 시뮬레이션(aihwkit noise management ABS_MAX)이 쓰는 방식이다.
- batch 200, test 10,000장. batch max 값은 batch 크기에 따라 달라지므로 ResNet-18과 같은 200으로 맞췄다 (ResNet-18에서 batch 200 → 50이면 절대값 +11%, 상대값 0.4% 이내).
- ResNet-18도 같은 스크립트로 다시 계산해 함께 그렸다. batch max 값은 `results/array_energy_report_v1_*.csv`와 같다.
- 값은 같은 네트워크의 vanilla + naive 대비 상대값이다.

**결과**

![6단계: 모델 × 매핑의 상대 array energy](figures/stage6_array_energy.png)

- **두 네트워크의 경향이 같다.** 매핑 비용은 DCM 비율에 거의 비례하고(DenseNet-121 pDCM33 3.06 / pDCM66 5.19 / DCM 7.32배, ResNet-18 2.96 / 4.99 / 7.02배), DRR은 모든 매핑에서 전력을 줄인다.
- **DRR의 절감 폭도 비슷하다.** naive 기준 DenseNet-121 p0.4는 0.77배, ResNet-18 p0.6은 0.77배다.
- **DenseNet-121에서 절감의 대부분은 재학습에서 온다.** pruning 없는 대조 모델이 naive 0.82배로 p0.2와 같고, p0.4·p0.6(0.77배)과의 차이는 0.05배다. p0.8만 0.55배로 뚜렷하게 낮다. ResNet-18은 대조 모델을 만들지 않았다.
- **Hybrid는 DCM 단독보다 전력이 낮다.** DenseNet-121에서 DCM 7.32배 → DCM + DRR p0.4 4.75배, pDCM66 + DRR p0.4 3.41배.
- **벡터별 max로 계산해도 순서는 같다.** DRR의 절감 폭이 줄고(DenseNet-121 p0.4 0.77 → 0.84배, ResNet-18 p0.6 0.77 → 0.80배), hybrid 값은 0.5~0.7배 커진다 (DCM + DRR p0.4 5.41배, pDCM66 + DRR p0.4 3.87배).
- DenseNet-121에서 DRR의 절감은 입력 쪽에서만 온다. naive 매핑의 G 합은 DRR 모델에서 6~20% 늘지만 입력의 평균 펄스 비율이 30~53% 줄어든다 (ResNet-18은 G 합도 3~33% 줄어든다). 대조 모델도 G 합 +16%, 펄스 비율 −31%로 같다.
- **입력의 펄스 비율이 줄어드는 원인은 재학습에서 BN을 고정한 것이다.** DRR 모델은 conv 출력의 분산이 BN에 저장된 running variance의 수 배다 (중앙값: DenseNet-121 p0.4 3.9배, ResNet-18 p0.6 9.9배, vanilla는 1.0배). 그 결과 ReLU 뒤의 0 비율이 늘고(DenseNet-121 51 → 69%, ResNet-18 57 → 65%) 최댓값이 커진다(DenseNet-121 2.1배). BN 통계만 다시 추정하면 0 비율과 펄스 비율이 vanilla 수준으로 돌아온다 (진단용 확인이며 그 모델은 쓰지 않는다). pruning 없는 대조 모델에서도 같은 현상이 나온다 (분산 3.2배, 0 비율 66%).

### 7단계. 논문 ResNet-18 figure와 같은 형식의 비교 figure

논문에 들어간 ResNet-18 figure(DCM, DRR, Hybrid)를 DenseNet-121로 다시 그린다. 패널 구성은 논문 데이터 시트(`z_data_processing/260416_Data_for_figures.xlsx`)에서 확인했다. 색과 범례 이름도 논문 그림을 따른다. 기본은 9개 시점, non-ideal IO는 DAC 7 / ADC 9 bit다. 출력 해상도 패널과 7/7 bit Hybrid 그림만 시점을 줄여 돌렸다 (1 s와 1개월, ADC 10 bit는 1개월만).

| 패널 | 조건 | 데이터 |
|---|---|---|
| DCM: 시간에 따른 정확도 | ideal IO, drift noise 0. DCM·pDCM66·pDCM33, 그리고 naive에 같은 고정 alpha를 쓴 곡선 (논문의 "Naive (pDCM 0%)") | 5단계(x = 0) + 추가 A |
| DCM: drift noise variation | ideal IO, 1개월. DCM·pDCM66·pDCM33 | 3·5단계 |
| DCM: 전력 | naive, pDCM33, pDCM66, DCM | 6단계 |
| DRR: 시간에 따른 정확도 | ideal IO, drift noise 0, naive + GDC. Original, DRR-20~80%. 점선은 고정 alpha naive | 5단계(x = 0) + 추가 A·B |
| DRR: drift noise variation | ideal IO, 1개월, naive + GDC. Original, DRR-20~80% | 2·5단계 + 추가 B |
| DRR: 전력 | pruning 비율별, naive | 6단계 |
| DRR: 출력 해상도 | DAC 7 bit, ADC 7·8·9·10 bit, drift noise 1, 1개월, naive + GDC. Original, DRR-20~80% | 2단계(9 bit) + 추가 ADC2, ADC10 |
| Hybrid: drift noise variation | DAC 7 / ADC 9 bit, 1개월. DRR, DCM, DCM+DRR, pDCM+DRR | 4·5단계 |
| Hybrid: 전력 | Original, DRR, DCM, DCM+DRR, pDCM+DRR | 6단계 |
| Hybrid (7/7 bit): drift noise variation | DAC 7 / ADC 7 bit, 1개월. 조건은 위 Hybrid 패널과 같다 | 추가 H77 |
| Hybrid (7/8 bit): drift noise variation | DAC 7 / ADC 8 bit, 1개월. 위 조건에 Original(vanilla, naive) 추가 | 추가 H78 + ADC2(naive, x = 1) |

추가 실행 (9개 시점, 10회 반복, drift noise 0만 2회):

- **A**: vanilla, naive 매핑에 고정 alpha(DCM 계열과 같은 값), drift noise 0, ideal IO.
- **B**: DRR p0.2·p0.6·p0.8, naive + GDC, ideal IO, x ∈ {0, 0.25, 0.5, 1.5}.
- **ADC2**: vanilla와 DRR p0.2~p0.8, naive + GDC, DAC 7 bit에 ADC 7·8 bit, drift noise 1. 시점은 1 s와 1개월.
- **ADC10**: ADC2와 같은 조건에 ADC 10 bit. 시점은 1개월만. 논문 패널(7·8·9 bit)에는 없는 점이다.
- **H77**: DAC 7 / ADC 7 bit, x ∈ {0, 0.25, 0.5, 1, 1.5}. DRR p0.4 × (naive, DCM, pDCM66)와 vanilla × DCM. 시점은 1 s와 1개월.
- **H78**: H77과 같은 조건을 DAC 7 / ADC 8 bit로, vanilla × naive를 추가. 시점은 1개월만.

논문과 다른 점:

- Hybrid 패널의 IO: 논문은 DAC 7 / ADC 7 bit다. 여기서는 7/9, 7/8, 7/7 bit를 각각 그림으로 그린다.
- 출력 해상도 패널과 7/7 bit Hybrid는 두 시점(1 s, 1개월)만 계산했다. 출력 해상도 패널에는 논문에 없는 10 bit 점이 있다.
- Hybrid의 DRR 모델은 DenseNet-121의 p\* = 0.4다. 논문 그림의 값을 데이터 시트와 대조하면 DCM+DRR, pDCM+DRR 선은 0.4 모델 행과, DRR 단독 선은 0.6 모델 행과 맞는다 (그림에서 읽은 값으로 대조한 것).
- non-ideal IO의 conv는 버그 우회 경로로 계산한다 (5절). 논문의 ResNet-18 값은 우회 전 경로로 계산된 값이다.

**결과**

![7단계: DCM](figures/stage7_dcm.png)

- drift noise 0에서 DCM 비율 순서대로 정렬된다: 1개월 기준 DCM 94.0, pDCM66 92.7, pDCM33 82.5, naive(pDCM 0%) 19.1.
- drift noise variation이 커지면 DCM과 pDCM66의 차이가 줄고 x = 1.5에서 뒤집힌다 (DCM 81.1, pDCM66 82.8).

![7단계: DRR](figures/stage7_drr.png)

- drift noise 0, 1개월 기준 Original 80.8, DRR-20% 87.2, DRR-40% 88.3, DRR-60% 86.4, DRR-80% 83.0. 모든 pruning 비율이 Original보다 높고 40%가 가장 높다.
- DRR-20~60%는 drift noise variation 0~1 구간에서 변화가 1%p 이내다. DRR-80%는 x = 1.5에서 79.2로 Original(82.0)보다 낮아진다.
- 가운데 패널의 색은 왼쪽 패널과 같다.
- 출력 해상도(drift noise 1, 1개월): ADC bit가 낮을수록 모든 모델이 떨어진다. Original은 79.3(10 bit) → 72.0(9 bit) → 39.9(8 bit) → 10.5(7 bit), DRR-40%는 87.3 → 85.5 → 77.2 → 28.1이다.
- 10 bit에서도 ideal IO 값에는 못 미친다 (Original 79.3 대 83.4, DRR-40% 87.3 대 88.2). DRR-20~60%는 Original보다 5.7~7.9%p 높고, DRR-80%(80.8)는 Original과 표준편차 안에서 겹친다.
- 8 bit에서는 DRR 모델이 69~77로 Original보다 29~37%p 높고 40%가 가장 높다. 7 bit에서는 DRR도 20~41로 무너지고 80%가 가장 높다(40.8).
- 1 s 시점은 해상도와 무관하게 9 bit 값과 0.4%p 이내다. 해상도 영향은 drift 이후에 나타난다.

![7단계: Hybrid](figures/stage7_hybrid.png)

- x ≤ 0.5에서는 DCM 단독이 가장 높고, x = 1.5에서는 pDCM+DRR(85.1) > DRR(84.4) > DCM+DRR(84.2) > DCM(81.0) 순이다.
- 전력 패널의 진한 막대는 batch max(논문 ResNet-18 그림과 같은 방식), 연한 막대는 벡터별 max다.

![7단계: Hybrid, DAC 7 / ADC 7 bit](figures/stage7_hybrid_dac7_adc7.png)

- DCM이 들어간 조건은 7/9 bit와 0.2~0.9%p 차이다. x = 1에서 DCM 89.3, DCM+DRR 89.9, pDCM+DRR 89.5로 표준편차 안에서 겹치고, x = 1.5에서는 pDCM+DRR(84.5) > DCM+DRR(83.5) > DCM(80.1) 순이다.
- DRR 단독은 1개월에 21.6(x = 0)~33.1(x = 1.5)로 무너진다. 7/9 bit에서는 84~86이었다. 7 bit ADC에서는 DRR만으로 정확도를 유지하지 못하고 DCM 계열 매핑이 필요하다.
- DRR 단독의 정확도는 x가 클수록 오히려 높아진다. 원인은 확인하지 않았다.

![7단계: Hybrid, DAC 7 / ADC 8 bit](figures/stage7_hybrid_dac7_adc8.png)

- DCM이 들어간 조건은 8 bit에서도 9 bit 값과 0.3%p 이내다 (x = 1에서 DCM 89.7, DCM+DRR 90.2, pDCM+DRR 90.0). x = 1.5의 순서도 같다: pDCM+DRR(85.0) > DCM+DRR(84.1) > DCM(80.7).
- naive 매핑은 ADC bit에 크게 좌우된다. x = 1에서 DRR 단독은 85.5(9 bit) → 77.2(8 bit) → 28.1(7 bit), Original은 72.0 → 39.9 → 10.5다.
- 8 bit에서 DRR 단독은 Original보다 34~43%p 높지만 DCM 계열보다 4~20%p 낮다. x가 커질 때 naive 매핑의 정확도가 오르는 경향은 8 bit의 Original(31.0 → 42.9)에서도 보인다.

## 5. 주의사항

- **결과가 ResNet-18과 다를 수 있다.** DenseNet-121은 weight가 6.9M으로 적다. 최적 pruning 비율이 0.6이 아니면 "최적 비율은 아키텍처에 따라 달라진다"가 6번의 답이 된다.
- **IO 민감도는 방법과 무관한 baseline 차이다.** 비교는 같은 IO 조건의 naive 대비로 하고, ideal IO 결과를 함께 제시한다.
- **best 체크포인트는 test 정확도로 고른다.** ResNet-18 절차가 그렇게 되어 있어 비교를 위해 그대로 둔다.
- **aihwkit 0.9.2 GPU 버그: non-ideal IO의 conv 층 결과가 틀리고 재현되지 않는다.**
  - 증상: noise management(ABS_MAX)는 patch마다 입력을 그 patch의 최댓값으로 나누는데, GPU conv 경로에서 일부 patch(실행마다 다른 0.6~3%)의 최댓값이 2번째(드물게 3번째)로 큰 값으로 계산된다. 그보다 큰 입력은 `inp_bound = 1`에서 잘린다. 양자화를 끈 conv 층에서 어긋난 patch 313개 전부가 이 식으로 정확히 설명됐다.
  - 원인 코드: `src/rpucuda/cuda/maximizer.cu`의 `atomicMaxFP`. CAS가 한 번 실패하면 더 큰 값이 이미 들어 있어도 작은 값으로 덮어쓴다. v0.9.2와 v1.0.0에 있고 v1.1.0부터 고쳐져 있다. 이슈 트래커에는 같은 보고가 없다.
  - 걸리는 조건: GPU + conv 층(indexed 경로) + noise management. Linear 층, CPU, ideal IO는 정확하고 매번 같다.
  - 우회: conv를 explicit unfold로 계산한다. 층 하나에서 ideal과 일치하고 6번 모두 같은 값이다. non-ideal 추론이 약 1.6배 느려지고 GPU 메모리를 약 2배 쓴다.
  - 영향 (rep 0, DAC 7 / ADC 9 bit, t = 1 s → 1개월):

    | 모델, 매핑 | 버그 있는 기본 경로 | 우회 |
    |---|---|---|
    | DenseNet-121, naive | 92.19 → 72.5~72.9 | 93.89 → 69.34 |
    | DenseNet-121, pDCM66 | 92.33 → 82.0~82.3 | 93.98 → 88.93 |
    | ResNet-18, naive | 93.03 → 87.14 | 93.09 → 86.99 |
    | ResNet-18, DCM | 93.05 → 90.36 | 93.07 → 90.40 |
    | ResNet-18, pDCM66 | 93.08 → 90.08 | 93.10 → 90.08 |

    ResNet-18은 0.2%p 이내지만 DenseNet-121은 수 %p이고 방법마다 방향이 다르다. DenseNet-121의 non-ideal IO 실험은 우회를 켜야 한다.

## 6. 결정 사항

| 항목 | 결정 | 대안 |
|---|---|---|
| 논문의 주 non-ideal IO 조건 | DAC 7 / ADC 9 bit (현재 `main.py` 설정) | 7/7 bit (Fig. 6c/7a 데이터 시트의 조건) |
| 재학습 lr | 1e-4로 고정 (1e-4, 5e-5, 1e-5를 학습했고 ideal IO에서 1e-4가 가장 좋음) | — |
| 반복 횟수 | 10회 | 30회로 늘릴 수 있다 (11~30번째만 추가로 돈다) |
| 4·5단계 시점 | 9개 시점 전부 | — |
| 4·5단계 IO | ideal + non-ideal 둘 다 | — |
| 7단계의 IO와 시점 | 기본은 DAC 7 / ADC 9 bit, 9개 시점. 7/7 bit Hybrid와 출력 해상도 패널(ADC 7·8 bit)은 1 s·1개월 두 시점, ADC 10 bit와 7/8 bit Hybrid는 1개월만 | 9개 시점 전부 (`run_stage7 --part ADC`) |
| 체크포인트 git 추적 | 추적 안 함 (폴더 내 `.gitignore`) | ResNet-18처럼 커밋 (개당 약 28 MB) |

## 7. 최종 산출물

1. ResNet-18 vs DenseNet-121 비교표: 방법별(naive, DRR, pDCM33, pDCM66, DCM, hybrid) 1개월·1년 정확도와 전력.
2. 아키텍처별 최적 pruning 비율과 pDCM 비율 (6번 코멘트의 직접적인 답).
3. DRR의 S/W 정확도 손실 대비 장기 정확도 이득 (5번 코멘트의 직접적인 답).
4. 결과 xlsx는 기존 `z_data_processing` 노트북이 읽는 것과 같은 열 구성(model, Time (s), Mean Accuracy, Std Accuracy)으로 저장한다.

---

## 부록. 실행 메모 (작업자용)

### 폴더 구조

```
src/densenet121/
├── PLAN.md               이 문서
├── model_loader_dn.py    vanilla / DRR 체크포인트 로더
├── prune_finetune.py     1단계: local pruning + fine-tuning
├── inference_dn.py       InferenceModel 상속 (저장 경로, 반복 이어 돌리기, conv unfold)
├── run_inference.py      2~5단계 실행 스크립트
├── plot_stage2.py        2단계 그림
├── plot_stages.py        3~5단계 그림
├── run_power.py          6단계 실행 스크립트 (입력 scale 2종, --network resnet18로 비교값)
├── plot_stage6.py        6단계 그림
├── run_stage7.py         7단계 추가 실행 (A, B, ADC2, ADC10, H77, H78)
├── plot_stage7.py        7단계 그림 (논문 형식)
├── export_csv.py         전체 결과를 csv 2개로 모음 (정확도, 전력)
├── checkpoints/          Densenet121_p{p}/FT_{lr}_50/best_model_param.pth, summary.csv (git 제외)
├── figures/              그림 png
├── logs/                 실행 로그 stage{1..5}.log (git 제외)
└── results/              결과 xlsx, raw/ 아래에 반복별 csv (git 제외). power/ = 전력, stage7/ = 시점을 줄인 실행(ADC2, ADC10, H77, H78)
                          summary_accuracy.csv, summary_power.csv = export_csv.py가 만든 조건별 요약
```

### 실행 명령

모두 `src/`에서 실행한다 (`dataset/`, `module` 경로가 `src` 기준).

```bash
# 1단계 (끝난 조합은 건너뛴다)
python -m densenet121.prune_finetune
python -m densenet121.prune_finetune --p 0.0 --lr 1e-4        # 대조 모델

# 2단계
python -m densenet121.run_inference --stage 2
python -m densenet121.run_inference --models p0.0@1e-4 --mapping naive --io ideal nonideal    # 대조 모델 (drift noise 0은 --noise 0 0 0 --n-rep 2)

# 3단계
python -m densenet121.run_inference --stage 3

# 4단계
python -m densenet121.run_inference --models p0.4@1e-4 p0.6@1e-4 --mapping naive pDCM33 pDCM66 DCM --io ideal nonideal

# 5단계: x ∈ {0, 0.25, 0.5, 1.5}마다 아래 한 줄. x = 0은 --n-rep 2
python -m densenet121.run_inference --models vanilla p0.4@1e-4 --mapping naive pDCM33 pDCM66 DCM --io ideal nonideal --noise 0 0 0.25

# 6단계
python -m densenet121.run_power
python -m densenet121.run_power --network resnet18

# 7단계 추가 실행 (--dry로 목록만 확인)
python -m densenet121.run_stage7 --part A B
python -m densenet121.run_stage7 --part H77 ADC2      # 7/7 bit Hybrid, 출력 해상도 패널 (1 s, 1개월)
python -m densenet121.run_stage7 --part ADC10         # 출력 해상도 패널의 10 bit 점 (1개월)
python -m densenet121.run_stage7 --part H78           # 7/8 bit Hybrid (1개월). naive의 x = 1은 ADC2 결과를 쓴다

# 그림
python -m densenet121.plot_stage2
python -m densenet121.plot_stages --stage 3 4 5
python -m densenet121.plot_stage6
python -m densenet121.plot_stage7

# 조건별 요약 csv (results/summary_accuracy.csv, results/summary_power.csv)
python -m densenet121.export_csv
```

### 동작 메모

- `--n-rep` 기본값은 10이다. 반복 하나가 끝날 때마다 `results/raw/*.csv`에 저장하고, 다시 실행하면 저장된 반복은 건너뛴다. 평균·표준편차(`results/*.xlsx`)는 모델 하나가 끝날 때마다 저장된 모든 반복으로 다시 계산한다.
- 반복은 seed(42 + rep)에만 의존하므로 `--n-rep 30`으로 다시 실행하면 11~30번째만 돈다. 이어 붙인 결과가 한 번에 돌린 결과와 정확히 같다는 것을 ideal IO와 non-ideal IO(naive, conv 우회)에서 확인했다. non-ideal IO의 DCM 계열은 따로 확인하지 않았다.
- non-ideal IO의 conv unfold는 기본값이다 (내부적으로 `AnalogConv2d.use_indexed = False`). 버그 있는 경로로 돌리려면 `--indexed-conv`.
- 5단계의 x = 0은 코드상 prog·read·drift 노이즈가 모두 0배라 반복마다 같은 값이 나와야 한다. 2회 결과가 다르면 10회로 늘린다.
- 실행 순서는 1~5단계 → 7단계 추가 실행(A, B) → 6단계다. 예약 스크립트는 `logs/chain5.sh`(4·5단계), `logs/chain6.sh`(추가 실행 A, B와 7단계 그림), `logs/chain7.sh`(대조 모델의 학습·추론과 전력 재계산), `logs/chain8.sh`(H77), `logs/chain9.sh`(ADC2), `logs/chain11.sh`(H78)다.
- 추가 실행 A의 코드 경로는 CPU에서 100장으로 점검했다 (파일 이름에 `_alpha-fixed`가 붙고, drift noise 0에서 seed 2개의 결과가 같다).
- 7단계의 고정 alpha naive는 `compensation_alpha="LRS"`로 돌리고 파일 이름에 `_alpha-fixed`가 붙는다. 나머지 추가 실행은 2~5단계와 같은 파일에 모델만 추가된다.
- 시점을 줄인 실행(ADC2, ADC10, H77, H78)은 `results/stage7/`에 따로 저장한다. 결과 파일 하나에는 한 가지 시점 목록만 담을 수 있기 때문이다. 두 시점 또는 1개월만 계산해도 9개 시점 실행과 값이 같다는 것을 DRR p0.4, 7/9 bit, rep 0에서 확인했다 (`logs/check_two_times.py`, `logs/check_one_time.py`).
- 출력 해상도 패널을 9개 시점으로 다시 돌리려면 `run_stage7 --part ADC`를 쓴다.
- 반복 1회(9개 시점)는 ideal IO 약 1.8분, non-ideal IO 약 3.8분이다. GPU는 GTX 1660 SUPER 6 GB라 학습·추론을 동시에 돌리지 않는다.

### 기존 코드와 다른 부분

- **재학습 코드**: `src/module/train.py`의 `cifar_resnet`은 `freeze_batchnorm`이 없어 실행되지 않는다. 실제 ResNet-18 모델을 만든 `tests/network.py`의 `apply_local_pruning` + `cifar_resnet` 절차를 그대로 옮겼다.
- **모델 로더**: `model_loader.py`가 `resnet18`과 `model/pruned/` 경로로 고정되어 있어 별도 로더를 두었다.

### 사전 점검 (seed 1회, 저장하지 않음)

기존 파이프라인에 DenseNet-121을 그대로 넣어 돌려본 값이다. non-ideal IO 행(DAC/ADC)은 aihwkit GPU 버그의 영향을 받은 값이라 보고용이 아니다.

| 조건 (drift 변동 1, GDC on) | t = 1 s | t = 1개월 |
|---|---|---|
| S/W | 94.06 | – |
| DCM, ideal IO | 94.07 | 90.08 |
| DCM, DAC 7 / ADC 9 bit | 92.27 | 87.42 |
| DCM, DAC 7 / ADC 7 bit | 92.04 | 87.09 |
| naive, DAC 7 / ADC 9 bit | 92.13 | 72.75 |
| naive, ideal IO | 94.09 | 81.50 |
| (참고) ResNet-18 DCM, 7/9 bit | 93.06 | 90.39 |
| (참고) ResNet-18 DCM, 7/7 bit | 92.76 | 90.12 |
