# PRAM-weight-biasing

PCM(PRAM) 기반 analog in-memory computing에서 resistance drift가 추론 정확도에 주는 영향을 [aihwkit](https://aihwkit.readthedocs.io)으로 시뮬레이션하고, 이를 줄이는 두 가지 방법을 평가하는 코드다.

- **DCM / pDCM**: weight → conductance(G+, G−) 매핑을 바꾸는 방법. `mapping_method`와 `distortion_f`로 지정한다 (naive, pDCM 33% = `2/3`, pDCM 66% = `1/3`, DCM = `0`).
- **DRR**: pruning 후 재학습한 모델을 쓰는 방법 (`model/pruned/`의 체크포인트).
- 노이즈 조건은 `[prog, read, drift]` 순서의 배율로 표기한다. 예: `[0, 0, 1]`.

## 폴더 구조

```
PRAM-weight-biasing/
├── src/                      # 메인 코드 (모든 스크립트는 src/에서 실행)
│   ├── main.py               #   ResNet-18 시간별 추론 정확도 시뮬레이션
│   ├── main_power.py         #   모델·매핑별 array 에너지 계산
│   ├── test.py               #   임시 확인용 스크립트
│   ├── module/               #   공용 모듈
│   ├── resnet18_prog_noise/  #   ResNet-18 programming error / read noise split 실험
│   ├── densenet121/          #   DenseNet-121 일반화 실험
│   ├── MNIST_MLP/            #   초기 MNIST MLP 실험 (학습, pruning, 추론)
│   ├── dataset/              #   CIFAR-10 다운로드 위치 (git 제외)
│   └── bu_260407/            #   2026-04-07 시점의 main·module 백업 (git 제외)
├── model/
│   ├── pruned/               # ResNet-18 체크포인트 (vanilla + pruning 비율별)
│   └── PyTorch_CIFAR10/      # 외부 CIFAR-10 모델 정의·사전학습 weight (git 제외)
├── optimal_mapping/          # 매핑 최적화 (DriftMappingOptimizer)와 분석 노트북
├── results/                  # main.py / main_power.py 출력 (git 제외)
│   └── final_paper/          #   논문 최종 그림과 그 데이터
├── z_data_processing/        # 결과 후처리·그림용 노트북 (날짜별)
├── tests/                    # 초기 실험 스크립트와 노트북
├── z_none/                   # 소자 측정 관련 임시 파일 (git 제외)
├── download/                 # aihwkit·CUDA·cuDNN 설치 파일 (git 제외)
├── dataset/                  # 비어 있음 (실제 데이터는 src/dataset/)
├── 00_check_system_env.ipynb # 실행 환경 확인
└── requirements.txt
```

### `src/module/` — 공용 모듈

| 파일 | 내용 |
|---|---|
| `inference.py` | `InferenceModel`: analog 모델 변환, 조건별 반복 추론, 결과 저장. `AdaBSConfig`, `IRDropConfig` 포함 |
| `g_converter.py` | conductance converter. aihwkit의 converter를 가져와 수정한 것 (`SinglePair…`가 naive, `Mapped…`가 DCM 계열) |
| `noise_pcm.py` | PCM 노이즈 모델. aihwkit의 `inference.noise.pcm`을 가져와 수정한 것 |
| `get_power.py` | array-only proxy 에너지 계산 (`analyze_array_energy`) |
| `model_loader.py` | `model/pruned/`에서 ResNet-18 모델들을 불러오는 `ModelLoader` |
| `train.py` | `TrainModel` (학습·평가. `InferenceModel`의 부모 클래스) |
| `myModule.py` | seed 고정, dataloader, 타이머, 파일명 등 유틸리티 |
| `inference_bu.py`, `get_power_bu_*.py` | 이전 버전 백업 |

### `src/resnet18_prog_noise/` — programming error split (ResNet-18)

실험 설계와 결과는 [PLAN.md](src/resnet18_prog_noise/PLAN.md)에 있다.

| 파일 | 내용 |
|---|---|
| `run_inference.py` | 주어진 `[prog, read, drift]` 조건에서 시간별 추론 |
| `weight_error.py` | programming 직후의 weight 상대 오차 계산 (CPU) |
| `plot_plan.py`, `plot_split.py`, `plot_stage4.py` | PLAN.md용 그림, 2·3단계 그림, 4단계 그림 |
| `figures/` | 그림 (PNG) |
| `results/`, `logs/` | 실행 출력 (git 제외) |

### `src/densenet121/` — DenseNet-121 일반화 실험

실험 설계와 결과는 [PLAN.md](src/densenet121/PLAN.md)에 있다. 기존 파일은 수정하지 않고 `module`을 import해서 쓴다.

| 파일 | 내용 |
|---|---|
| `prune_finetune.py` | 1단계: layer별 L1 pruning + fine-tuning으로 DRR 모델 생성 |
| `model_loader_dn.py` | DenseNet-121 모델 로더 (`"vanilla"`, `"p0.6@0.0001"` 형식) |
| `inference_dn.py` | `InferenceModel`의 DenseNet용 버전. 결과를 이 폴더에 저장하고 반복별로 이어서 실행 가능 |
| `run_inference.py`, `run_stage7.py` | 단계별 추론 실행 |
| `run_power.py` | 6단계: array 에너지 계산 |
| `plot_stage2.py`, `plot_stages.py`, `plot_stage6.py`, `plot_stage7.py`, `plot_weights.py` | 단계별 그림 |
| `figures/` | 그림 (PNG) |
| `checkpoints/`, `results/`, `logs/` | DRR 체크포인트와 실행 출력 (git 제외) |

### `model/`

- `pruned/vanilla-Resnet18/resnet18.pt`: 사전학습 ResNet-18.
- `pruned/Resnet18_p{0.2…0.9}/`: pruning 비율별 폴더.
  - `local_pruned_model_param.pth`: pruning 직후.
  - `FT_{lr}_{epoch}/best_model_param.pth`: 재학습 후 (예: `FT_0.0001_50` = lr 1e-4, 50 epoch).
- `PyTorch_CIFAR10/`: [huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10) (MIT). `cifar10_models/`에 모델 정의, `cifar10_models/state_dicts/`에 사전학습 weight가 있다. git에 포함되지 않으므로 따로 받아야 한다.

### `optimal_mapping/`

- `mapping_optimizer.py`: `DriftMappingOptimizer` (drift를 고려한 G+/G− 매핑 최적화).
- `mapping_main.py`: 실행 예시.
- 노트북과 그림 대응: heatmap → `mapping_test.ipynb`, AUC/peak → `mapping_main_debug.ipynb`, histogram → `naive_opt_comp.ipynb`.

### `results/`

- `results_{mapping}_gdc-…_io-…_noise-[…]_….xlsx`: `main.py` 출력. 열은 model, Time (s), Mean Accuracy, Std Accuracy.
- `array_energy_report_*.csv`: `main_power.py` 출력.
- `final_paper/`: 논문 그림(`fig3`–`fig7`, `figS_*`)과 그 데이터(xlsx, csv).

### `tests/`

현재 `src/`로 정리되기 전의 실험 코드다. MLP 학습(`pre_train_model_MLP.py`), pruning(`prune_weights*.py`), 재학습(`retrain_model*.py`), drift 추론(`inference*.py`)과 노트북이 있다. ResNet-18 DRR 모델은 `network.py`와 `retrain_model_resnet.py`로 만들었다. 파일별 설명은 `tests/File description.txt`에 있다.

## 실행

`ModelLoader`와 dataloader가 현재 디렉터리 기준 상대 경로(`../model/pruned`, `dataset/`)를 쓰므로 **`src/`에서 실행한다.**

```bash
cd src && python main.py
```

```bash
cd src && python main_power.py
```

```bash
cd src && python -m resnet18_prog_noise.run_inference --noise 0.25 0 1
```

```bash
cd src && python -m densenet121.run_inference --stage 2
```

`main.py`는 시작할 때 모델 종류를 묻는다: `1` pruning 직후, `2` 재학습(lr 1e-4), `3` 재학습(lr 5e-4).

## 설치

`requirements.txt` 참고. torch는 2.4.1 미만, aihwkit은 GPU 버전을 설치한다 ([설치 안내](https://aihwkit.readthedocs.io/en/latest/advanced_install.html)).

## Update log

- 240519: enabled GPU acceleration of training
