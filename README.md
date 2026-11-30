# SignBridge

SignBridge is a local research prototype for recognizing **40 isolated American Sign Language signs**. It turns each confirmed prediction into an editable transcript and can read that transcript aloud. The project explores how far a small landmark-based model can go on a laptop. ASL grammar, sentence translation, and unrestricted continuous signing are outside its scope.

![SignBridge recognition studio with camera and transcript controls](docs/images/studio.png)

- Choose a camera, see optional hand landmarks, and record one sign with a timed button or motion-triggered capture.
- Review the top three predictions, select an alternative, and confirm, edit, undo, or clear entries. Speech plays on request, with optional speech on confirmation.
- Search the supported-sign dictionary by display name or gloss. Replay a local video to test without a camera. [Dictionary screenshot](docs/images/dictionary.png)

## Run locally

Use Python 3.11, standalone Node.js 24, and pnpm 11. The verified setup is macOS arm64 with Chrome. The repository contains the implementation and aggregate results. Dataset files, generated training artifacts, and GRU weights are local research assets.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-macos-arm64.lock
pnpm --dir web install --frozen-lockfile
```

### Acquire the dataset and reproduce the model

If your use is authorized by the Microsoft Research license, download **ASL Citizen v1.0** directly from Microsoft. Extract `ASL_Citizen.zip` under `data/` so that the official manifests land in `data/ASL_Citizen/splits/` and the MP4s in `data/ASL_Citizen/videos/`. The archive is 42.8 GB and needs additional space to extract. [Dataset license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) · [Official download](https://www.microsoft.com/en-us/download/details.aspx?id=105253)

Follow the [clean checkout recipe](docs/reproduction.md#reproduce-from-a-clean-checkout) to fetch the verified MediaPipe assets, rebuild the vocabulary from ASL-LEX and the official splits, preprocess both variants, train and freeze the validation-selected model, and run the held-out evaluation. Keep the generated `outputs/` local. Training reproduces the experiment rather than guaranteeing identical weight bytes across environments.

### Start the app

After the local training run and evaluation create `outputs/models_phase5/final/` and `outputs/models_phase5/test/evaluation_report.json`, launch the app. If you already have an authorized, complete frozen run, see [asset locations](docs/deployment.md#prepare-assets).

```bash
./start-web.sh
```

Open [the studio](http://127.0.0.1:8000). If that port is occupied, run `PORT=8008 ./start-web.sh` and open port 8008. Click **Start camera**, allow access, and keep hands and shoulders visible. In **Manual**, click **Record sign**, settle during the countdown, and perform one sign. In **Automatic**, leave a quiet pause before and after each sign. Confirm a result before using **Speak**. With the licensed dataset available locally, use **Replay clip** to try a development clip.

```bash
.venv/bin/python -m unittest discover -s tests -v
SIGNBRIDGE_TEST_CAMERA=1 pnpm --dir web test
```

Run the complete test suites after creating the local model and acquiring the licensed development clips. Start the server in a separate terminal before running browser tests. Omit `SIGNBRIDGE_TEST_CAMERA` for automated checks without the physical camera. The [reproduction notes](docs/reproduction.md) preserve the notebook, preprocessing, training, and evaluation commands.

## Architecture

```mermaid
flowchart LR
  A["Browser webcam or local replay"] --> B["Timestamped frames over WebSocket"]
  B --> C["FastAPI · bounded capture and sign boundaries"]
  C --> D["Motion trim · MediaPipe hands and pose · 30 × 197 features"]
  D --> E["Frozen PyTorch GRU · 40 scores"]
  E --> F["Coverage, confidence, and temporal agreement"]
  F --> G["React · review and confirm"]
  G --> H["Editable transcript"]
  H --> I["Web Speech API"]
```

The browser uses React, TypeScript, Tailwind CSS and MediaDevices. The Python server uses FastAPI, OpenCV, NumPy, MediaPipe and PyTorch. The preview mirrors in CSS while sending unmirrored pixels. The browser sends one unacknowledged frame at a time, and the server bounds capture duration and concurrent inference. See [technical architecture](docs/architecture.md).

## Data and preprocessing

Microsoft Research’s ASL Citizen dataset contains **83,399 videos of 2,731 isolated signs from 52 contributors**. SignBridge uses a 40-gloss subset with 629 training, 147 validation, and 483 test clips. The official signer-independent splits were preserved. Preprocessing choices and model selection used development splits. [ASL Citizen paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/f29cf8f8b4996a4a453ef366cf496354-Paper-Datasets_and_Benchmarks.pdf) · [Dataset datasheet](https://www.microsoft.com/en-us/research/project/asl-citizen/datasheet/)

Phase 3 samples 30 uniform frames. Phase 3.1 first trims excess idle time using a motion envelope with a margin, then retries missed hands near visible pose wrists. It keeps internal holds and excludes retries far from the same-side wrist. Each frame has 147 XYZ coordinates for both 21-point hands and seven upper-body landmarks, 49 presence flags, and one observed-shoulder flag. Coordinates are body-relative and scaled by shoulder span. Missing points have zero coordinates and a cleared mask. Across all 1,259 processed clips, frames with at least one hand increased from **41.69% to 48.69%** and low-coverage clips dropped from **136 to 60**.

## Model selection

The ablation below used identical CPU training settings at seed 1729. Values are validation macro F1. Phase 3.1 improved GRU-128 by 0.0329 while both LSTM configurations scored lower.

| Architecture | Parameters | Phase 3 | Phase 3.1 |
| --- | ---: | ---: | ---: |
| LSTM-64, one layer | 72,744 | 0.8203 | 0.7879 |
| LSTM-128, two layers | 310,312 | 0.8150 | 0.7988 |
| GRU-128, two layers | 235,432 | 0.8246 | **0.8575** |

Three-seed finalists used seeds 1729, 3037, and 6143. Values are mean ± sample standard deviation. The winning configuration was frozen at seed 1729, epoch 27, before evaluating the test split.

| GRU-128 finalist | Validation macro F1 | Validation accuracy |
| --- | ---: | ---: |
| Phase 3.1, learning rate 0.001 | **0.8631 ± 0.0191** | 87.07% ± 1.80 pp |
| Phase 3.1, learning rate 0.0007 | 0.8628 ± 0.0145 | 87.07% ± 1.36 pp |
| Phase 3, learning rate 0.001 | 0.8197 ± 0.0117 | 82.54% ± 0.79 pp |

## Held-out evaluation

| Metric | Result |
| --- | ---: |
| Clips / unseen signers | 483 / 11 |
| Top-1 accuracy | **75.16%** (363/483) |
| Top-3 accuracy | **94.00%** (454/483) |
| Macro F1 / weighted F1 | 0.7557 / 0.7516 |
| Unseen-signer top-1 range | 60.87%–90.24% |
| Checkpoint size | 952,905 bytes |
| CPU model forward pass, mean / p95 | 0.593 / 0.612 ms |

The forward-pass timing uses batch size one and precomputed features on one Apple Silicon CPU thread. Complete captured-clip processing, including landmark extraction, measured **1.20 s mean and 1.58 s p95** on development replays. The Phase 6 native FaceTime smoke check took **1.20 s from manual finish to result** on one unlabeled capture. Capture duration and the automatic quiet-boundary wait add to the perceived delay.

![Frozen GRU held-out confusion matrix, with true gloss rows and predicted gloss columns](docs/images/confusion-matrix.png)

The largest confusions were LETMESEE / WEWILLSEE (12 clips) and THANKYOU / GOOD (8 clips). [Confusion matrix CSV](docs/images/confusion-matrix.csv)

## Limitations and next steps

Results above are offline benchmark results. Labeled live accuracy remains unmeasured. Low light, occlusion, rapid signing, moving backgrounds, and hands or shoulders leaving the frame can reduce reliability. A small development replay accepted three of ten unsupported signs as known, so confidence is a review aid. Realistic next experiments include a consented live evaluation with unseen signers, separate unsupported-sign calibration, and profiling faster landmark extraction on diverse hardware.

## Attribution and licensing

ASL Citizen was created by Aashaka Desai and colleagues. Microsoft’s terms limit the Materials to noncommercial, non-revenue-generating research subject to the dataset consent and restrict redistribution. Training and inference use assets obtained or generated locally by authorized users. The repository documentation contains aggregate measurements and UI captures without participant footage. Public hosting and checkpoint redistribution require a separate rights determination. [ASL Citizen project](https://www.microsoft.com/en-us/research/project/asl-citizen/) · [Microsoft Research license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) · [Deployment and asset notices](docs/deployment.md)

[Architecture](docs/architecture.md) · [Verification](docs/verification.md)
