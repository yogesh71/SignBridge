# SignBridge experiment reproduction

Run all shell commands from the project root. The existing outputs are kept locally. Use a separate workspace or the reproduction output paths when repeating experiments.

Python 3.11 workspace for exploring isolated American Sign Language videos from ASL Citizen. The exploration notebook uses OpenCV and NumPy to measure clips and Pandas and Matplotlib for tables and charts. The environment also includes PyTorch and MediaPipe.

## Reproduce from a clean checkout

Use the locked dependency install in the [README](../README.md#run-locally). Accept Microsoft's research terms only if they cover your intended use, then download and extract the official ASL Citizen v1.0 archive. Keep the authentic split assignments. Download only `ASL_Citizen.zip`. The separate demographics file is unnecessary. [Dataset license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) · [Official download](https://www.microsoft.com/en-us/download/details.aspx?id=105253)

```bash
mkdir -p data
# Place the archive downloaded from Microsoft in data/.
unzip -q data/ASL_Citizen.zip -d data
```

Confirm the layout contains `data/ASL_Citizen/{splits,videos}` and that `splits/` contains `train.csv`, `val.csv` and `test.csv`. Install the two pinned MediaPipe model bundles using the [asset download and checksum commands](deployment.md#prepare-assets).

Download the ASL-LEX 2.0 source table. The SHA-256 identifies the exact revision used for the published benchmark. The conversion preserves the lookup code and frequency columns used for the local shortlist. [ASL-LEX data and attribution](https://asl-lex.org/download.html) · [Sevcikova Sehyr et al. (2021)](https://doi.org/10.1093/deafed/enaa038) · [Caselli et al. (2017)](https://doi.org/10.3758/s13428-016-0742-0)

```bash
curl -fL https://raw.githubusercontent.com/ASL-LEX/asl-lex/2d74fb6cb4a4209702ef5c18b211e937144ad1fb/data-analysis/scripts/data/signdata_updated11-18.csv -o data/asl_lex_source.csv
printf '%s\n' '1cd7bfff2e91d32c8c4817cd0d9cd4b68533f602e9846e33060a587dffeba035  data/asl_lex_source.csv' | shasum -a 256 -c
.venv/bin/python - <<'PYTHON'
import csv
from pathlib import Path

root = Path("data")
with (root / "asl_lex_source.csv").open(encoding="mac_roman", newline="") as source, \
     (root / "asl_lex_frequency.csv").open("w", encoding="utf-8", newline="") as target:
    writer = csv.writer(target)
    writer.writerow(["asl_lex_code", "frequency"])
    for row in csv.DictReader(source):
        try:
            frequency = float(row["SignFrequency(M)"])
        except ValueError:
            continue
        if row["Code"] and 1 <= frequency <= 7:
            writer.writerow([row["Code"], frequency])
PYTHON
```

Run the notebook locally. This writes a rendered copy to the ignored `outputs/` directory while generating the 40-class training vocabulary and filtered manifests. The expected split sizes are 629 training, 147 validation and 483 test clips. The optional duration sample is unnecessary for training. When absent, the notebook samples from the official manifests.

```bash
mkdir -p outputs
.venv/bin/python -m ipykernel install --sys-prefix --name signbridge --display-name "Python 3.11 (SignBridge)"
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 \
  --output-dir "$PWD/outputs" notebooks/01_asl_citizen_exploration.ipynb
```

Run both preprocessing variants for the ablation, then select the model using validation and freeze before the held-out evaluation. Run these defaults in a clean checkout or separate local workspace. They generate artifacts at the paths the app expects.

```bash
.venv/bin/python preprocess_dataset.py --workers 4
.venv/bin/python preprocess_quality.py --workers 4
.venv/bin/python optimize_models.py
.venv/bin/python evaluate_models.py validate
.venv/bin/python evaluate_models.py test
./start-web.sh
```

The reproduction uses the original training code and fixed seeds. Scores and exact checkpoint bytes can vary with hardware and the software stack. Historical [Phase 5 metrics](../README.md#held-out-evaluation) document the original run.

You can also open the notebook interactively with `.venv/bin/python -m jupyterlab notebooks/01_asl_citizen_exploration.ipynb`. Keep notebook outputs local, especially rendered video cells.

## Starter vocabulary

The default shortlists 40 official glosses. Each gloss must have at least 15 training clips from 10 distinct training signers. Eligible glosses are ranked by ASL-LEX frequency, with training signer count, training clip count, and gloss as tie-breakers. The notebook reports validation and test coverage after selection and checks signer independence across the official manifests.

- `outputs/vocabulary.csv` contains the shortlist, frequency ratings, and clip and signer counts in each split.
- `outputs/splits/{train,val,test}.csv` contain the original manifest rows for the selected glosses. These manifests reference the official dataset filenames. Use the complete archive when all selected video files are needed.
- Change `TARGET_SIGNS` to a value from 30 to 50 and rerun the notebook to adjust the vocabulary.

## Phase 2 · MediaPipe Fundamentals

From the SignBridge directory, use the existing Python 3.11 environment:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python webcam_landmarks.py
```

If the existing environment has no pip, run `.venv/bin/python -m ensurepip` first. The pinned vision libraries are MediaPipe 1.2.3, OpenCV Contrib 4.14.0.94, and NumPy 2.4.6. This combination was checked on Apple Silicon macOS. OpenCV Contrib provides the `cv2` module and its native display window.

Run the demo from a Terminal session on the Mac desktop. If macOS denies access, check **System Settings → Privacy & Security → Camera** for the app launching Python and relaunch it after granting access. Press **Q** in the preview to quit. The preview is mirrored by default. Use `--no-mirror` for camera orientation or `--debug` for the feature shape, detection count, and wrist coordinates.

On macOS, SignBridge uses OpenCV's AVFoundation backend and prefers the built-in FaceTime camera when it can identify it. OpenCV sorts cameras by device ID, so an iPhone Continuity Camera can take index `0`. Use `--camera INDEX` to override the selection. Verify camera delivery independently of landmark detection with:

```bash
.venv/bin/python webcam_landmarks.py --probe-camera
```

The probe exits successfully after reading a BGR frame and prints its resolution and pixel range. With a FaceTime HD Camera and iPhone Camera attached on the development Mac, the built-in camera was OpenCV index `1`. Camera indices can change when devices connect or disconnect. [OpenCV AVFoundation implementation](https://github.com/opencv/opencv/blob/4.14.0/modules/videoio/src/cap_avfoundation_mac.mm)

The demo uses the Google Hand Landmarker v1 asset at `models/hand_landmarker.task`. Use `--model PATH` to load a different copy of the task asset. Inference runs locally. [Google Hand Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) · [Official model asset](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

### Frame features

Use `HandLandmarkExtractor` as a context manager and pass a BGR frame from OpenCV. The default mode handles independent frames. For consecutive frames from a camera or a recording, use `video=True` and pass a strictly increasing integer `timestamp_ms` for each call to `extract`. Use a fresh extractor for each video stream.

| Result | Shape and type | Meaning |
| --- | --- | --- |
| `coordinates` | `(2, 21, 3)`, `float32` | Subject's left hand, then right hand. Each hand contains 21 XYZ triplets in MediaPipe landmark order. |
| `features` | `(126,)`, `float32` | The 63 left-hand values followed by the 63 right-hand values. |
| `presence` | `(2,)`, Boolean | Left and right detection indicators. A missing hand has 21 zero XYZ triplets for that frame. |
| `detections` | Tuple of up to two detections | Landmarks, inferred handedness, and handedness confidence for visualization. |

Coordinates use MediaPipe's normalized image-space x and y and its relative z. If both predictions have the same handedness label, the higher-confidence prediction fills that feature slot and both detections stay visible. Webcam inference uses camera orientation. The preview reflects the frame and point positions together, while hand labels and feature slots continue to refer to the subject's anatomical hands. Set `input_mirrored=True` for recordings whose source pixels already have a horizontal flip.

### Tests and files

```bash
.venv/bin/python -m unittest discover -s tests -v
```

- Added `hand_landmarks.py` for reusable detection and feature packing.
- Added `webcam_landmarks.py` for capture, display, and debug controls.
- The local setup downloads `models/hand_landmarker.task`, Google's pretrained landmark detector asset.
- Added `tests/test_hand_landmarks.py` and `tests/test_webcam_landmarks.py` for features, mirroring, and camera control flow.
- Updated `requirements.txt` and this README.

## Phase 3 · Dataset preprocessing

Use the existing environment and the Phase 1 vocabulary and split manifests. The selected videos belong under `data/ASL_Citizen/videos/`; use `--dataset PATH` for an extracted ASL Citizen directory elsewhere. The hand model is reused, and upper-body pose uses the locally downloaded [MediaPipe Pose Landmarker Lite model](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).

```bash
.venv/bin/python preprocess_dataset.py --smoke 2
.venv/bin/python preprocess_dataset.py --workers 6
.venv/bin/python -m unittest discover -s tests -v
```

The full run writes `X_{train,val,test}.npy` and `y_{train,val,test}.npy` to `outputs/preprocessed/`. It also saves the vocabulary, class IDs (Phase 1 rank minus one), row-aligned sample IDs and signers, preprocessing configuration, failure list, and report. Smoke output goes to `outputs/preprocessed_smoke/`. Completed clips are cached by video content and preprocessing configuration. Rerun the same command after an interruption. The report must say `complete` before using a set of arrays.

Each clip has 30 evenly spaced decoded frame indices, including the first and last. Short clips repeat sampled frames. Features are `float32[N,30,197]` and labels are `int64[N]`. Each frame has 147 XYZ coordinates (left hand, right hand, then nose, shoulders, elbows and wrists), 49 point-presence masks, and one observed-shoulders flag. Missing points have zero coordinates. XY is centered on the shoulder midpoint and scaled by shoulder span. Hand depth stays wrist-relative. When the shoulders are unavailable, the extractor carries forward the last valid anchor or uses the image center and a fixed fallback scale.

For future webcam inference, buffer a clip window, sample it the same way, and call `UpperBodyFeatureExtractor.extract` on the sampled BGR frames with increasing timestamps. Create a fresh extractor per window and set `input_mirrored=True` if the input pixels have already been flipped.

## Phase 3.1 · Hand landmark quality

Phase 3.1 saves new arrays and comparison tables under `outputs/preprocessed_v31/` and uses a separate cache. The Phase 3 arrays, configuration, and cache are the comparison baseline. The 197 features, sample order, class IDs, and signer-independent splits are shared.

```bash
.venv/bin/python evaluate_hand_quality.py audit
.venv/bin/python evaluate_hand_quality.py experiment
.venv/bin/python preview_hand_quality.py wrist_gated_retry --trim
.venv/bin/python preprocess_quality.py --workers 8
.venv/bin/python -m unittest discover -s tests -v
```

The locked choice in `phase31_choice.json` uses the original full-frame VIDEO detector first. If it reports no hands, the pipeline tries a center crop in IMAGE mode. A retry is accepted only near a visible, same-side pose wrist. The 30-frame sampler trims only outer motion-poor regions, keeps at least 60% of the source, and leaves a 300 ms margin around the estimated motion envelope. If motion is ambiguous, it keeps the full clip. Points that remain missing are zero-filled and masked.

Development analysis and local video overlays are in `outputs/hand_quality/`. The Phase 3.1 report compares sampled-frame and motion-envelope coverage, with insufficient coverage defined as fewer than 9 of 30 frames detecting a hand. The motion envelope is an estimate from image motion and can include non-signing movements such as reaching for the camera. Coverage measures detections and can include model errors.

For future webcam inference, buffer an unmirrored BGR window, build `MotionTrace` with the capture FPS, apply `active_window`, `sampling_window`, and `indices_for`, and use a fresh `QualityFeatureExtractor` with the locked hand settings. Pass increasing source timestamps and reuse the extracted feature vector if a sampled index repeats.

## Phase 4 · Model training

From the project directory, use the existing Python environment and generated Phase 3 / 3.1 arrays:

```bash
.venv/bin/python train_models.py --device hybrid --threads 1
.venv/bin/python -m unittest discover -s tests -v
```

The measured run used PyTorch 2.15.0 on Apple Silicon. In a batch-32 benchmark, MPS was faster for LSTM-128 (6.41 vs. 11.42 ms per step); single-thread CPU was faster for LSTM-64 and GRU-128. Hybrid mode follows those results. Use `--device cpu --threads 1` when MPS is unavailable. To keep the measured artifacts while repeating a run, pass `--output PATH`. Outputs and metrics can vary across PyTorch versions and devices.

Every run used seed 1729, batch size 32, cross-entropy with 0.03 label smoothing, AdamW with initial LR 0.001 and weight decay 0.01, gradient clipping, dropout, and early stopping on validation macro F1. Training-only augmentation scales each clip uniformly by up to 6% and adds a fixed XY shift of up to 0.03 shoulder-width units. Missing points stay zero, masks stay unchanged, and time order and handedness are preserved. Validation and the paired ablation use the same sample ordering and labels. The test arrays are reserved for Phase 5.

| Model | Preprocessing | Backend | Parameters | Best epoch | Train loss / accuracy | Val loss / accuracy | Val macro F1 | Training time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU-128, 2 layers | 3.1 | CPU | 235,432 | 27 | 0.451 / 96.03% | 0.765 / 86.39% | **0.8575** | 10.9 s |
| LSTM-128, 2 layers | 3.1 | MPS | 310,312 | 31 | 0.401 / 96.03% | 0.883 / 84.35% | 0.8314 | 9.4 s |
| LSTM-64, 1 layer | 3 | CPU | 72,744 | 49 | 0.416 / 98.57% | 0.879 / 82.31% | 0.8203 | 8.7 s |
| LSTM-64, 1 layer | 3.1 | CPU | 72,744 | 64 | 0.386 / 99.52% | 0.897 / 79.59% | 0.7879 | 10.2 s |

The Phase 3.1 GRU won on validation macro F1. It had fewer parameters than LSTM-128 and a smaller best-epoch training–validation accuracy gap. The CPU LSTM-64 ablation held the architecture, seed, optimizer and augmentation settings fixed. In that paired run, Phase 3.1 lowered validation macro F1 by 0.0324 and accuracy by 2.72 percentage points. This is evidence for one architecture and seed.

`outputs/models_phase4/` contains the learning curves, comparison CSV, per-epoch histories, best checkpoints, and training and device reports. `selected/` contains the portable checkpoint, architecture, class mapping, and byte-for-byte copy of its source preprocessing configuration. Load the checkpoint with `sign_models.load_checkpoint`. The model accepts `(batch, 30, 197)` inputs and returns `(batch, 40)` logits.

## Phase 5 · Optimization and held-out evaluation

The measured artifacts are under `outputs/models_phase5/`. Reproduce the experiments into a fresh directory:

```bash
.venv/bin/python optimize_models.py --output outputs/models_phase5_reproduction
.venv/bin/python evaluate_models.py validate --output outputs/models_phase5_reproduction
.venv/bin/python evaluate_models.py test --output outputs/models_phase5_reproduction
.venv/bin/python -m unittest discover -s tests -v
```

All preprocessing comparisons used the same CPU, one thread, seed 1729, and the same optimizer, augmentation, and early-stopping rules. The paired results are validation macro F1.

| Architecture | Phase 3 | Phase 3.1 |
| --- | ---: | ---: |
| LSTM-64, 1 layer | 0.8203 | 0.7879 |
| LSTM-128, 2 layers | 0.8150 | 0.7988 |
| GRU-128, 2 layers | 0.8246 | 0.8575 |

The two GRU baselines were strongest in the paired screen. These are mean ± sample standard deviation across seeds 1729, 3037, and 6143. One-factor screening tested LR 0.0007 and 0.0014, hidden width 96, head dropout 0.35, weight decay 0.03, and removing augmentation. LR 0.0007 was the best screened variant and was confirmed on the other two seeds.

| GRU-128 finalist | Validation macro F1 | Validation accuracy |
| --- | ---: | ---: |
| Phase 3.1, baseline LR 0.001 | **0.8631 ± 0.0191** | 87.07% ± 1.80 pp |
| Phase 3.1, LR 0.0007 | 0.8628 ± 0.0145 | 87.07% ± 1.36 pp |
| Phase 3, baseline LR 0.001 | 0.8197 ± 0.0117 | 82.54% ± 0.79 pp |

Selection used the highest three-seed mean validation macro F1 and the checkpoint closest to that mean within the winning configuration. The frozen model is the Phase 3.1 GRU-128, seed 1729, epoch 27. The learning-rate difference was small relative to seed variation. The model, exact preprocessing configuration, class mapping, and validation-selected threshold were hashed before the test arrays were opened.

| Held-out metric | Result |
| --- | ---: |
| Clips / unseen signers | 483 / 11 |
| Top-1 accuracy | 75.16% (363/483) |
| Top-3 accuracy | 94.00% (454/483) |
| Macro / weighted F1 | 0.7557 / 0.7516 |
| Unseen-signer top-1 accuracy range | 60.87%–90.24% |
| Parameters / checkpoint size | 235,432 / 952,905 bytes |
| CPU latency mean / p95 | 0.593 / 0.612 ms |

CPU latency is a warmed batch-1 forward pass over precomputed features on one Apple Silicon CPU thread. It excludes MediaPipe, video decoding, and file I/O. The test results include every clip.

In validation, hand coverage had near-zero correlation with error (r = −0.022). Accuracy was 82.1% for 56 clips with 30–49% hand coverage and 89.2% for 83 clips with 50–69% coverage. The smallest and largest coverage groups had only five and three clips. A 0.50 confidence cutoff raised validation accuracy among accepted clips from 86.39% to 90.70% and rejected 12.24%. On test, the same frozen cutoff gave 84.50% accuracy among accepted clips and rejected 19.88%. These rejection measurements cover known signs only. Unsupported signs were outside the evaluation.

LETMESEE/WEWILLSEE was the largest confusion in validation (3) and test (12). THANKYOU/GOOD accounted for eight test errors. In the reviewed frames, the first pair shares a two-finger pose near the face, while the second shows a similar movement away from the chin. One THANKYOU clip was predicted as GOOD with 94.68% confidence, despite the true sign ranking second. These frames illustrate the errors without establishing their causes.

The output includes the run histories and settings, preprocessing ablation, per-class metrics, confusion matrices, signer performance, validation rejection curve, and row-aligned failure examples. The sample images in the failure sheet come from the local ASL Citizen archive.

## Phase 6 · OpenCV recognition test

```bash
.venv/bin/python recognize_webcam.py --mode manual
.venv/bin/python recognize_webcam.py --mode auto
.venv/bin/python recognize_webcam.py --mode manual --video data/ASL_Citizen/videos/799770954333842-DOG.mp4
.venv/bin/python verify_recognition.py
.venv/bin/python -m unittest discover -s tests -v
```

Use **Space** to start and stop a manual capture and **M** to switch modes. Allow camera access for Terminal if prompted. Use **[** or **]** to select a transcript entry, **E** to edit it, **Enter** to save, **U** to undo the last entry, **C** to clear, and **Q** to quit. The preview mirrors the webcam by default and accepts `--no-mirror` or `--camera INDEX`. Playback uses source orientation.

The recognizer loads the frozen model, class mapping, and exact Phase 3.1 configuration from `outputs/models_phase5/final/`. Each isolated event uses the same motion trim and 30-frame feature path as offline preprocessing. Automatic mode uses sustained motion to start and roughly half a second of quiet to finish. A capture can commit at most one transcript entry. A later, separate capture can commit the same sign. Give automatic mode time to display its result before signing again.

The unchanged 0.50 cutoff is combined with agreement across two of three order-preserving temporal views and checks for motion, visible hands, and visible shoulders. The panel shows the primary view's top three scores even when confidence or temporal agreement prevents a transcript entry. Short, static, or poorly framed captures can be rejected before classification.

On 12 known validation replays, eight generated transcript entries and seven were correct. Three of ten unsupported validation signs were still accepted as known. These small replay sets illustrate failure modes and do not establish live accuracy or reliable unsupported-sign detection. A development replay matched Phase 3.1 bit for bit. The idle replay generated no automatic event, and the native window recorded two separate DOG1 entries in a controlled repeat.

The measured compute time on fully scored replay clips was 1.20 s mean and 1.58 s p95, including motion preprocessing, landmark extraction, and model scoring. The native FaceTime check displayed valid 1280×720 frames and measured 1.20 s from manual finish to result on one unlabeled live capture. Two automatic native-window replays displayed results 1.73–1.77 s after the last detected movement, including the quiet wait. These are single-machine measurements. Labeled live signing accuracy, continuous signing, and short gaps between signs still need manual testing.

Reports are in `outputs/realtime_phase6/`. The frozen checkpoint and held-out results stay in the Phase 5 output directory.

### Phase 6 · Live reliability and practice

Run labeled, hands-free THANKYOU practice with local diagnostics:

```bash
.venv/bin/python recognize_webcam.py --practice THANKYOU --diagnostics outputs/live-diagnostics
```

Put both shoulders and hands in view. Press **Space** once, settle your hands during **GET READY**, then sign once when **SIGN NOW** appears. The take ends after 2.8 seconds. Wait for the result before starting the next attempt. `--take-seconds` accepts 1–4.5 seconds. For a comparison using the original start/stop keys, add `--manual-controls direct` and press **Space** at both boundaries. Use the same framing and gloss for both runs.

The panel and terminal report accuracy across completed attempts, rejection rate, and the most frequent wrong accepted labels. With diagnostics enabled, each completed capture is saved in its own directory with original, undecorated BGR frames, relative frame timestamps, extracted features, hand coverage, capture duration, motion and trim windows, sampled source indices, top-three scores, and rejection reason. If diagnostic-only scores exist for a quality-rejected capture, those scores cannot append to the transcript. The session folder is local and private to your account. Raw frames take significant disk space. Omit `--diagnostics` to practice without saving footage.

The live sampler aligns irregular arrivals to a uniform clock using the nearest actual frames. It runs the frozen Phase 3.1 motion and landmark path on those frames. Prerecorded inputs use their original frame order. The FaceTime timing check measured a 34 ms median and 81.5 ms p95 interval with the preview enabled. `investigate_live.py` reproduces the training-clip comparison and writes `outputs/realtime_phase6/reliability_investigation.json`. The THANKYOU clip produced bit-identical features and scores offline and through the runtime. The controlled reach test included scene cuts. Direct capture scored 39.0% for THANKYOU and was rejected, while the timed take excluded the reach footage and scored 88.9%. A native-window test recorded two timed replays, both correctly recognized. These tests isolate possible failure mechanisms. Labeled webcam practice is still needed to measure the improvement on your signing.

## Phase 7 · Web recognition studio

From the project directory, keep the Phase 5 artifacts in `outputs/models_phase5/final/` and reuse the project’s Python environment. The frontend build uses pnpm and Node.js 20.19+ or 22.12+.

```bash
.venv/bin/python -m pip install -r requirements-web.txt
pnpm --dir web install --frozen-lockfile
./start-web.sh
```

Open [SignBridge](http://127.0.0.1:8000) in a current desktop browser. The script builds the frontend and starts FastAPI on localhost. If your desktop app bundles a restricted Node executable, set `SIGNBRIDGE_NODE` to the absolute path of a standalone Node executable.

- Choose a camera, click **Start camera**, and allow camera access for this local site. The app requests video only. Optional landmark overlays and the mirrored preview leave the model’s input orientation intact.
- In **Manual** mode, click **Record sign**, settle during the countdown, then sign once. In **Automatic** mode, pause between signs so the recognizer can detect each boundary. To demo without a camera, choose **Replay clip**, open `data/ASL_Citizen/videos/7535449770372906-THANK YOU.mp4`, and click **Analyze clip**.
- Review the three predictions, choose an alternative if needed, and confirm the entry. You can edit, undo, or clear entries before clicking **Speak**. **Speak entries when confirmed** is off by default. Speech uses voices available to your browser.
- **Dictionary** lists and searches all 40 supported glosses. Unsupported signs can still receive high-confidence predictions. **Model info** shows the Phase 5 held-out benchmark. Live results depend on framing, timing, lighting, and signing. Processing latency measures clip preprocessing and inference after capture. The local server processes frames in memory and the transcript stays in the page until reload.

Run the Python suite from the project directory. With the local server running and Google Chrome installed, run the browser suite in a second terminal. The browser suite uses the local training clip and a temporary synthetic camera for permission and disconnect tests.

```bash
.venv/bin/python -m unittest discover -s tests -v
pnpm --dir web test
```

Set `SIGNBRIDGE_TEST_CAMERA=1` for the browser suite to also open the default physical camera and complete a timed capture. This requires macOS camera access for Chrome. For a labeled live check, sign THANKYOU in manual mode, then repeat in automatic mode with a pause before and after the sign.
