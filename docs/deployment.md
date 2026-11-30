# Local production deployment and asset notices

The deployment target is one macOS arm64 host with Python 3.11, Node 24 and pnpm 11. FastAPI serves the compiled React bundle and WebSocket on the same origin. The loopback listener uses one process and the frozen asset verification occurs at startup.

## Prepare assets

Generate or place your authorized frozen run in `outputs/models_phase5/final/` and its matching `evaluation_report.json` in `outputs/models_phase5/test/`. The frozen checkpoint SHA-256 is `c2ef9077cc4d510360127d9735e9208b858f36a1faa9e99956a6d865d1c6ce5d`. That checksum identifies the benchmark checkpoint. For a fresh authorized reproduction, follow the [clean checkout recipe](reproduction.md#reproduce-from-a-clean-checkout). The server verifies each locally reproduced checkpoint against its own freeze record and matching evaluation report.

Get the two MediaPipe task bundles directly from Google when they are absent:

```bash
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o models/hand_landmarker.task
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o models/pose_landmarker_lite.task
shasum -a 256 -c deploy/landmarks.sha256
```

MediaPipe source is Apache-2.0. Google’s model cards list Apache-2.0 for the hand tracking models and BlazePose GHUM 3D. The local setup fetches pinned task bundles from the publisher and verifies their hashes. [Framework license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) · [Hand model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20%28Lite_Full%29%20with%20Fairness%20Oct%202021.pdf) · [Pose model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf)

## Run the production build

Follow the locked install in the [README](../README.md). Run `./start-web.sh` to build and serve. On later runs, `./start-web.sh --serve-only` reuses the existing production bundle. Defaults are loopback and port 8000. If the desktop app’s bundled Node cannot load Vite’s native dependencies, set `SIGNBRIDGE_NODE` to an absolute path to standalone Node.

Use the following command for HTTPS with a localhost certificate trusted by your browser. The certificate needs a SAN for the hostname or IP you open. Keep the private key outside version control.

```bash
PORT=8443 SIGNBRIDGE_TLS_CERT=/absolute/path/localhost.crt \
  SIGNBRIDGE_TLS_KEY=/absolute/path/localhost.key ./start-web.sh --serve-only
```

Open `https://localhost:8443` with a certificate for localhost or `https://127.0.0.1:8443` with a certificate for that address. The front end derives `wss://` from HTTPS. Allow the camera for that origin and confirm that **Connected** appears. `GET /api/info` verifies the benchmark and 40-class mapping are available. For a private local presentation, ordinary `http://127.0.0.1:8000` supports camera access on Chrome.

## ASL Citizen and publication

The Microsoft Research terms limit use of the Materials to noncommercial, non-revenue-generating research, subject to participant consent. They restrict redistribution of the data and modifications, sharing or hosted provision of the Materials, and handling of personal data. Section 5 permits publication of results without including a material or substantial part of the Materials. [Microsoft Research dataset license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/)

The terms do not expressly resolve distribution of an independently trained checkpoint or public inference backed by it. Keep raw videos, landmarks, weights, per-sample reports, and participant-footage recordings local. For public checkpoint distribution or hosted inference, seek written clarification from Microsoft’s ASL Citizen team and the project owner’s authorization. The portfolio screenshots and aggregate confusion matrix in this checkout contain no participant images. [ASL Citizen project and contact](https://www.microsoft.com/en-us/research/project/asl-citizen/)

## Reproduce the camera-path integration test

With the licensed development clips in place, generate a local-only fixture and pass its absolute path to the Chrome test. The fixture uses the DOG development clip with quiet pauses and moves through the actual camera API, MediaPipe, GRU, transcript, and speech. It occupies about 230 MB.

```bash
PYTHONPATH=. .venv/bin/python tests/make_camera_fixture.py private/camera-test.y4m
SIGNBRIDGE_TEST_CAMERA_FIXTURE="$PWD/private/camera-test.y4m" pnpm --dir web test
```

The HTTPS verification used a disposable localhost certificate. The command-line check trusted that certificate explicitly. The isolated Chrome test scoped the certificate exception to its exact public key. A normal browser session requires a trusted certificate.
