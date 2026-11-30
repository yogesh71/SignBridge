# SignBridge technical architecture

SignBridge recognizes individual signs from a 40-gloss vocabulary and speaks a user-confirmed transcript. The supported input is a single camera view of a signer’s upper body with a pause around each sign.

| Layer | Responsibility |
| --- | --- |
| `web/src/useStudio.ts` | Selects and releases a camera or decodes a local file. Browser display mirroring is independent of the raw pixel stream. One frame awaits acknowledgement at a time. |
| `web_app.py` | FastAPI serves the compiled app and a same-origin WebSocket. A 20-byte little-endian header carries sequence number, dimensions and time before RGBA bytes. Invalid dimensions, nonmonotonic input, and excessive sessions are handled at the edge. Optional preview hand tracking runs independently of classifier features. |
| `recognition.py` | A bounded frame buffer feeds Manual countdown capture or a motion-based Automatic state machine. Quiet time separates events even if their glosses are identical. Capture-limit and source-end handling resolve incomplete windows. |
| `preprocess_quality.py`, `hand_quality.py`, `phase3_features.py` | The frozen path trims a motion envelope, uniformly samples 30 frames, extracts anatomical left/right hands and upper-body pose, and normalizes against shoulder position and span. Pose-wrist proximity gates hand retries. Coordinate masks preserve missingness. |
| `sign_models.py`, `recognition.py` | The two-layer GRU-128 expects batch × 30 × 197 and scores 40 classes. Coverage checks, a 0.50 validation-selected threshold and agreement on two of three temporal views determine automatic acceptance. |
| `web/src/main.tsx` | Displays the ranked candidates and explicit confirmation. A connection-scoped event ID maps each event to a single editable entry. The browser Web Speech API reads entries after explicit confirmation. |

The CPU inference engine validates the checkpoint, class map, Phase 3.1 configuration, exact landmark bundles and preprocessing module checksums on startup. FastAPI also checks that the held-out report identifies the loaded checkpoint. The app keeps video frames in memory. Release and replay tools write recordings only when invoked explicitly.

The latency label starts after capture closes. It includes motion preprocessing, landmark extraction and scoring. A camera user also experiences the recording window, the automatic quiet wait when applicable, and browser transport.
