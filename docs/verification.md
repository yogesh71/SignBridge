# Phase 8 verification

Verified on November 26, 2026, on macOS arm64 with Python 3.11.18, Node 24 and Chrome.

| Check | Observed result |
| --- | --- |
| Python suite | 57 passed, including the WebSocket transport, replay boundaries, and origin checks. |
| Dependency locks | A clean 122-package Python install passed pip check and loaded the 40-class frozen engine. A fresh pnpm install from the locked cache restored all frontend packages. |
| Browser integration | Manual THANKYOU replay classified correctly. Candidate replacement, transcript editing, undo, clear, requested speech, confirmation speech, and dictionary search passed. |
| Permission and connection handling | Blocked permission showed a camera error. Granting permission allowed capture. Dropping the socket released the stream, and Start camera reconnected. |
| HTTPS and hardware | Local HTTPS loaded the verified model and negotiated WSS. The physical FaceTime camera delivered 640×480 frames and completed a timed capture. That unlabeled capture reported Uncertain. |
| Automatic camera path | A prerecorded clip supplied to Chrome as a camera source produced 12 landmark-bearing replies and two distinct DOG1 events. Both confirmed entries were spoken. WSS processing-state to result timings were 1.294 s and 1.456 s. |
| Idle and unsupported | Static video produced no automatic event and manual capture rejected it. Three of ten unsupported development replays were accepted as known. |
| Preprocessing parity | The DOG development clip produced bit-identical 30 × 197 features offline and through the Phase 6 replay path. |
| Artifact integrity | The frozen checkpoint, original held-out evaluation, landmark bundles, Phase 1 manifests and original preprocessing files matched their recorded SHA-256 values. |

The final browser suite passed all four tests on HTTP. All four scenarios also passed on the loopback HTTPS build. The notebook source cells are unchanged. The original local notebook with rendered outputs is stored in the ignored private directory.

The fresh development replay run measured 1.098 s mean and 1.256 s p95 for fully scored clips. The browser timings include response transit after the Processing message. These are single-machine development measurements. The held-out benchmark remains the original Phase 5 evaluation.

The [local HTTPS procedure](deployment.md) describes the temporary certificate and the prerecorded camera test. The private approximately 11-second MP4 records the real studio and development replay, with no audio track. Browser speech completion was checked separately.
