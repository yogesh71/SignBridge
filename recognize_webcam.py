"""OpenCV testing interface for frozen SignBridge recognition."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic_ns, sleep

import cv2
import numpy as np
import torch

from hand_landmarks import HandLandmarkExtractor
from hand_quality import scale_frame
from recognition import Capture, FROZEN, InferenceEngine, Mode, Prediction, RecognitionSession, State
from recognition_diagnostics import DiagnosticsRecorder, PracticeStats
from webcam_landmarks import (
    MAX_EMPTY_READS, STARTUP_TIMEOUT_NS, default_camera_index, draw_overlay, put_text, read_camera_frame,
)


TITLE = "SignBridge | Recognition Test"
COLORS = {
    State.IDLE: (220, 220, 220), State.SIGNING: (245, 201, 93), State.PROCESSING: (140, 200, 250),
    State.RECOGNIZED: (122, 231, 151), State.UNCERTAIN: (134, 171, 249),
}


def clock_ms() -> int:
    return monotonic_ns() // 1_000_000


class Interface:
    def __init__(self, session: RecognitionSession, *, live: bool, practice: PracticeStats | None = None) -> None:
        self.session = session
        self.live = live
        self.practice = practice
        self.selected: int | None = None
        self.editing: str | None = None
        self.latency_ms: float | None = None

    def controls(self, key: int) -> tuple[bool, Capture | None]:
        if self.editing is not None:
            if key in (10, 13):
                self.session.transcript.replace(self.selected, self.editing)
                self.editing = None
            elif key == 27:
                self.editing = None
            elif key in (8, 127):
                self.editing = self.editing[:-1]
            elif 32 <= key <= 126 and len(self.editing) < 48:
                self.editing += chr(key)
            return False, None

        transcript = self.session.transcript
        if key in (ord("q"), ord("Q"), 27):
            return True, None
        if key == ord(" "):
            return False, self.session.toggle_manual(clock_ms() if self.live else None)
        if key in (ord("m"), ord("M")):
            target = Mode.AUTOMATIC if self.session.mode is Mode.MANUAL else Mode.MANUAL
            self.session.set_mode(target)
        elif key in (ord("u"), ord("U")):
            transcript.undo()
            self.selected = None
        elif key in (ord("c"), ord("C")):
            transcript.clear()
            self.selected = None
        elif transcript.entries and key in (ord("["), ord("]"), ord("e"), ord("E")):
            current = len(transcript.entries) - 1 if self.selected is None else self.selected
            current = min(current, len(transcript.entries) - 1)
            if key in (ord("["), ord("]")):
                self.selected = max(0, min(len(transcript.entries) - 1, current + (1 if key == ord("]") else -1)))
            else:
                self.selected = current
                self.editing = transcript.entries[current]
        return False, None

    def panel(self, image: np.ndarray, fps: float) -> np.ndarray:
        height, width = image.shape[:2]
        extra = 52 if self.practice is not None else 0
        display = cv2.copyMakeBorder(image, 0, 209 + extra, 0, max(0, 690 - width),
                                     cv2.BORDER_CONSTANT, value=(28, 24, 22))
        session = self.session
        countdown = session.countdown_ms
        status = f"GET READY  {countdown / 1000:.1f}s" if countdown else session.state.value.upper()
        if session.timed and session.mode is Mode.MANUAL and session.state is State.SIGNING:
            status = "SIGN NOW"
        put_text(display, f"{session.mode.value.upper()}   {status}      {fps:.1f} FPS",
                 (12, height + 25), COLORS[session.state])
        result = session.result
        if result is not None:
            label = result.gloss or "Uncertain"
            put_text(display, f"Prediction: {label}   {result.reason}", (12, height + 53), COLORS[result.state])
            candidates = "  |  ".join(f"{c.gloss} {c.score:.0%}" for c in result.candidates)
            put_text(display, f"Top 3: {candidates or '—'}".replace("—", "-"), (12, height + 80))
            if result.total_ms:
                caption = f"Processing: {result.total_ms:.0f} ms"
                if self.latency_ms is not None:
                    caption += f"   End-to-end after boundary: {self.latency_ms:.0f} ms"
                put_text(display, caption, (12, height + 107))
        else:
            put_text(display, "Prediction: -", (12, height + 53))
            put_text(display, "Top 3: -", (12, height + 80))
        if self.editing is not None:
            caption = f"Edit #{self.selected + 1}: {self.editing}_"
            help_text = "Enter save   Esc cancel   Backspace delete"
        else:
            parts = [f"[{label}]" if i == self.selected else label for i, label in enumerate(session.transcript.entries)]
            text = "  ".join(parts)
            while text and cv2.getTextSize("Transcript: " + text, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)[0][0] > display.shape[1] - 24:
                _, separator, text = text.partition("  ")
                if not separator:
                    break
            caption = f"Transcript: {text or '-'}"
            capture_hint = "Space timed take" if session.timed and session.mode is Mode.MANUAL else "Space start/stop"
            help_text = f"{capture_hint}   M mode   [ ] select   E edit   U undo   C clear   Q quit"
        put_text(display, caption, (12, height + 149))
        put_text(display, help_text, (12, height + 183), (173, 197, 211))
        if self.practice is not None:
            stats = self.practice.summary()
            status = f"Target {stats['intended_gloss']}    Attempts {stats['attempts']}"
            if stats["attempts"]:
                status += f"    Accuracy {stats['accuracy']:.0%}    Rejection {stats['rejection_rate']:.0%}"
            put_text(display, status, (12, height + 215))
            errors = "  ".join(f"{gloss} x{count}" for gloss, count in list(stats["misclassifications"].items())[:3])
            put_text(display, f"Common wrong predictions: {errors or '-'}", (12, height + 240), (173, 197, 211))
        return display


def run_window(
    engine: InferenceEngine, mode: Mode, camera_index: int | None, video: Path | None, mirrored: bool, *,
    recorder: DiagnosticsRecorder | None = None, practice: PracticeStats | None = None,
    timed: bool = False, take_seconds: float = 2.8,
):
    live = video is None
    if live:
        camera_index = default_camera_index() if camera_index is None else camera_index
        capture = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
    else:
        capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    window_open = False
    pending: tuple[Future, Capture, int] | None = None

    def process(event: Capture) -> Prediction:
        if recorder is None:
            return engine.infer(event)
        result, details = engine.analyze(event, diagnostics=True)
        try:
            recorder.write_attempt(event, result, details, intended=practice.intended if practice else None)
        except (OSError, ValueError) as error:
            print(f"Could not save diagnostic capture {event.event_id}: {error}", file=sys.stderr)
        return result

    def finish(future: Future, event: Capture) -> Prediction:
        try:
            result = future.result()
        except (RuntimeError, ValueError, cv2.error) as error:
            print(f"Recognition failed for capture {event.event_id}: {error}", file=sys.stderr)
            result = Prediction(event.event_id, State.UNCERTAIN, reason="Landmark processing failed")
        if practice is not None:
            practice.record(result)
        return result

    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open source. Check Camera permissions or try --camera INDEX.")
        deadline = monotonic_ns() + STARTUP_TIMEOUT_NS
        frame = read_camera_frame(capture)
        while live and frame is None and monotonic_ns() < deadline:
            sleep(.03)
            frame = read_camera_frame(capture)
        if frame is None:
            raise RuntimeError("The source opened but produced no valid BGR frames.")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or not 1 <= source_fps <= 120:
            source_fps = 30.0
        session = RecognitionSession(mode, source_fps, edge=engine.edge, live=live,
                                     record_raw=recorder is not None, timed=timed, take_seconds=take_seconds,
                                     track_attempts=practice is not None)
        ui = Interface(session, live=live, practice=practice)
        previous_ms = -1
        preview_ms = -100
        index = 0
        fps = 0.0
        empty = 0
        play_start = clock_ms()
        display = None
        with HandLandmarkExtractor(video=True) as preview, ThreadPoolExecutor(max_workers=1) as worker:
            while True:
                if pending is not None and pending[0].done():
                    future, event, submitted = pending
                    result = finish(future, event)
                    session.resolve(result)
                    ui.latency_ms = clock_ms() - event.boundary_ms if live else (
                        event.finish_ms - event.boundary_ms + clock_ms() - submitted
                    )
                    pending = None
                if frame is not None:
                    now = max(previous_ms + 1, clock_ms() if live else round(index * 1000 / source_fps))
                    if previous_ms >= 0:
                        current = 1000 / (now - previous_ms)
                        fps = .9 * fps + .1 * current if fps else current
                    previous_ms = now
                    event = session.feed(frame, now)
                    if event is not None:
                        pending = worker.submit(process, event), event, clock_ms()
                    preview_frame = scale_frame(frame, 840)
                    if now - preview_ms >= 80:
                        landmarks = preview.extract(scale_frame(frame, 640), timestamp_ms=now)
                        preview_ms = now
                    display = draw_overlay(preview_frame, landmarks, fps, mirrored=mirrored, debug=False)
                    empty = 0
                    index += 1
                elif live:
                    empty += 1
                    if empty >= MAX_EMPTY_READS:
                        raise RuntimeError("Camera stopped delivering frames.")
                cv2.imshow(TITLE, ui.panel(display, fps))
                window_open = True
                if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                delay = 1 if live else max(1, min(35, round(play_start + index * 1000 / source_fps - clock_ms())))
                stop, event = ui.controls(cv2.waitKey(delay) & 0xFF)
                if stop:
                    break
                if event is not None:
                    pending = worker.submit(process, event), event, clock_ms()
                frame = read_camera_frame(capture)
    finally:
        capture.release()
        if window_open:
            cv2.destroyAllWindows()
        if pending is not None and practice is not None:
            finish(pending[0], pending[1])
        if practice is not None:
            print(json.dumps(practice.summary(), indent=2))
            if recorder is not None:
                try:
                    recorder.write_summary(practice)
                except OSError as error:
                    print(f"Could not save practice summary: {error}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[mode.value for mode in Mode], default="manual")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", type=int, help="OpenCV camera index; defaults to FaceTime on macOS")
    group.add_argument("--video", type=Path, help="Preview a prerecorded development video")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--diagnostics", type=Path, metavar="DIRECTORY",
                        help="Save raw frames, features, timestamps and prediction metadata locally")
    parser.add_argument("--practice", metavar="GLOSS", help="Score repeated attempts at the intended frozen gloss")
    parser.add_argument("--manual-controls", choices=("direct", "timed"),
                        help="Timed takes start after a countdown and stop hands-free; default in practice mode")
    parser.add_argument("--take-seconds", type=float, default=2.8, help="Timed recording duration (1–4.5 seconds)")
    args = parser.parse_args()
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative")
    if not 1 <= args.take_seconds <= 4.5:
        parser.error("--take-seconds must be between 1 and 4.5")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    try:
        engine = InferenceEngine(args.frozen)
        intended = args.practice.strip().upper() if args.practice is not None else None
        if intended is not None and intended not in engine.glosses:
            parser.error("--practice must name a frozen gloss. See outputs/models_phase5/final/class_mapping.json")
        practice = PracticeStats(intended) if intended is not None else None
        recorder = DiagnosticsRecorder(args.diagnostics, threshold=engine.threshold, intended=intended) if args.diagnostics else None
        if recorder:
            print(f"Saving completed captures locally in {recorder.path}")
        controls = args.manual_controls or ("timed" if practice is not None else "direct")
        run_window(engine, Mode(args.mode), args.camera, args.video, mirrored=not args.no_mirror and args.video is None,
                   recorder=recorder, practice=practice, timed=controls == "timed", take_seconds=args.take_seconds)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"SignBridge: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
