"""Run the SignBridge hand landmark webcam demo."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns, sleep

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from hand_landmarks import DEFAULT_MODEL, HAND_ORDER, FrameLandmarks, HandLandmarkExtractor


WINDOW_NAME = "SignBridge Hand Landmarks"
HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
HAND_COLORS = {"Left": (255, 210, 70), "Right": (90, 230, 130)}
MAX_EMPTY_READS = 15
STARTUP_TIMEOUT_NS = 4_000_000_000


def default_camera_index() -> int:
    """Prefer the built-in Mac camera when OpenCV lists Continuity Camera first."""
    if sys.platform != "darwin":
        return 0
    try:
        inventory = subprocess.run(
            ["/usr/sbin/system_profiler", "-json", "SPCameraDataType"],
            capture_output=True, text=True, check=True, timeout=2,
        )
        cameras = json.loads(inventory.stdout)["SPCameraDataType"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return 0

    # OpenCV's AVFoundation backend sorts camera indices by device unique ID.
    cameras = sorted(
        (camera for camera in cameras if camera.get("spcamera_unique-id")),
        key=lambda camera: camera["spcamera_unique-id"],
    )
    return next(
        (index for index, camera in enumerate(cameras)
         if camera.get("spcamera_model-id", "").startswith("FaceTime")),
        0,
    )


def read_camera_frame(capture: cv2.VideoCapture) -> NDArray[np.uint8] | None:
    ok, frame = capture.read()
    if ok and frame is not None and frame.size and frame.dtype == np.uint8 and frame.shape[2:] == (3,):
        return frame
    return None


def draw_overlay(
    frame: NDArray[np.uint8],
    landmarks: FrameLandmarks,
    fps: float,
    *,
    mirrored: bool,
    debug: bool,
) -> NDArray[np.uint8]:
    display = cv2.flip(frame, 1) if mirrored else frame.copy()
    height, width = display.shape[:2]
    for detection in landmarks.detections:
        scaled = np.rint(detection.landmarks[:, :2] * (width - 1, height - 1)).astype(int)
        if mirrored:
            scaled[:, 0] = width - 1 - scaled[:, 0]
        pixels = [tuple(point) for point in scaled]
        color = HAND_COLORS[detection.handedness]
        for connection in HAND_CONNECTIONS:
            cv2.line(display, pixels[connection.start], pixels[connection.end], color, 2, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(display, point, 3, color, -1, cv2.LINE_AA)
        x, y = pixels[0]  # Wrist
        label_origin = (max(0, min(x + 8, width - 65)), max(18, min(y, height - 5)))
        put_text(display, detection.handedness, label_origin, color)

    put_text(display, f"FPS {fps:.1f}  |  Q to quit", (12, 24))
    if debug:
        put_text(
            display,
            f"Features {landmarks.features.shape}  |  Detections {len(landmarks.detections)}",
            (12, 48),
        )
        for slot, side in enumerate(HAND_ORDER):
            if landmarks.presence[slot]:
                x, y, z = landmarks.coordinates[slot, 0]
                detail = f"wrist x={x:.3f} y={y:.3f} z={z:.3f}"
            else:
                detail = "missing"
            put_text(display, f"{side}: {detail}", (12, 72 + slot * 24), HAND_COLORS[side])
    return display


def put_text(
    frame: NDArray[np.uint8], text: str, origin: tuple[int, int], color: tuple[int, int, int] = (255, 255, 255)
) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def run_webcam(
    camera_index: int, model_path: Path, *, mirrored: bool, debug: bool, probe: bool = False
) -> None:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    window_open = False
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera_index}. Check macOS camera permissions or try --camera INDEX."
            )

        deadline = monotonic_ns() + STARTUP_TIMEOUT_NS
        frame = read_camera_frame(capture)
        while frame is None and monotonic_ns() < deadline:
            sleep(0.03)
            frame = read_camera_frame(capture)
        if frame is None:
            raise RuntimeError(f"Camera {camera_index} opened but delivered no BGR frames. Try --camera INDEX.")
        if probe:
            height, width = frame.shape[:2]
            print(f"Camera {camera_index} ({capture.getBackendName()}): {width}x{height} BGR uint8 frame, "
                  f"pixel range {frame.min()}–{frame.max()}.")
            return

        with HandLandmarkExtractor(model_path, video=True) as extractor:
            start_ns = monotonic_ns()
            previous_ns = start_ns
            timestamp_ms = -1
            fps = 0.0
            empty_reads = 0
            while True:
                if frame is not None:
                    empty_reads = 0
                    now_ns = monotonic_ns()
                    timestamp_ms = max(timestamp_ms + 1, (now_ns - start_ns) // 1_000_000)
                    landmarks = extractor.extract(frame, timestamp_ms=timestamp_ms)
                    shown_ns = monotonic_ns()
                    instantaneous_fps = 1e9 / max(1, shown_ns - previous_ns)
                    fps = 0.9 * fps + 0.1 * instantaneous_fps if fps else instantaneous_fps
                    previous_ns = shown_ns
                    display = draw_overlay(frame, landmarks, fps, mirrored=mirrored, debug=debug)
                    cv2.imshow(WINDOW_NAME, display)
                    window_open = True
                else:
                    empty_reads += 1
                    if empty_reads >= MAX_EMPTY_READS:
                        raise RuntimeError(f"Camera {camera_index} stopped delivering frames.")

                key = cv2.waitKey(1 if empty_reads == 0 else 30) & 0xFF
                if key in (ord("q"), ord("Q")):
                    return
                frame = read_camera_frame(capture)
    finally:
        capture.release()
        if window_open:
            cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="OpenCV camera index (default: built-in camera on macOS if found)")
    parser.add_argument("--probe-camera", action="store_true", help="Read one BGR frame without opening a preview")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to the Hand Landmarker .task file")
    parser.add_argument("--no-mirror", action="store_true", help="Show the webcam in camera orientation")
    parser.add_argument("--debug", action="store_true", help="Overlay feature shape, detection count, and wrist XYZ")
    args = parser.parse_args()
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be a nonnegative index")
    camera_index = args.camera if args.camera is not None else default_camera_index()
    try:
        run_webcam(camera_index, args.model, mirrored=not args.no_mirror, debug=args.debug, probe=args.probe_camera)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"SignBridge: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
