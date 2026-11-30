"""Write local side-by-side ASL Citizen detection overlays for development clips."""

import argparse

import cv2
import numpy as np
import pandas as pd

from evaluate_hand_quality import AUDIT, DATA, DEV_SPLITS, baseline_inputs
from hand_quality import (
    EXPERIMENTS, QualityFeatureExtractor, QualityHands, active_window, indices_for, read_source_frames,
    sampling_window, scan_motion,
)


def inspect_examples(configuration: str, trim: bool) -> None:
    ledger = pd.DataFrame([{**row._asdict(), "baseline_detected": int(hands.sum())}
                           for row, hands in baseline_inputs()])
    examples = []
    for split in DEV_SPLITS:
        subset = ledger.loc[ledger.split.eq(split)].sort_values(["baseline_detected", "video_file"])
        for band, sample in (("low", subset.iloc[0]), ("high", subset.iloc[-1])):
            examples.append((f"{split}_{band}", sample))
    experiment = AUDIT / "experiments_by_clip.csv"
    if experiment.is_file() and configuration != "baseline":
        rows = pd.read_csv(experiment)
        matched = rows.loc[rows.split.eq("val") & rows.sampling.eq("full")].pivot(
            index="video_file", columns="configuration", values="detected_frames"
        )
        if configuration in matched:
            gain = matched[configuration] - matched["baseline"]
            if gain.max() > 0:
                sample = ledger.loc[ledger.video_file.eq(gain.idxmax())].iloc[0]
                if all(sample.video_file != row.video_file for _, row in examples):
                    examples.append(("val_retry", sample))
    target = AUDIT / "previews"
    target.mkdir(parents=True, exist_ok=True)
    manifest = []
    contact_rows = []
    connections = cv2_hand_connections()
    for label, row in examples:
        path = DATA / row.video_file
        motion, fps = scan_motion(path)
        active = active_window(motion, fps)
        retained = sampling_window(len(motion), active, fps) if trim else (0, len(motion)-1)
        indices = indices_for((0, len(motion) - 1))
        settings = EXPERIMENTS[configuration]
        frames = read_source_frames(path, indices, max(640, settings.edge))

        video = target / f"{label}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"avc1"),
                                 30 * fps / len(motion), (640, 272))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not open the H.264 preview writer.")
        count, tiles = 0, []
        inspect_positions = set(np.rint(np.linspace(0, len(indices) - 1, 8)).astype(int))
        try:
            previous = None
            detector = QualityFeatureExtractor(settings) if settings.wrist_gate else QualityHands(settings)
            with QualityHands(EXPERIMENTS["baseline"]) as baseline, detector as improved:
                timestamp = -1
                for position, index in enumerate(indices):
                    frame = frames[index]
                    if index != previous:
                        timestamp = max(timestamp + 1, round(index * 1000 / fps))
                        old = baseline.extract(frame, timestamp)
                        detected = improved.extract(frame, timestamp)
                        new = improved.last_hands if settings.wrist_gate else detected
                        previous = index
                    count += int(new.presence.any())
                    active_here = active is not None and active[0] <= index <= active[1]
                    kept = retained[0] <= index <= retained[1]
                    left = panel(frame, old, "Phase 3", index, active_here, kept, connections)
                    right = panel(frame, new, configuration, index, active_here, kept, connections)
                    writer.write(np.hstack((left, right)))
                    if position in inspect_positions:
                        tile = cv2.resize(right, (200, 170), interpolation=cv2.INTER_AREA)
                        tiles.append(tile)
        finally:
            writer.release()
        contact_rows.append(np.hstack(tiles))
        manifest.append({
            "preview": video.name, "split": row.split, "gloss": row.gloss, "signer": row.signer_id,
            "video_file": row.video_file, "source_frames": len(motion), "fps": fps,
            "old_detected": row.baseline_detected, "new_detected_same_timeline": count,
            "active_window": str(active), "retained_window": str(retained),
        })
    cv2.imwrite(str(target / "contact_sheet.jpg"), np.vstack(contact_rows))
    pd.DataFrame(manifest).to_csv(target / "previews.csv", index=False)


def cv2_hand_connections():
    from mediapipe import tasks
    return tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


def panel(frame, hands, label, index, active, kept, connections):
    image = frame.copy()
    height, width = image.shape[:2]
    for hand in hands.detections:
        pixels = (hand.landmarks[:, :2] * (width - 1, height - 1)).round().astype(int)
        color = (247, 170, 45) if hand.handedness == "Left" else (60, 235, 125)
        for edge in connections:
            cv2.line(image, pixels[edge.start], pixels[edge.end], color, 1, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(image, pixel, 2, color, -1, cv2.LINE_AA)
    thumbnail = np.zeros((272, 320, 3), dtype=np.uint8)
    scale = min(320 / width, 236 / height)
    w, h = round(width * scale), round(height * scale)
    x = (320 - w) // 2
    thumbnail[36:36+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    text = f"{label} | frame {index} | {hands.presence.sum()} hand(s)"
    cv2.putText(thumbnail, text, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    notes = ("motion  " if active else "outside motion  ") + ("retained" if kept else "trimmed")
    cv2.putText(thumbnail, notes, (5, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (110, 245, 155) if active else (170, 170, 170), 1, cv2.LINE_AA)
    return thumbnail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", choices=EXPERIMENTS)
    parser.add_argument("--trim", action="store_true")
    args = parser.parse_args()
    inspect_examples(args.configuration, args.trim)
