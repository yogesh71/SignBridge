"""Evaluate extraction choices on training and validation data only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import pandas as pd

from hand_quality import (
    EXPERIMENTS, QualityFeatureExtractor, QualityHands, active_window, in_window, indices_for,
    read_source_frames, sampling_window, scan_motion,
)
from phase3_features import COORD_COUNT, HAND_POINTS
from preprocess_dataset import PHASE1, ROOT


DATA = ROOT / "data" / "ASL_Citizen" / "videos"
BASELINE = PHASE1 / "preprocessed"
AUDIT = PHASE1 / "hand_quality"
DEV_SPLITS = ("train", "val")
INSUFFICIENT = 9  # Fewer than 9 of 30 frames have at least one detected hand.


def baseline_inputs(splits=DEV_SPLITS):
    samples = pd.read_csv(BASELINE / "samples.csv")
    samples = samples.loc[samples.split.isin(splits)].copy()
    for split in splits:
        records = samples.loc[samples.split.eq(split)]
        features = np.load(BASELINE / f"X_{split}.npy", mmap_mode="r")
        present = features[records.row.to_numpy(), :, COORD_COUNT:COORD_COUNT + HAND_POINTS].any(axis=-1)
        for row, masks in zip(records.itertuples(index=False), present):
            yield row, masks


def audit_clip(item):
    row, hands = item
    motion, fps = scan_motion(DATA / row.video_file)
    active = active_window(motion, fps)
    original = indices_for((0, len(motion) - 1))
    inside = in_window(original, active)
    start, end = active if active is not None else (-1, -1)
    return {
        **row._asdict(), "source_frames": len(motion), "fps": fps,
        "active_start": start, "active_end": end,
        "detected_frames": int(hands.sum()), "active_frames": int(inside.sum()),
        "active_detected_frames": int((hands & inside).sum()),
        "idle_detected_frames": int((hands & ~inside).sum()) if active is not None else 0,
        "idle_frames": int((~inside).sum()) if active is not None else 0,
        "insufficient": int(hands.sum() < INSUFFICIENT),
    }, hands, inside


def by_group(table, keys):
    counts = table.groupby(keys, sort=True).agg(
        clips=("video_file", "size"), detected_frames=("detected_frames", "sum"),
        active_frames=("active_frames", "sum"), active_detected_frames=("active_detected_frames", "sum"),
        idle_frames=("idle_frames", "sum"), idle_detected_frames=("idle_detected_frames", "sum"),
        insufficient_clips=("insufficient", "sum"),
    )
    counts["overall"] = counts.detected_frames / (30 * counts.clips)
    counts["active"] = counts.active_detected_frames / counts.active_frames.replace(0, np.nan)
    counts["outside_envelope"] = counts.idle_detected_frames / counts.idle_frames.replace(0, np.nan)
    return counts


def audit():
    output, position_rows = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, (row, hands, inside) in enumerate(pool.map(audit_clip, baseline_inputs()), 1):
            output.append(row)
            for position, (hand, active) in enumerate(zip(hands, inside), 1):
                position_rows.append((row["split"], position, int(hand), int(active)))
            if count % 100 == 0:
                print(f"Baseline motion audit: {count} clips", flush=True)
    table = pd.DataFrame(output)
    table.to_csv(AUDIT / "baseline_clips.csv", index=False)
    for name in ("gloss", "signer_id", "split"):
        by_group(table, ["split", name] if name != "split" else ["split"]).to_csv(AUDIT / f"baseline_by_{name}.csv")
    temporal = pd.DataFrame(position_rows, columns=["split", "position", "detected", "inside_motion_envelope"])
    temporal.groupby(["split", "position"]).mean().to_csv(AUDIT / "baseline_temporal.csv")
    print(by_group(table, ["split"]).to_string(), flush=True)


def development_subset():
    baseline = pd.DataFrame([{**row._asdict(), "detected_frames": int(hands.sum())}
                             for row, hands in baseline_inputs()])
    selected = []
    for split in DEV_SPLITS:
        group = baseline.loc[baseline.split.eq(split)].sort_values(["detected_frames", "video_file"])
        # Eight examples per coverage band, balancing glosses and signers within each split.
        glosses, signers = {}, {}
        for positions in np.array_split(np.arange(len(group)), 3):
            band = list(group.iloc[positions].itertuples(index=False))
            for _ in range(8):
                choice = min(band, key=lambda row: (
                    glosses.get(row.gloss, 0), signers.get(row.signer_id, 0),
                    row.video_file.split("-", 1)[0],
                ))
                band.remove(choice)
                glosses[choice.gloss] = glosses.get(choice.gloss, 0) + 1
                signers[choice.signer_id] = signers.get(choice.signer_id, 0) + 1
                selected.append(choice)
    return selected


def paired_evaluation(row, configurations):
    path = DATA / row.video_file
    motion, fps = scan_motion(path)
    active = active_window(motion, fps)
    full = indices_for((0, len(motion) - 1))
    trimmed = indices_for(sampling_window(len(motion), active, fps))
    requested = np.unique(np.r_[full, trimmed])
    frames = read_source_frames(path, requested, max(EXPERIMENTS[name].edge for name in configurations))

    rows = []
    for name in configurations:
        settings = EXPERIMENTS[name]
        timelines = {"full": full}
        if name in {"baseline", "thresholds", "image_thresholds", "center_retry", "wrist_gated_retry"}:
            timelines["trimmed"] = trimmed
        for sampling, timeline in timelines.items():
            start = monotonic()
            observed, both = {}, {}
            timestamp = -1
            detector = QualityFeatureExtractor(settings) if settings.wrist_gate else QualityHands(settings)
            with detector:
                for index in np.unique(timeline):
                    timestamp = max(timestamp + 1, round(index * 1000 / fps))
                    detection = detector.extract(frames[index], timestamp)
                    hands = (detector.last_hands if settings.wrist_gate else detection).presence
                    observed[index] = hands.any()
                    both[index] = hands.all()
            present = np.array([observed[index] for index in timeline])
            inside = in_window(timeline, active)
            rows.append({
                **row._asdict(), "configuration": name, "sampling": sampling,
                "detected_frames": int(present.sum()), "active_frames": int(inside.sum()),
                "active_detected_frames": int((present & inside).sum()),
                "idle_frames": int((~inside).sum()) if active is not None else 0,
                "idle_detected_frames": int((present & ~inside).sum()) if active is not None else 0,
                "both_hands_frames": sum(int(both[index]) for index in timeline),
                "insufficient": int(present.sum() < INSUFFICIENT),
                "edge": settings.edge, "seconds": monotonic() - start,
            })
    return rows


def experiment(gated_only=False):
    configurations = ["wrist_gated_retry"] if gated_only else list(EXPERIMENTS)
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, result in enumerate(pool.map(lambda row: paired_evaluation(row, configurations), development_subset()), 1):
            rows.extend(result)
            if i % 6 == 0:
                print(f"Paired experiment: {i}/48 clips", flush=True)
    table = pd.DataFrame(rows)
    if gated_only:
        previous = pd.read_csv(AUDIT / "experiments_by_clip.csv")
        table = pd.concat([previous.loc[previous.configuration.ne("wrist_gated_retry")], table], ignore_index=True)
    table.to_csv(AUDIT / "experiments_by_clip.csv", index=False)
    summary = by_group(table, ["split", "configuration", "sampling"])
    summary.to_csv(AUDIT / "experiment_summary.csv")
    print(summary[["overall", "active", "insufficient_clips"]].round(3).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["audit", "experiment", "gated"])
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.job == "audit":
        audit()
    else:
        experiment(gated_only=args.job == "gated")
