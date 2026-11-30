"""Regenerate the Phase 3 dataset with a locked Phase 3.1 hand configuration."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile

import cv2
import numpy as np
import pandas as pd

from evaluate_hand_quality import AUDIT, BASELINE, DATA, DEV_SPLITS, INSUFFICIENT, baseline_inputs, by_group
from hand_quality import (
    EXPERIMENTS, HandSettings, QualityFeatureExtractor, active_window, in_window, indices_for,
    read_source_frames, sampling_window, scan_motion,
)
from phase3_features import COORD_COUNT, HAND_POINTS, valid_sequences
from preprocess_dataset import (
    PHASE1, ROOT, SAMPLE_COLUMNS, SPLITS, atomic_write, digest, load_samples, save_array, save_json, save_rows,
)


OUTPUT = PHASE1 / "preprocessed_v31"


def extract_clip(path: Path, settings: HandSettings, trim: bool):
    motion, fps = scan_motion(path)
    active = active_window(motion, fps)
    window = sampling_window(len(motion), active, fps) if trim else (0, len(motion) - 1)
    indices = indices_for(window)
    frames = read_source_frames(path, indices, max(640, settings.edge))
    features = {}
    timestamp = -1
    with QualityFeatureExtractor(settings) as extractor:
        for index, frame in frames.items():
            timestamp = max(timestamp + 1, round(index * 1000 / fps))
            features[index] = extractor.extract(frame, timestamp)
    sequence = np.stack([features[index] for index in indices])
    if not valid_sequences(sequence):
        raise ValueError("Invalid extracted feature shape, coordinates, or masks.")
    info = {
        "source_frames": len(motion), "fps": fps,
        "active_start": active[0] if active else -1, "active_end": active[1] if active else -1,
        "sample_start": window[0], "sample_end": window[1],
    }
    return sequence, info


def cached_clip(path, cache, settings, trim):
    entry = cache / f"{digest(path)}.npz"
    try:
        with np.load(entry, allow_pickle=False) as file:
            array = file["sequence"]
            info = json.loads(file["info"].item())
            if array.ndim == 2 and valid_sequences(array):
                return array, info, True
    except (OSError, ValueError, EOFError, KeyError, BadZipFile):
        pass
    array, info = extract_clip(path, settings, trim)
    atomic_write(entry, "wb", lambda stream: np.savez(stream, sequence=array, info=json.dumps(info)))
    return array, info, False


def comparison_row(sample, masks, timeline, active, info, version):
    inside = in_window(timeline, active)
    return {
        **asdict(sample), **info, "version": version,
        "detected_frames": int(masks.sum()), "active_frames": int(inside.sum()),
        "active_detected_frames": int((masks & inside).sum()),
        "idle_frames": int((~inside).sum()) if active else 0,
        "idle_detected_frames": int((masks & ~inside).sum()) if active else 0,
        "insufficient": int(masks.sum() < INSUFFICIENT),
    }


def summarize(table):
    grouped = by_group(table, ["version"])
    active_clips = table.loc[table.active_frames.gt(0)].groupby("version").size()
    grouped["clips_with_motion_envelope"] = active_clips
    return grouped.reset_index().replace({np.nan: None}).to_dict(orient="records")


def regenerate(workers: int) -> bool:
    start = monotonic()
    choice = json.loads((ROOT / "phase31_choice.json").read_text())
    settings = EXPERIMENTS[choice["configuration"]]
    trim = choice["trim"]
    baseline_config = BASELINE / "preprocessing_config.json"
    config = json.loads(baseline_config.read_text())
    config.update({
        "sampling": (
            "conservative motion-envelope trim with margin, then 30 rounded uniform frame indices"
            if trim else "30 rounded uniform indices over the complete decoded clip"
        ),
        "phase": "3.1",
        "phase31": {
            "choice": choice,
            "hand_settings": asdict(settings),
            "retry": {"mode": "IMAGE", "only_if_no_hands": True, "horizontal_inset_fraction": 0.125,
                      "detection": 0.4, "presence": 0.45,
                      "wrist_gate": "visible same-side pose wrist within 0.28 shoulder widths, "
                                    "clamped to 0.055–0.11 image widths" if settings.wrist_gate else None}
            if settings.retry else None,
            "motion": {"lag_seconds": 0.1, "smoothing_seconds": 0.12, "minimum_burst_seconds": 0.13,
                       "margin_seconds": 0.30, "maximum_trim_fraction_per_edge": 0.20},
            "insufficient_coverage_frames": INSUFFICIENT,
        },
        "baseline_config_sha256": digest(baseline_config),
        "phase31_implementation_sha256": {
            name: digest(ROOT / name) for name in ("hand_quality.py", "preprocess_quality.py")
        },
    })
    cache_key = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    cache = PHASE1 / "preprocessing_cache_v31" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "preprocessing_report.json"
    save_json(report_path, {"status": "running", "configuration": choice})

    dataset = DATA.parent
    _, classes, samples = load_samples(dataset, PHASE1)
    usable, failures = {}, {}
    hits = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = {
            pool.submit(cached_clip, DATA / sample.video_file, cache, settings, trim): sample
            for sample in samples
        }
        for done, future in enumerate(as_completed(pending), 1):
            sample = pending[future]
            try:
                sequence, info, hit = future.result()
                usable[sample.video_file] = (sequence, info)
                hits += int(hit)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                failures[sample.video_file] = str(error)
                print(f"Failed {sample.split}/{sample.video_file}: {error}", flush=True)
            if done == len(samples) or done % 25 == 0:
                eta = (monotonic() - start) / done * (len(samples) - done)
                print(f"{done:,}/{len(samples):,} clips | {hits} cached | {len(failures)} failed | ETA {eta:.0f}s",
                      flush=True)
    finally:
        pool.shutdown(cancel_futures=True)
    save_rows(OUTPUT / "failed_clips.csv", ["split", "video_file", "reason"], [
        {"split": sample.split, "video_file": sample.video_file, "reason": failures[sample.video_file]}
        for sample in samples if sample.video_file in failures
    ])
    report = {
        "status": "incomplete" if failures else "complete",
        "configuration": choice,
        "processed_clips": len(usable),
        "failed_clips": len(failures),
        "classes": len(classes),
        "cache_hits": hits,
    }
    if failures:
        report["duration_seconds"] = round(monotonic() - start, 2)
        save_json(report_path, report)
        return False

    # Test masks are opened only at this point, after the choice and regeneration.
    baseline = {row.video_file: masks for row, masks in baseline_inputs(SPLITS)}
    comparisons, sample_rows = [], []
    report["shapes"] = {}
    for split in SPLITS:
        group = [sample for sample in samples if sample.split == split]
        X = np.stack([usable[sample.video_file][0] for sample in group])
        y = np.array([sample.class_id for sample in group], dtype=np.int64)
        if not valid_sequences(X) or not np.array_equal(y, np.load(BASELINE / f"y_{split}.npy", allow_pickle=False)):
            raise ValueError(f"Invalid features or changed labels for {split}.")
        baseline_rows = pd.read_csv(BASELINE / "samples.csv")
        if [sample.video_file for sample in group] != baseline_rows.loc[baseline_rows.split.eq(split), "video_file"].tolist():
            raise ValueError(f"Phase 3 sample ordering changed for {split}.")
        report["shapes"][split] = {"X": list(X.shape), "y": list(y.shape)}
        for row, sample in enumerate(group):
            _, info = usable[sample.video_file]
            active = (info["active_start"], info["active_end"]) if info["active_start"] >= 0 else None
            old_indices = indices_for((0, info["source_frames"] - 1))
            new_indices = indices_for((info["sample_start"], info["sample_end"]))
            new_mask = X[row, :, COORD_COUNT:COORD_COUNT + HAND_POINTS].any(axis=-1)
            comparisons.extend((
                comparison_row(sample, baseline[sample.video_file], old_indices, active, info, "phase3"),
                comparison_row(sample, new_mask, new_indices, active, info, "phase3.1"),
            ))
            sample_rows.append({"row": row, **asdict(sample), **info})
        save_array(OUTPUT / f"X_{split}.npy", X)
        save_array(OUTPUT / f"y_{split}.npy", y)
    table = pd.DataFrame(comparisons)
    table.to_csv(OUTPUT / "coverage_by_clip.csv", index=False)
    by_group(table, ["version", "split", "gloss"]).to_csv(OUTPUT / "coverage_by_class.csv")
    by_group(table, ["version", "gloss"]).to_csv(OUTPUT / "coverage_by_class_all_splits.csv")
    by_group(table, ["version", "split"]).to_csv(OUTPUT / "coverage_by_split.csv")
    report["coverage_all_splits"] = summarize(table)
    report["coverage_train_val"] = summarize(table.loc[table.split.isin(DEV_SPLITS)])
    save_rows(OUTPUT / "samples.csv", [*SAMPLE_COLUMNS, *info], sample_rows)
    save_json(OUTPUT / "preprocessing_config.json", config)
    save_json(OUTPUT / "class_mapping.json", classes)
    atomic_write(OUTPUT / "vocabulary.csv", "wb", lambda stream: stream.write((BASELINE / "vocabulary.csv").read_bytes()))
    report["duration_seconds"] = round(monotonic() - start, 2)
    save_json(report_path, report)
    print(f"Complete: {len(usable):,} clips in {report['duration_seconds']}s. Report: {report_path}", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cv2.setNumThreads(1)
    raise SystemExit(0 if regenerate(args.workers) else 1)
