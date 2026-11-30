"""Build fixed-length SignBridge features from the Phase 1 ASL Citizen subset."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import tempfile
from time import monotonic

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from asl_citizen import OFFICIAL_COLUMNS, SPLITS, load_splits
from hand_landmarks import DEFAULT_MODEL, LANDMARK_COUNT
from phase3_features import (
    COORD_COUNT, FALLBACK_SHOULDER_WIDTH, FEATURE_COUNT, FRAME_COUNT, HAND_POINTS,
    MAX_FRAME_EDGE, MIN_SHOULDER_WIDTH, POSE_CONFIDENCE, POSE_MODEL, POSE_POINTS,
    UpperBodyFeatureExtractor, resize_frame, valid_sequences,
)


ROOT = Path(__file__).resolve().parent
PHASE1 = ROOT / "outputs"
CACHE_ROOT = PHASE1 / "preprocessing_cache"
SAMPLE_COLUMNS = ["split", "row", "video_file", "signer_id", "gloss", "asl_lex_code", "class_id"]
FALLBACK_FPS = 30.0


@dataclass(frozen=True)
class Sample:
    split: str
    video_file: str
    signer_id: str
    gloss: str
    asl_lex_code: str
    class_id: int


def load_samples(dataset: Path, phase1: Path) -> tuple[pd.DataFrame, dict[str, int], list[Sample]]:
    vocabulary = pd.read_csv(phase1 / "vocabulary.csv", keep_default_na=False).sort_values("rank")
    if vocabulary.empty or vocabulary["gloss"].duplicated().any():
        raise ValueError("Phase 1 vocabulary must contain unique glosses.")
    if vocabulary["rank"].tolist() != list(range(1, len(vocabulary) + 1)):
        raise ValueError("Phase 1 vocabulary ranks must be consecutive starting at 1.")
    classes = {gloss: i for i, gloss in enumerate(vocabulary["gloss"])}
    official = load_splits(dataset)
    expected = official.loc[official["gloss"].isin(classes)]
    samples = []
    columns = list(OFFICIAL_COLUMNS.values())
    for split in SPLITS:
        path = phase1 / "splits" / f"{split}.csv"
        manifest = pd.read_csv(path, dtype=str, keep_default_na=False).rename(columns=OFFICIAL_COLUMNS)
        if set(manifest.columns) != set(columns):
            raise ValueError(f"Unexpected columns in {path}.")
        actual = list(manifest[columns].itertuples(index=False, name=None))
        official_rows = expected.loc[expected["split"].eq(split), columns].itertuples(index=False, name=None)
        if len(actual) != len(set(actual)) or set(actual) != set(official_rows):
            raise ValueError(f"{path} must contain exactly the official {split} rows for the Phase 1 vocabulary.")
        for signer_id, video_file, gloss, code in actual:
            samples.append(Sample(split, video_file, signer_id, gloss, code, classes[gloss]))

    codes = vocabulary.set_index("gloss")["asl_lex_code"].to_dict()
    if any(codes[sample.gloss] != sample.asl_lex_code for sample in samples):
        raise ValueError("Phase 1 vocabulary ASL-LEX codes do not match the split manifests.")
    return vocabulary, classes, samples


def uniform_indices(length: int) -> NDArray[np.int64]:
    if length < 1:
        raise ValueError("Video has no decodable frames.")
    return np.rint(np.linspace(0, length - 1, FRAME_COUNT)).astype(np.int64)


def open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not open the video.")
    return capture


def collect_frames(
    capture: cv2.VideoCapture, indices: NDArray[np.int64]
) -> dict[int, NDArray[np.uint8]] | None:
    selected = set(indices.tolist())
    frames = {}
    for index in range(int(indices[-1]) + 1):
        if not capture.grab():
            return None
        if index in selected:
            ok, frame = capture.retrieve()
            if not ok or frame is None or frame.size == 0:
                raise ValueError(f"Failed to decode sampled frame {index}.")
            frames[index] = resize_frame(frame)
    return None if capture.grab() else frames


def sampled_frames(
    path: Path,
) -> tuple[NDArray[np.int64], dict[int, NDArray[np.uint8]], float]:
    capture = open_video(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else FALLBACK_FPS
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if np.isfinite(reported) and reported >= 1:
            indices = uniform_indices(int(reported))
            frames = collect_frames(capture, indices)
            if frames is not None:
                return indices, frames, fps
    finally:
        capture.release()

    # Some containers report an incorrect frame count. Count the stream before resampling.
    capture = open_video(path)
    try:
        length = 0
        while capture.grab():
            length += 1
    finally:
        capture.release()
    indices = uniform_indices(length)
    capture = open_video(path)
    try:
        frames = collect_frames(capture, indices)
        if frames is None:
            raise ValueError("Decoded frame count changed between passes.")
        return indices, frames, fps
    finally:
        capture.release()


def extract_clip(path: Path) -> NDArray[np.float32]:
    indices, frames, fps = sampled_frames(path)
    features = {}
    timestamp = -1
    with UpperBodyFeatureExtractor() as extractor:
        for index, frame in frames.items():
            timestamp = max(timestamp + 1, round(index * 1000 / fps))
            features[index] = extractor.extract(frame, timestamp)
    sequence = np.stack([features[index] for index in indices])
    if not valid_sequences(sequence):
        raise ValueError("Invalid shape, coordinates, or masks in extracted features.")
    return sequence


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def atomic_write(path: Path, mode: str, write) -> None:
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_array(path: Path, array: np.ndarray) -> None:
    atomic_write(path, "wb", lambda stream: np.save(stream, array, allow_pickle=False))


def save_json(path: Path, content: dict) -> None:
    atomic_write(path, "w", lambda stream: json.dump(content, stream, indent=2))


def save_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, "w", write)


def cached_clip(path: Path, cache: Path) -> tuple[np.ndarray, bool]:
    key = digest(path)
    cached = cache / f"{key}.npy"
    try:
        array = np.load(cached, allow_pickle=False)
        if array.ndim == 2 and valid_sequences(array):
            return array, True
    except (EOFError, OSError, ValueError):
        pass
    array = extract_clip(path)
    save_array(cached, array)
    return array, False


def preprocessing_config(dataset: Path) -> dict:
    return {
        "frames": FRAME_COUNT,
        "sampling": "rounded linspace over decoded frame indices including both endpoints; repeat short clips",
        "timestamp": f"decoded frame index / reported FPS, fallback {FALLBACK_FPS:g} FPS",
        "feature_count": FEATURE_COUNT,
        "feature_dtype": "float32",
        "label_dtype": "int64",
        "layout": {
            "xyz": [0, COORD_COUNT],
            "presence": [COORD_COUNT, FEATURE_COUNT - 1],
            "observed_shoulder_anchor": FEATURE_COUNT - 1,
            "point_order": [
                *[f"{side}_hand_{i}" for side in ("left", "right") for i in range(LANDMARK_COUNT)],
                *POSE_POINTS,
            ],
            "pose_indices": POSE_POINTS,
        },
        "max_frame_edge": MAX_FRAME_EDGE,
        "input_mirrored": False,
        "pose_visibility_and_presence_threshold": POSE_CONFIDENCE,
        "normalization": {
            "xy": "image-width units, centered between shoulders and divided by shoulder span",
            "hand_z": "MediaPipe wrist-relative depth divided by shoulder span",
            "pose_z": "MediaPipe pose depth relative to shoulder midpoint, divided by shoulder span",
            "missing_anchor": "carry last observed anchor within clip, else use image center and fallback scale",
            "minimum_shoulder_width_in_image_widths": MIN_SHOULDER_WIDTH,
            "fallback_shoulder_width_in_image_widths": FALLBACK_SHOULDER_WIDTH,
            "missing_point": "zero XYZ with a zero presence mask",
        },
        "models_sha256": {path.name: digest(path) for path in (DEFAULT_MODEL, POSE_MODEL)},
        "implementation_sha256": {
            name: digest(ROOT / name)
            for name in ("preprocess_dataset.py", "phase3_features.py", "hand_landmarks.py")
        },
        "versions": {"mediapipe": mp.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
        "source_sha256": {
            "vocabulary": digest(PHASE1 / "vocabulary.csv"),
            "official_splits": {split: digest(dataset / "splits" / f"{split}.csv") for split in SPLITS},
            "selected_splits": {split: digest(PHASE1 / "splits" / f"{split}.csv") for split in SPLITS},
        },
    }


def detection_rates(array: np.ndarray) -> dict[str, float]:
    visible = array[..., COORD_COUNT:-1].astype(bool)
    left = visible[..., :LANDMARK_COUNT].any(axis=-1)
    right = visible[..., LANDMARK_COUNT:HAND_POINTS].any(axis=-1)
    return {
        "left_hand": float(left.mean()),
        "right_hand": float(right.mean()),
        "at_least_one_hand": float((left | right).mean()),
        "both_hands": float((left & right).mean()),
        "at_least_one_pose_point": float(visible[..., HAND_POINTS:].any(axis=-1).mean()),
        "observed_shoulder_anchor": float(array[..., -1].mean()),
    }


def process(dataset: Path, output: Path, workers: int, smoke: int | None) -> bool:
    start = monotonic()
    vocabulary, classes, samples = load_samples(dataset, PHASE1)
    if smoke is not None:
        subset = []
        for split in SPLITS:
            group = [sample for sample in samples if sample.split == split]
            indices = np.rint(np.linspace(0, len(group) - 1, min(smoke, len(group)))).astype(int)
            subset.extend(group[index] for index in indices)
        samples = subset

    config = preprocessing_config(dataset)
    cache = CACHE_ROOT / sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "preprocessing_report.json"
    save_json(report_path, {"status": "running", "requested_clips": len(samples), "smoke": smoke is not None})
    cv2.setNumThreads(1)
    usable = {}
    failures = {}
    hits = 0
    print(f"Preprocessing {len(samples):,} clips with {workers} workers.", flush=True)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {
            pool.submit(cached_clip, dataset / "videos" / sample.video_file, cache): sample
            for sample in samples
        }
        for done, task in enumerate(as_completed(futures), 1):
            sample = futures[task]
            try:
                array, hit = task.result()
                usable[sample.video_file] = array
                hits += int(hit)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                failures[sample.video_file] = str(error)
                print(f"Failed {sample.split}/{sample.video_file}: {error}", flush=True)
            if done == len(samples) or done % max(1, min(25, len(samples))) == 0:
                elapsed = monotonic() - start
                eta = elapsed / done * (len(samples) - done)
                print(f"{done:,}/{len(samples):,} clips | {hits:,} cached | "
                      f"{len(failures)} failed | ETA {eta:.0f}s", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)

    failed_rows = [
        {"split": sample.split, "video_file": sample.video_file, "reason": failures[sample.video_file]}
        for sample in samples if sample.video_file in failures
    ]
    save_rows(output / "failed_clips.csv", ["split", "video_file", "reason"], failed_rows)
    report = {
        "status": "incomplete" if failures else "complete",
        "smoke": smoke is not None,
        "requested_clips": len(samples),
        "processed_clips": len(usable),
        "classes": len(classes),
        "failed_clips": len(failures),
        "cache_hits": hits,
        "splits": {},
    }
    sample_rows = []
    for split in SPLITS:
        group = [sample for sample in samples if sample.split == split and sample.video_file in usable]
        counts = {"samples": len(group), "classes_present": len({sample.class_id for sample in group})}
        report["splits"][split] = counts
        if group:
            array = np.stack([usable[sample.video_file] for sample in group])
            labels = np.array([sample.class_id for sample in group], dtype=np.int64)
            if not valid_sequences(array) or not np.array_equal(labels, [classes[sample.gloss] for sample in group]):
                raise ValueError(f"Feature or label validation failed for {split}.")
            counts.update({"X_shape": list(array.shape), "y_shape": list(labels.shape),
                           "detection_rates": detection_rates(array)})
            for index, sample in enumerate(group):
                sample_rows.append({**vars(sample), "row": index})
            if not failures:
                save_array(output / f"X_{split}.npy", array)
                save_array(output / f"y_{split}.npy", labels)
    if not failures:
        save_rows(output / "samples.csv", SAMPLE_COLUMNS, sample_rows)
        atomic_write(output / "vocabulary.csv", "w", lambda stream: vocabulary.to_csv(stream, index=False))
        save_json(output / "class_mapping.json", classes)
        save_json(output / "preprocessing_config.json", config)
    report["duration_seconds"] = round(monotonic() - start, 2)
    save_json(report_path, report)
    print(f"{report['status'].capitalize()}: {len(usable):,}/{len(samples):,} clips "
          f"in {report['duration_seconds']:.1f}s. Report: {report_path}", flush=True)
    return not failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(os.environ.get(
        "ASL_CITIZEN_ROOT", ROOT / "data" / "ASL_Citizen"
    )), help="ASL Citizen root containing official splits/ and videos/")
    parser.add_argument("--output", type=Path, help="Destination for arrays and metadata")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", type=int, metavar="CLIPS_PER_SPLIT", help="Process a small sample in each split")
    args = parser.parse_args()
    if args.workers < 1 or (args.smoke is not None and args.smoke < 1):
        parser.error("--workers and --smoke must be positive")
    destination = args.output or PHASE1 / ("preprocessed_smoke" if args.smoke else "preprocessed")
    return 0 if process(args.dataset.expanduser(), destination.expanduser(), args.workers, args.smoke) else 1


if __name__ == "__main__":
    raise SystemExit(main())
