"""Load ASL Citizen metadata, shortlist signs, and probe local videos."""

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


SPLITS = ("train", "val", "test")
OFFICIAL_COLUMNS = {
    "Participant ID": "signer_id",
    "Video file": "video_file",
    "Gloss": "gloss",
    "ASL-LEX Code": "asl_lex_code",
}


def load_splits(dataset_root: Path) -> pd.DataFrame:
    """Keep split assignments from Microsoft's manifests and check for leakage."""
    frames = []
    for split in SPLITS:
        path = dataset_root / "splits" / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Official manifest missing: {path}. See README.md for the dataset layout.")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = OFFICIAL_COLUMNS.keys() - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        frame = frame[list(OFFICIAL_COLUMNS)].rename(columns=OFFICIAL_COLUMNS)
        if frame.empty or frame.eq("").any().any():
            raise ValueError(f"{path.name} contains no rows or has blank required fields.")
        if not frame["video_file"].map(lambda name: Path(name).name == name).all():
            raise ValueError(f"{path.name} contains a video filename with a directory component.")
        frames.append(frame.assign(split=split))
    records = pd.concat(frames, ignore_index=True)
    if records["video_file"].duplicated().any():
        raise ValueError("The official split manifests contain duplicate video filenames.")
    signers = {split: set(records.loc[records["split"].eq(split), "signer_id"]) for split in SPLITS}
    for left, right in combinations(SPLITS, 2):
        overlap = signers[left] & signers[right]
        if overlap:
            raise ValueError(f"Signer overlap between {left} and {right}: {sorted(overlap)}")
    if records.groupby("gloss")["asl_lex_code"].nunique().gt(1).any():
        raise ValueError("At least one official gloss has conflicting ASL-LEX codes.")
    return records


def shortlist(
    records: pd.DataFrame,
    lexical: pd.DataFrame,
    target: int,
    min_train_clips: int,
    min_train_signers: int,
) -> pd.DataFrame:
    """Rank supported official glosses using training rows and ASL-LEX only."""
    if not 30 <= target <= 50 or min_train_clips < 1 or min_train_signers < 1:
        raise ValueError("Choose 30–50 signs and positive clip and signer thresholds.")
    train = records.loc[records["split"].eq("train")]
    stats = train.groupby(["gloss", "asl_lex_code"], as_index=False).agg(
        train_clips=("video_file", "size"),
        train_signers=("signer_id", "nunique"),
    )
    eligible = stats.loc[
        stats["train_clips"].ge(min_train_clips)
        & stats["train_signers"].ge(min_train_signers)
    ].merge(lexical[["asl_lex_code", "frequency"]], on="asl_lex_code", validate="many_to_one")
    eligible = eligible.loc[eligible["frequency"].between(1, 7)]
    if len(eligible) < target:
        raise ValueError(
            f"Only {len(eligible)} rated glosses meet the training thresholds for {target} signs. "
            "Review the thresholds using the training distributions above."
        )
    result = (
        eligible.sort_values(
            ["frequency", "train_signers", "train_clips", "gloss"],
            ascending=[False, False, False, True],
        )
        .head(target)
        .reset_index(drop=True)
    )
    return result.assign(rank=result.index + 1)[
        ["rank", "gloss", "asl_lex_code", "frequency", "train_clips", "train_signers"]
    ]


def video_duration(path: Path) -> tuple[float, str]:
    """Estimate container duration from OpenCV's reported frame count and FPS."""
    if not path.is_file():
        return np.nan, "missing"
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return np.nan, "unreadable"
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite([frames, fps]).all() or frames <= 0 or fps <= 0:
            return np.nan, "invalid metadata"
        return frames / fps, "ok"
    finally:
        capture.release()
