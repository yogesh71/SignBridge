"""Opt-in local recording and intended-gloss practice statistics."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from phase3_features import COORD_COUNT
from recognition import AttemptDetails, Capture, Prediction, State


class PracticeStats:
    def __init__(self, intended: str) -> None:
        self.intended = intended
        self._results: dict[int, Prediction] = {}

    def record(self, result: Prediction) -> None:
        self._results.setdefault(result.event_id, result)

    def summary(self) -> dict:
        results = list(self._results.values())
        total = len(results)
        correct = sum(result.gloss == self.intended for result in results)
        rejected = sum(result.state is not State.RECOGNIZED for result in results)
        wrong = Counter(result.gloss for result in results if result.gloss and result.gloss != self.intended)
        reasons = Counter(result.reason for result in results if result.state is not State.RECOGNIZED)
        return {
            "intended_gloss": self.intended, "attempts": total, "correct": correct, "rejected": rejected,
            "accuracy": correct / total if total else None, "rejection_rate": rejected / total if total else None,
            "misclassifications": dict(wrong.most_common()), "rejection_reasons": dict(reasons.most_common()),
        }


def write_json(path: Path, body: dict) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(body, stream, indent=2)
        stream.write("\n")


class DiagnosticsRecorder:
    """Store only completed captures in a private directory. Nothing is uploaded."""

    def __init__(self, directory: Path, *, threshold: float, intended: str | None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = Path(mkdtemp(prefix="session-", dir=directory))
        write_json(self.path / "session.json", {"threshold": threshold, "intended_gloss": intended})

    def write_attempt(self, capture: Capture, result: Prediction, details: AttemptDetails, *, intended: str | None) -> None:
        timestamps = np.array([frame.timestamp_ms for frame in capture.frames], dtype=np.int64)
        offsets = timestamps - timestamps[0] if timestamps.size else timestamps
        gaps = np.diff(offsets)
        sampling = details.sampling
        sequence = details.sequence
        with TemporaryDirectory(dir=self.path) as temporary:
            attempt = Path(temporary) / f"attempt-{capture.event_id:04d}"
            attempt.mkdir()
            np.save(attempt / "timestamps_ms.npy", offsets, allow_pickle=False)
            if capture.frames:
                raw = capture.frames[0].raw
                if raw is None:
                    raise ValueError("Raw capture was not enabled for this attempt.")
                store = np.lib.format.open_memmap(
                    attempt / "frames_bgr.npy", mode="w+", dtype=np.uint8, shape=(len(capture.frames), *raw.shape),
                )
                for index, frame in enumerate(capture.frames):
                    if frame.raw is None or frame.raw.shape != raw.shape:
                        raise ValueError("Camera changed frame dimensions during the recorded capture.")
                    store[index] = frame.raw
                store.flush()
                del store
            if sequence is not None:
                np.save(attempt / "features.npy", sequence, allow_pickle=False)
            hand_slots = sequence[:, COORD_COUNT:COORD_COUNT+42].reshape(-1, 2, 21).any(axis=2) if sequence is not None else None

            def source_interval(bounds):
                if bounds is None:
                    return None
                indices = [int(sampling.source_grid[i]) if sampling.source_grid is not None else int(i) for i in bounds]
                return {"grid_indices": list(bounds), "source_indices": indices,
                        "start_ms": int(offsets[indices[0]]), "end_ms": int(offsets[indices[1]])}

            write_json(attempt / "capture.json", {
                "intended_gloss": intended, "controls": capture.controls, "live": capture.live,
                "capture_fps": capture.fps, "frame_count": len(offsets),
                "capture_duration_ms": int(offsets[-1]) if len(offsets) else 0,
                "frame_interval_ms": {"median": float(np.median(gaps)), "p95": float(np.percentile(gaps, 95))}
                if len(gaps) else None,
                "sampling": {
                    "estimated_signing_window": source_interval(sampling.active),
                    "trimmed_window": source_interval(sampling.window),
                    "sampled_source_indices": sampling.indices.tolist(),
                    "uniform_time_source_grid": sampling.source_grid.tolist() if sampling.source_grid is not None else None,
                } if sampling is not None else None,
                "hand_coverage": {
                    "any": float(hand_slots.any(axis=1).mean()), "left": float(hand_slots[:, 0].mean()),
                    "right": float(hand_slots[:, 1].mean()),
                } if hand_slots is not None else None,
                "prediction": asdict(result), "scores_diagnostic_only": details.scores_diagnostic_only,
                "error": details.error,
            })
            attempt.replace(self.path / attempt.name)

    def write_summary(self, stats: PracticeStats) -> None:
        write_json(self.path / "practice_summary.json", stats.summary())
