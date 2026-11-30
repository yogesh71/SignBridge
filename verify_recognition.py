"""Replay development-only footage through Phase 6 without a GUI."""

from dataclasses import asdict
import csv
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from preprocess_dataset import open_video
from preprocess_quality import extract_clip
from recognition import Capture, InferenceEngine, Mode, RecognitionSession, State, sampling_plan
from train_models import ROOT, json_write


DATASET = ROOT / "data" / "ASL_Citizen"
OUTPUT = ROOT / "outputs" / "realtime_phase6"
REPEAT = "799770954333842-DOG.mp4"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_video(name: str) -> tuple[list[np.ndarray], float]:
    capture = open_video(DATASET / "videos" / name)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or not 1 <= fps <= 120:
            fps = 30.0
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            raise RuntimeError(f"No BGR frames in {name}")
        return frames, fps
    finally:
        capture.release()


def manual_replay(engine, frames, fps):
    session = RecognitionSession(Mode.MANUAL, fps, edge=engine.edge)
    for index, frame in enumerate(frames):
        session.feed(frame, round(index * 1000 / fps))
        if index == 0:
            session.toggle_manual()
        if session.state is State.UNCERTAIN:
            return session.result, None
    event = session.toggle_manual()
    if event is None:
        raise AssertionError("Manual replay did not finish")
    result = engine.infer(event)
    assert session.resolve(result)
    return result, event


def auto_replay(engine, frames, fps):
    session = RecognitionSession(Mode.AUTOMATIC, fps, edge=engine.edge)
    results = []
    for index, frame in enumerate(frames):
        event = session.feed(frame, round(index * 1000 / fps))
        if event is not None:
            start = perf_counter_ns()
            result = engine.infer(event)
            assert session.resolve(result) and not session.resolve(result)
            results.append({
                **asdict(result), "boundary_wait_ms": event.finish_ms - event.boundary_ms,
                "compute_to_transcript_ms": (perf_counter_ns() - start) / 1e6,
            })
    return session, results


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    engine = InferenceEngine()
    random = Random(6)
    known = rows(ROOT / "outputs" / "models_phase5" / "validation" / "selected_predictions.csv")
    random.shuffle(known)
    selected, seen = [], set()
    for row in known:
        if row["true_gloss"] not in seen and row["video_file"] != REPEAT:
            selected.append((row["video_file"], row["true_gloss"]))
            seen.add(row["true_gloss"])
        if len(selected) == 12:
            break
    duration = {r["video_file"] for r in rows(ROOT / "data" / "duration_sample.csv")}
    unsupported = [(r["Video file"], r["Gloss"]) for r in rows(DATASET / "splits" / "val.csv")
                   if r["Video file"] in duration and r["Gloss"] not in engine.glosses]
    random.shuffle(unsupported)
    reports = {}
    for label, entries in (("known_validation", selected), ("unsupported_validation", unsupported[:10])):
        reports[label] = []
        for name, gloss in entries:
            frames, fps = read_video(name)
            result, _ = manual_replay(engine, frames, fps)
            reports[label].append({
                "video_file": name, "gloss": gloss, "source_frames": len(frames), **asdict(result),
                "accepted_gloss": result.gloss,
            })
            print(f"{label}: {gloss} → {result.gloss or result.reason} ({result.total_ms:.0f} ms)", flush=True)

    frames, fps = read_video(REPEAT)
    result, event = manual_replay(engine, frames, fps)
    plan = sampling_plan(event.frames, event.fps, trim=engine.trim)
    live_encoded = engine.encode(event, plan)
    offline_encoded, info = extract_clip(DATASET / "videos" / REPEAT, engine.settings, engine.trim)
    np.testing.assert_array_equal(live_encoded, offline_encoded)
    assert plan.window == (info["sample_start"], info["sample_end"])
    reports["phase31_parity"] = {"clip": REPEAT, "bit_identical": True, "shape": list(live_encoded.shape),
                                 "manual_result": result.gloss}

    idle = [frames[0]] * round(2 * fps)
    idle_result, _ = manual_replay(engine, idle, fps)
    idle_session, idle_events = auto_replay(engine, idle, fps)
    assert idle_result.state is State.UNCERTAIN and not idle_events and not idle_session.transcript.entries
    reports["idle"] = {"source": "static development footage replay", "manual": asdict(idle_result),
                       "automatic_events": len(idle_events)}

    gap = round(1.2 * fps)
    repeat_frames = [frames[0]] * gap + frames + [frames[-1]] * gap + frames + [frames[-1]] * gap
    session, events = auto_replay(engine, repeat_frames, fps)
    reports["controlled_repeated_sign"] = {
        "clip": REPEAT, "expected_transcript": ["DOG1", "DOG1"], "expected_sign": "DOG1",
        "transcript": session.transcript.entries, "results": events,
        "match": session.transcript.entries == ["DOG1", "DOG1"],
    }
    samples = [r for label in ("known_validation", "unsupported_validation") for r in reports[label] if r["model_ms"]]
    reports["latency"] = {
        name: {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
        for name in ("preprocessing_ms", "landmarks_ms", "model_ms", "total_ms")
        if (values := [row[name] for row in samples])
    }
    reports.update({
        "threshold": engine.threshold, "known_accepted": sum(bool(r["accepted_gloss"]) for r in reports["known_validation"]),
        "known_correct": sum(r["accepted_gloss"] == r["gloss"] for r in reports["known_validation"]),
        "unsupported_accepted_as_known": sum(bool(r["accepted_gloss"]) for r in reports["unsupported_validation"]),
        "scope": "Development video samples only. Unsupported results illustrate errors and are not an open-set estimate.",
    })
    comparison = []
    for threshold in (0.4, 0.5, 0.6):
        def accepted(row):
            return row["stable_votes"] >= 2 and row["candidates"] and row["candidates"][0]["score"] >= threshold

        kept = [row for row in reports["known_validation"] if accepted(row)]
        comparison.append({
            "threshold": threshold, "known_accepted": len(kept),
            "known_correct": sum(row["candidates"][0]["gloss"] == row["gloss"] for row in kept),
            "unsupported_accepted_as_known": sum(bool(accepted(row)) for row in reports["unsupported_validation"]),
        })
    reports["observational_thresholds"] = comparison
    OUTPUT.mkdir(parents=True, exist_ok=True)
    json_write(OUTPUT / "replay_report.json", reports)
    if not reports["controlled_repeated_sign"]["match"]:
        raise AssertionError("Controlled replay did not produce exactly two DOG1 entries.")
    print(json.dumps({k: reports[k] for k in (
        "known_accepted", "known_correct", "unsupported_accepted_as_known", "phase31_parity",
        "controlled_repeated_sign", "latency"
    )}, indent=2))


if __name__ == "__main__":
    run()
