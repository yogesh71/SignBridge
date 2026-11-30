"""Check training-clip parity and controlled live capture stresses without opening test data."""

from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from hand_landmarks import FrameLandmarks
from hand_quality import QualityFeatureExtractor
from preprocess_quality import extract_clip
from recognition import Capture, InferenceEngine, Mode, RecognitionSession, TimedFrame, sampling_plan
from train_models import ROOT, json_write
from verify_recognition import DATASET, read_video, rows
from webcam_landmarks import draw_overlay


THANKYOU = "7535449770372906-THANK YOU.mp4"
REACH_CLIP = "15011820658062458-DOG.mp4"


def capture_of(frames, fps, *, live=False):
    timed = tuple(TimedFrame.from_bgr(round(i * 1000 / fps), frame) for i, frame in enumerate(frames))
    end = timed[-1].timestamp_ms
    return Capture(1, timed, fps, end, end, live=live)


def boundary_replay(engine, frames, fps, timed):
    session = RecognitionSession(Mode.MANUAL, fps, timed=timed, take_seconds=3.1)
    for i, frame in enumerate(frames):
        event = session.feed(frame, round(i * 1000 / fps))
        if i == 0:
            session.toggle_manual()
        if event is not None:
            break
    else:
        event = session.toggle_manual()
    assert event is not None
    prediction, details = engine.analyze(event, diagnostics=True)
    return {
        "controls": event.controls, "raw_frames_in_capture": len(event.frames),
        "first_source_ms": event.frames[0].timestamp_ms, "last_source_ms": event.frames[-1].timestamp_ms,
        "window_in_capture": details.sampling.window if details.sampling else None,
        "active_in_capture": details.sampling.active if details.sampling else None,
        "prediction": asdict(prediction),
    }


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    engine = InferenceEngine()
    train = rows(ROOT / "outputs" / "splits" / "train.csv")
    assert any(row["Video file"] == THANKYOU and row["Gloss"] == "THANKYOU" for row in train)
    bgr, fps = read_video(THANKYOU)
    capture = capture_of(bgr, fps)
    plan = sampling_plan(capture.frames, fps, trim=engine.trim)
    features = engine.encode(capture, plan)
    offline, info = extract_clip(DATASET / "videos" / THANKYOU, engine.settings, engine.trim)
    np.testing.assert_array_equal(features, offline)
    assert plan.window == (info["sample_start"], info["sample_end"])
    assert plan.active == (info["active_start"], info["active_end"])
    with torch.inference_mode():
        scores = engine.model(torch.from_numpy(features[None])).softmax(1)
        offline_scores = engine.model(torch.from_numpy(offline[None])).softmax(1)
        torch.testing.assert_close(scores, offline_scores, atol=0, rtol=0)
    live_plan = sampling_plan(capture.frames, fps, trim=engine.trim, live=True)
    np.testing.assert_array_equal(live_plan.indices, plan.indices)
    np.testing.assert_array_equal(engine.encode(replace(capture, live=True), live_plan), offline)

    unmirrored = bgr[0].copy()
    blank = FrameLandmarks(np.zeros((2, 21, 3), dtype=np.float32), np.zeros(2, dtype=bool), ())
    draw_overlay(bgr[0], blank, 30, mirrored=True, debug=False)
    np.testing.assert_array_equal(bgr[0], unmirrored)
    mirrored_vectors = {}
    with QualityFeatureExtractor(engine.settings) as extractor:
        for i in np.unique(plan.indices):
            frame = capture.frames[i]
            mirrored_vectors[i] = extractor.extract(cv2.flip(frame.image, 1), frame.timestamp_ms, input_mirrored=True)
    np.testing.assert_array_equal(np.stack([mirrored_vectors[i] for i in plan.indices]), offline)

    recordings = []
    for row in train:
        if row["Gloss"] != "THANKYOU":
            continue
        raw, rate = read_video(row["Video file"])
        result = engine.infer(capture_of(raw, rate))
        recordings.append({"video_file": row["Video file"], "signer": row["Participant ID"], **asdict(result)})
        print(row["Participant ID"], result.gloss or result.reason, flush=True)

    # Reproduce irregular capture by dropping actual frames in deterministic bursts.
    kept = [i for i in range(len(bgr)) if i % 12 not in (4, 5)] + [len(bgr)-1]
    irregular = tuple(capture.frames[i] for i in sorted(set(kept)))
    rate = (len(irregular)-1)*1000/(irregular[-1].timestamp_ms-irregular[0].timestamp_ms)
    timing = []
    for aligned in (False, True):
        event = replace(capture, frames=irregular, fps=rate, live=aligned)
        result, details = engine.analyze(event, diagnostics=True)
        timestamps = np.array([irregular[i].timestamp_ms for i in details.sampling.indices])
        timing.append({
            "sampling": "timestamp grid" if aligned else "frame order",
            "distinct_source_frames": int(len(np.unique(timestamps))),
            "sample_interval_sd_ms": float(np.diff(timestamps).std()),
            "sampled_source_ms": timestamps.tolist(), "prediction": asdict(result),
        })

    reaches, _ = read_video(REACH_CLIP)
    # This controlled stress test inserts actual reach footage with a scene cut.
    # It tests boundary exclusion, rather than estimating keyboard effects in the wild.
    reach_indices = list(range(0, 14)) + list(range(len(reaches)-28, len(reaches)-4))
    edges = [cv2.resize(reaches[i], (bgr[0].shape[1], bgr[0].shape[0])) for i in reach_indices]
    start = round(1.2 * fps)
    lead = ([bgr[0]] * start + edges)[-start:]
    sequence = lead + bgr + [bgr[-1]] * (round(3.1*fps)-len(bgr)) + edges[:14]
    paired = [boundary_replay(engine, sequence, fps, timed) for timed in (False, True)]
    assert paired[0]["first_source_ms"] == 0 and paired[1]["first_source_ms"] >= 1200
    assert paired[1]["last_source_ms"] < paired[0]["last_source_ms"]
    report = {
        "training_clip_parity": {
            "video_file": THANKYOU, "bit_identical_features": True, "identical_softmax_scores": True,
            "top1": engine.glosses[int(scores.argmax(1))], "top1_score": float(scores.max()),
            "sample_window": plan.window, "motion_window": plan.active,
            "uniform_cadence_live_path_matches_offline": True, "mirror_preview_keeps_input_unchanged": True,
            "explicitly_canonicalized_mirrored_frames_match_offline": True,
        },
        "thankyou_training_recordings": recordings, "irregular_capture_stress": timing,
        "boundary_stress": {
            "description": "Same isolated THANKYOU with unrelated prerecorded reaches before and after, including scene cuts. "
                           "Illustrates contamination and its exclusion by the timed controls.",
            "results": paired,
        },
        "scope": "Development footage only. Different dataset signers and synthetic timing changes do not establish "
                 "the cause of the user's repeated live failures.",
    }
    output = ROOT / "outputs" / "realtime_phase6" / "reliability_investigation.json"
    json_write(output, report)
    print(output)


if __name__ == "__main__":
    run()
