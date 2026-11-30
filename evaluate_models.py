"""Phase 5 validation diagnostics, model freeze, and held-out evaluation."""

import argparse
import csv
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter_ns

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from optimize_models import OUTPUT
from sign_dataset import COORDINATES, SignDataset
from sign_models import CLASSES, FEATURES, FRAMES, load_checkpoint
from train_models import DATASETS, ROOT, csv_write, digest, json_write


THRESHOLDS = (0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
COVERAGE_EDGES = (0.0, 0.30, 0.50, 0.70, 1.01)
MIN_RETAINED = 0.80


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def manifest(root: Path, split: str) -> list[dict]:
    return [row for row in read_csv(root / "samples.csv") if row["split"] == split]


def evaluate_metrics(truth: np.ndarray, top: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    confusion = np.bincount(CLASSES * truth + top[:, 0], minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    support = confusion.sum(axis=1)
    guessed = confusion.sum(axis=0)
    correct = confusion.diagonal()
    precision = correct / np.maximum(guessed, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + guessed, 1)
    metrics = {
        "clips": int(len(truth)),
        "top1_accuracy": float(correct.sum() / len(truth)),
        "top3_accuracy": float(np.any(top == truth[:, None], axis=1).mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
    }
    return metrics, confusion, np.stack((precision, recall, f1, support), axis=1)


def confused_pairs(confusion: np.ndarray, glosses: list[str]) -> list[dict]:
    pairs = []
    for a in range(len(glosses)):
        for b in range(a + 1, len(glosses)):
            ab, ba = int(confusion[a, b]), int(confusion[b, a])
            if ab + ba:
                pairs.append({
                    "gloss_a": glosses[a], "gloss_b": glosses[b], "a_to_b": ab, "b_to_a": ba, "total": ab + ba,
                })
    return sorted(pairs, key=lambda row: (-row["total"], row["gloss_a"], row["gloss_b"]))


def threshold_curve(confidence: np.ndarray, correct: np.ndarray) -> list[dict]:
    rows = []
    for threshold in THRESHOLDS:
        accepted = confidence >= threshold
        n = int(accepted.sum())
        rows.append({
            "threshold": threshold, "accepted": n, "rejected": len(correct) - n,
            "accepted_fraction": n / len(correct), "rejected_fraction": 1 - n / len(correct),
            "accepted_accuracy": float(correct[accepted].mean()) if n else None,
        })
    return rows


def operating_point(rows: list[dict]) -> dict:
    return max(
        (row for row in rows if row["accepted_fraction"] >= MIN_RETAINED),
        key=lambda row: (row["accepted_accuracy"], row["accepted_fraction"], -row["threshold"]),
    )


def hand_coverage(features: torch.Tensor) -> np.ndarray:
    return features[:, :, COORDINATES:COORDINATES + 42].ne(0).any(dim=2).float().mean(dim=1).numpy()


def coverage_analysis(coverage: np.ndarray, correct: np.ndarray) -> tuple[list[dict], float | None]:
    error = ~correct
    correlation = float(np.corrcoef(coverage, error)[0, 1]) if coverage.std() and error.std() else None
    rows = []
    for lower, upper in zip(COVERAGE_EDGES, COVERAGE_EDGES[1:]):
        keep = (coverage >= lower) & (coverage < upper)
        n = int(keep.sum())
        rows.append({
            "minimum_coverage": lower, "maximum_coverage": min(upper, 1.0), "clips": n,
            "errors": int(error[keep].sum()), "accuracy": float(correct[keep].mean()) if n else None,
        })
    return rows, correlation


def test_dataset(root: Path) -> TensorDataset:
    features = np.load(root / "X_test.npy", allow_pickle=False)
    labels = np.load(root / "y_test.npy", allow_pickle=False)
    if features.shape != (483, FRAMES, FEATURES) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("The official test feature tensor is incomplete or invalid.")
    if labels.shape != (483,) or labels.dtype != np.int64 or set(labels.tolist()) != set(range(CLASSES)):
        raise ValueError("The official test labels are incomplete or invalid.")
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))


def predict(model, dataset) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        logits = torch.cat([model(features) for features, _ in DataLoader(dataset, batch_size=32)])
        probabilities = logits.softmax(dim=1).numpy()
    order = np.argsort(-probabilities, axis=1, kind="stable")[:, :3]
    return order, np.take_along_axis(probabilities, order, axis=1)


def predictions(
    root: Path, split: str, model, dataset, glosses: list[str], features: torch.Tensor, labels: torch.Tensor,
) -> tuple[list[dict], dict, np.ndarray, np.ndarray]:
    metadata = manifest(root, split)
    truth = labels.numpy()
    if (
        [int(row["row"]) for row in metadata] != list(range(len(truth)))
        or [int(row["class_id"]) for row in metadata] != truth.tolist()
        or any(row["gloss"] != glosses[index] for row, index in zip(metadata, truth))
        or len({row["video_file"] for row in metadata}) != len(truth)
    ):
        raise ValueError(f"Sample manifest does not align with {split} arrays.")
    order, prob = predict(model, dataset)
    coverage = hand_coverage(features)
    rows = []
    for row, classes, scores, visible in zip(metadata, order, prob, coverage):
        rows.append({
            "row": int(row["row"]), "video_file": row["video_file"], "signer_id": row["signer_id"],
            "true_gloss": row["gloss"], "predicted_gloss": glosses[classes[0]],
            "top1_probability": float(scores[0]), "top2_gloss": glosses[classes[1]],
            "top2_probability": float(scores[1]), "top3_gloss": glosses[classes[2]],
            "top3_probability": float(scores[2]), "hand_coverage": float(visible),
            "top1_correct": row["gloss"] == glosses[classes[0]],
            "top3_correct": row["gloss"] in [glosses[i] for i in classes],
        })
    metrics, confusion, per_class = evaluate_metrics(truth, order)
    return rows, metrics, confusion, per_class


def write_confusion(path: Path, confusion: np.ndarray, glosses: list[str]) -> None:
    csv_write(path, [
        {"true_gloss": gloss, **{name: int(value) for name, value in zip(glosses, row)}}
        for gloss, row in zip(glosses, confusion)
    ])


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion(path: Path, counts: np.ndarray, glosses: list[str], title: str) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    matrix = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for y, x in zip(*np.nonzero(counts)):
        ax.text(x, y, str(counts[y, x]), ha="center", va="center", fontsize=5.9,
                color="white" if matrix[y, x] > 0.53 else "#172f4a")
    ax.set(xticks=range(len(glosses)), yticks=range(len(glosses)), xlabel="Predicted gloss", ylabel="True gloss",
           title=title)
    ax.set_xticklabels(glosses, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticklabels(glosses, fontsize=6.5)
    fig.colorbar(image, ax=ax, label="Share of true class")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_validation(output, thresholds, coverage_bins, operating):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    valid = [r for r in thresholds if r["accepted"]]
    axes[0].plot([100*r["rejected_fraction"] for r in valid], [100*r["accepted_accuracy"] for r in valid],
                 color="#205e92", marker="o", markersize=3)
    axes[0].scatter(100*operating["rejected_fraction"], 100*operating["accepted_accuracy"], color="#aa442d")
    axes[0].set(xlabel="Rejected clips (%)", ylabel="Accuracy among accepted (%)", ylim=(70, 101),
                title="Validation confidence trade-off")
    labels = ["<30%", "30–49%", "50–69%", "70–100%"]
    heights = [100*(r["accuracy"] or 0) for r in coverage_bins]
    axes[1].bar(labels, heights, color="#337564")
    for i, (data, height) in enumerate(zip(coverage_bins, heights)):
        axes[1].text(i, height+2, f'n={data["clips"]}', ha="center", fontsize=8)
    axes[1].set(xlabel="Frames with a detected hand", ylabel="Accuracy (%)", ylim=(0, 106),
                title="Validation accuracy by hand coverage")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "validation_diagnostics.png", dpi=170)
    plt.close(fig)


def validate_and_freeze(output: Path) -> None:
    final = output / "final"
    if (final / "freeze.json").exists():
        raise SystemExit("The model is already frozen. Use a fresh optimization directory to select again.")
    selection_path = output / "validation_selection.json"
    selection = json.loads(selection_path.read_text())
    selected_run = selection["checkpoint_run"]["experiment"]
    seed_rows = read_csv(output / "finalist_seed_runs.csv")
    validation = output / "validation"
    validation.mkdir(exist_ok=True)
    chosen = None
    summaries = []
    for contender in selection["all_finalists"]:
        name = contender["configuration"]
        runs = [row for row in seed_rows if row["configuration"] == name]
        representative = min(runs, key=lambda row: (
            abs(float(row["val_macro_f1"]) - contender["mean_val_macro_f1"]), int(row["seed"])
        ))
        run = representative["experiment"]
        model, metadata = load_checkpoint(output / "runs" / run / "best.pt")
        source_root = DATASETS[metadata["preprocessing"]]
        glosses = sorted(metadata["class_mapping"], key=metadata["class_mapping"].get)
        data = SignDataset(source_root, "val")
        rows, metrics, confusion, _ = predictions(source_root, "val", model, data, glosses, data.features, data.labels)
        if len(rows) != 147 or abs(metrics["macro_f1"] - float(representative["val_macro_f1"])) > 1e-7:
            raise ValueError(f"Validation predictions do not match the checkpoint for {run}.")
        write_confusion(validation / f"{name}_confusion.csv", confusion, glosses)
        plot_confusion(validation / f"{name}_confusion.png", confusion, glosses, f"Validation · {name}")
        pairs = confused_pairs(confusion, glosses)
        csv_write(validation / f"{name}_confused_pairs.csv", pairs)
        correct = np.array([r["top1_correct"] for r in rows])
        bins, correlation = coverage_analysis(hand_coverage(data.features), correct)
        csv_write(validation / f"{name}_hand_coverage.csv", bins)
        summaries.append({"configuration": name, "run": run, **metrics,
                          "hand_coverage_error_correlation": correlation, "most_confused": pairs[:5]})
        if run == selected_run:
            chosen = (metadata, source_root, rows, bins, correlation)
    if chosen is None:
        raise ValueError("The selected run is not a three-seed finalist.")
    metadata, source_root, rows, bins, correlation = chosen
    curve = threshold_curve(np.array([r["top1_probability"] for r in rows]),
                            np.array([r["top1_correct"] for r in rows]))
    operating = operating_point(curve)
    csv_write(validation / "selected_predictions.csv", rows)
    csv_write(validation / "confidence_thresholds.csv", curve)
    plot_validation(validation, curve, bins, operating)
    json_write(validation / "validation_report.json", {
        "finalists": summaries, "selected_run": selected_run, "hand_coverage_error_correlation": correlation,
        "selected_operating_point": operating, "operating_point_rule": "Highest accepted validation accuracy "
        "with at least 80% retained; ties prefer retaining more clips.",
        "scope": "Known vocabulary only. These results do not evaluate unsupported signs.",
    })

    final.mkdir(exist_ok=True)
    shutil.copyfile(output / "runs" / selected_run / "best.pt", final / "model.pt")
    shutil.copyfile(selection_path, final / "validation_selection.json")
    shutil.copyfile(validation / "validation_report.json", final / "validation_report.json")
    for name in ("class_mapping.json", "preprocessing_config.json"):
        shutil.copyfile(source_root / name, final / name)
    json_write(final / "architecture.json", metadata["architecture"])
    json_write(final / "training_config.json", metadata["training_config"])
    json_write(final / "freeze.json", {
        "status": "frozen_on_validation", "run": selected_run, "preprocessing": metadata["preprocessing"],
        "operating_point": operating, "test_arrays_opened_at_freeze": False,
        "sha256": {name: digest(final / name) for name in (
            "model.pt", "validation_selection.json", "class_mapping.json", "preprocessing_config.json",
            "architecture.json", "training_config.json", "validation_report.json"
        )},
    })
    print(f"Frozen {selected_run} at validation threshold {operating['threshold']:.2f}. Test arrays remain unopened.")


def validate_freeze(final: Path) -> dict:
    freeze = final / "freeze.json"
    if not freeze.is_file():
        raise ValueError("Run validation and freeze the model before opening the test arrays.")
    locked = json.loads(freeze.read_text())
    if (
        locked["status"] != "frozen_on_validation"
        or set(locked["sha256"]) != {
            "model.pt", "validation_selection.json", "class_mapping.json", "preprocessing_config.json",
            "architecture.json", "training_config.json", "validation_report.json",
        }
        or any(digest(final / name) != checksum for name, checksum in locked["sha256"].items())
    ):
        raise ValueError("Frozen model files changed after validation.")
    validation = json.loads((final / "validation_report.json").read_text())
    if validation["selected_operating_point"] != locked["operating_point"]:
        raise ValueError("Frozen confidence threshold changed after validation.")
    return locked


def cpu_timer(model, features: torch.Tensor) -> dict:
    latencies = []
    with torch.inference_mode():
        for i in range(50):
            model(features[i:i+1])
        for i in range(1000):
            index = i % len(features)
            sample = features[index:index+1]
            start = perf_counter_ns()
            model(sample)
            latencies.append((perf_counter_ns() - start) / 1e6)
    return {"mean_ms": float(np.mean(latencies)), "p95_ms": float(np.percentile(latencies, 95)),
            "iterations": 1000, "warmup": 50, "batch_size": 1, "threads": torch.get_num_threads(),
            "platform": platform.platform(), "torch": str(torch.__version__),
            "scope": "Forward pass on precomputed features; excludes landmark extraction and I/O."}


def failure_examples(rows, pairs):
    examples = []
    for pair in pairs[:5]:
        a, b = pair["gloss_a"], pair["gloss_b"]
        for source, target in ((a, b), (b, a)):
            matches = [r for r in rows if r["true_gloss"] == source and r["predicted_gloss"] == target]
            if matches:
                examples.append({"pair_errors": pair["total"], **max(matches, key=lambda row: row["top1_probability"])})
    return examples


def plot_failure_examples(path, examples, metadata):
    import cv2

    plt = pyplot()
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 1.9 * len(examples)), squeeze=False, layout="constrained")
    for r, subplots in zip(examples, axes):
        row = metadata[r["row"]]
        video = ROOT / "data" / "ASL_Citizen" / "videos" / row["video_file"]
        capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        try:
            start = int(row.get("sample_start", 0))
            end = int(row.get("sample_end", round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
            for i, (fraction, ax) in enumerate(zip((0.25, 0.50, 0.75), subplots)):
                capture.set(cv2.CAP_PROP_POS_FRAMES, round(start + fraction * (end - start)))
                ok, frame = capture.read()
                if ok:
                    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                else:
                    ax.text(0.5, 0.5, "Frame unavailable", transform=ax.transAxes, ha="center")
                title = f'{r["true_gloss"]} → {r["predicted_gloss"]}' if i == 0 else (
                    f'{r["signer_id"]} · {r["top1_probability"]:.0%} confidence' if i == 1
                    else f'Test row {r["row"]} · {r["hand_coverage"]:.0%} hand coverage'
                )
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        finally:
            capture.release()
    fig.savefig(path, dpi=155)
    plt.close(fig)


def held_out_evaluation(output: Path) -> None:
    final = output / "final"
    locked = validate_freeze(final)
    model, metadata = load_checkpoint(final / "model.pt")
    if metadata["experiment"] != locked["run"] or metadata["preprocessing"] != locked["preprocessing"]:
        raise ValueError("Checkpoint metadata differs from the frozen configuration.")
    source_root = DATASETS[locked["preprocessing"]]
    for name in ("class_mapping.json", "preprocessing_config.json"):
        if digest(source_root / name) != locked["sha256"][name]:
            raise ValueError(f"The preprocessed evaluation source differs from frozen {name}.")
    test_rows = manifest(source_root, "test")
    development = manifest(source_root, "train") + manifest(source_root, "val")
    for key in ("video_file", "signer_id"):
        if {r[key] for r in development} & {r[key] for r in test_rows}:
            raise ValueError(f"Test leakage in {key}.")
    data = test_dataset(source_root)
    features, labels = data.tensors
    glosses = sorted(metadata["class_mapping"], key=metadata["class_mapping"].get)
    rows, metrics, counts, per_class = predictions(source_root, "test", model, data, glosses, features, labels)
    output = output / "test"
    output.mkdir(exist_ok=True)
    csv_write(output / "predictions.csv", rows)
    csv_write(output / "per_class.csv", [
        {"gloss": name, "precision": p, "recall": r, "f1": f, "support": int(s)}
        for name, (p, r, f, s) in zip(glosses, per_class)
    ])
    write_confusion(output / "confusion_matrix.csv", counts, glosses)
    plot_confusion(output / "confusion_matrix.png", counts, glosses, "Held-out test · frozen SignBridge model")
    pairs = confused_pairs(counts, glosses)
    csv_write(output / "confused_pairs.csv", pairs)
    examples = failure_examples(rows, pairs)
    csv_write(output / "failure_examples.csv", examples)
    plot_failure_examples(output / "failure_examples.png", examples, test_rows)

    by_signer = []
    for signer in sorted({row["signer_id"] for row in rows}):
        group = [r for r in rows if r["signer_id"] == signer]
        by_signer.append({
            "signer_id": signer, "clips": len(group),
            "top1_accuracy": sum(r["top1_correct"] for r in group) / len(group),
            "top3_accuracy": sum(r["top3_correct"] for r in group) / len(group),
            "mean_hand_coverage": float(np.mean([r["hand_coverage"] for r in group])),
        })
    by_signer.sort(key=lambda row: (row["top1_accuracy"], row["signer_id"]))
    csv_write(output / "unseen_signers.csv", by_signer)
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh([f'{r["signer_id"]} (n={r["clips"]})' for r in by_signer],
            [100*r["top1_accuracy"] for r in by_signer], color="#286d82")
    ax.axvline(100*metrics["top1_accuracy"], color="#a5412e", linestyle="--", label="Overall")
    ax.set(xlabel="Top-1 accuracy (%)", xlim=(0, 101), title="Held-out accuracy across unseen signers")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(output / "unseen_signers.png", dpi=170)
    plt.close(fig)

    threshold = locked["operating_point"]["threshold"]
    accepted = [row for row in rows if row["top1_probability"] >= threshold]
    report = {
        "dataset": locked["preprocessing"], "checkpoint_run": locked["run"], "checkpoint_sha256": locked["sha256"]["model.pt"],
        "test_source_sha256": {name: digest(source_root / name) for name in ("X_test.npy", "y_test.npy")},
        **metrics,
        "parameters": sum(p.numel() for p in model.parameters()),
        "float32_parameter_bytes": sum(p.numel()*p.element_size() for p in model.parameters()),
        "checkpoint_bytes": (final / "model.pt").stat().st_size, "latency": cpu_timer(model, features),
        "unseen_signers": len(by_signer), "most_confused": pairs[:10],
        "validation_selected_threshold": {
            "threshold": threshold, "accepted": len(accepted), "rejected": len(rows)-len(accepted),
            "accepted_accuracy": sum(r["top1_correct"] for r in accepted) / len(accepted) if accepted else None,
            "rejection_fraction": 1-len(accepted)/len(rows),
        },
        "scope": "Primary metrics include every test clip. Threshold results concern known vocabulary only.",
    }
    json_write(output / "evaluation_report.json", report)
    print(f"Held-out {metrics['clips']} clips | top-1 {metrics['top1_accuracy']:.2%} | "
          f"top-3 {metrics['top3_accuracy']:.2%} | macro F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    (validate_and_freeze if args.stage == "validate" else held_out_evaluation)(args.output)
