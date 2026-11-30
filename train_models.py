"""Train and compare SignBridge Phase 4 models using train and validation only."""

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sign_dataset import AUGMENT_PROBABILITY, SCALE_JITTER, XY_JITTER, make_loaders
from sign_models import ARCHITECTURES, CLASSES, FEATURES, FRAMES, ModelConfig, SignClassifier, load_checkpoint, make_checkpoint


ROOT = Path(__file__).resolve().parent
DATASETS = {"phase3": ROOT / "outputs" / "preprocessed", "phase3.1": ROOT / "outputs" / "preprocessed_v31"}
DEFAULT_OUTPUT = ROOT / "outputs" / "models_phase4"
EXPERIMENTS = (
    ("lstm64_v31", "lstm64", "phase3.1"),
    ("lstm128_v31", "lstm128", "phase3.1"),
    ("gru128_v31", "gru128", "phase3.1"),
    ("lstm64_v3", "lstm64", "phase3"),
)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1729
    batch_size: int = 32
    initial_lr: float = 0.001
    weight_decay: float = 0.01
    label_smoothing: float = 0.03
    clip_grad_norm: float = 1.0
    max_epochs: int = 100
    patience: int = 15
    lr_patience: int = 5
    lr_factor: float = 0.5
    min_lr: float = 0.0000625
    augment: bool = True


def seed_run(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)


def validation_scores(labels: torch.Tensor, predictions: torch.Tensor) -> tuple[float, float]:
    confusion = torch.bincount(
        (labels * CLASSES + predictions).cpu(), minlength=CLASSES * CLASSES
    ).reshape(CLASSES, CLASSES)
    correct = confusion.diag()
    support = confusion.sum(dim=1) + confusion.sum(dim=0)
    f1 = (2 * correct / support.clamp_min(1)).mean()
    return (correct.sum() / confusion.sum()).item(), f1.item()


def epoch_pass(
    model: SignClassifier,
    batches: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    grad_limit: float = 1.0,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    detached_loss = torch.zeros((), device=device)
    predictions, targets = [], []
    with torch.set_grad_enabled(training):
        for features, labels in batches:
            features, labels = features.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_limit)
                optimizer.step()
            detached_loss += loss.detach() * labels.size(0)
            predictions.append(logits.detach().argmax(dim=1))
            targets.append(labels)
    accuracy, macro_f1 = validation_scores(torch.cat(targets), torch.cat(predictions))
    return detached_loss.item() / len(batches.dataset), accuracy, macro_f1


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def csv_write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_sources() -> dict[str, dict]:
    data = {}
    for name, root in DATASETS.items():
        mapping = json.loads((root / "class_mapping.json").read_text())
        config = json.loads((root / "preprocessing_config.json").read_text())
        if sorted(mapping.values()) != list(range(CLASSES)):
            raise ValueError(f"Invalid class IDs for {name}.")
        if (
            (config["frames"], config["feature_count"]) != (FRAMES, FEATURES)
            or config["layout"]["xyz"] != [0, 147]
            or config["layout"]["presence"] != [147, 196]
            or config["layout"]["observed_shoulder_anchor"] != 196
        ):
            raise ValueError(f"Invalid feature layout for {name}.")
        with (root / "samples.csv").open(encoding="utf-8", newline="") as stream:
            records = [
                (r["split"], int(r["row"]), r["video_file"], r["signer_id"], r["gloss"], int(r["class_id"]))
                for r in csv.DictReader(stream) if r["split"] in ("train", "val")
            ]
        if any(mapping[gloss] != class_id for _, _, _, _, gloss, class_id in records):
            raise ValueError(f"Inconsistent class IDs in the {name} sample manifest.")
        identifiers = {split: {(r[2], r[3]) for r in records if r[0] == split} for split in ("train", "val")}
        if (
            {video for video, _ in identifiers["train"]} & {video for video, _ in identifiers["val"]}
            or {signer for _, signer in identifiers["train"]} & {signer for _, signer in identifiers["val"]}
        ):
            raise ValueError(f"Train/validation leakage in {name}.")
        for split in ("train", "val"):
            pairs = [(r[1], r[5]) for r in records if r[0] == split]
            y = np.load(root / f"y_{split}.npy", allow_pickle=False)
            if pairs != list(enumerate(y.tolist())) or set(y.tolist()) != set(range(CLASSES)):
                raise ValueError(f"Labels and manifest rows do not align for {name}/{split}.")
        data[name] = {
            "mapping": mapping, "config": config, "records": records,
            "sha256": {
                name: digest(root / name)
                for name in ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
                             "class_mapping.json", "preprocessing_config.json")
            },
        }
    baseline, improved = data["phase3"], data["phase3.1"]
    if (
        baseline["records"] != improved["records"]
        or baseline["mapping"] != improved["mapping"]
        or baseline["config"]["layout"] != improved["config"]["layout"]
    ):
        raise ValueError("The ablation datasets must share samples, labels, and feature layout.")
    return data


def run_experiment(
    name: str, architecture: str, preprocessing: str, source: dict,
    settings: TrainingConfig, device: torch.device, output: Path,
    *, model_config: ModelConfig | None = None,
) -> tuple[dict, list[dict]]:
    seed_run(settings.seed, device)
    train, val = make_loaders(DATASETS[preprocessing], settings.batch_size, settings.seed, augment=settings.augment)
    model = SignClassifier(model_config or ARCHITECTURES[architecture]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.initial_lr, weight_decay=settings.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=settings.label_smoothing)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings.lr_factor, patience=settings.lr_patience, min_lr=settings.min_lr,
    )
    run_dir = output / name
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_key = (-1.0, float("-inf"))
    best = None
    checkpoint = None
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    start = perf_counter()
    for epoch in range(1, settings.max_epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy, _ = epoch_pass(
            model, train, criterion, device, optimizer=optimizer, grad_limit=settings.clip_grad_norm
        )
        val_loss, val_accuracy, val_f1 = epoch_pass(model, val, criterion, device)
        if not np.isfinite([train_loss, val_loss, val_f1]).all():
            raise RuntimeError(f"Non-finite metrics in {name}, epoch {epoch}.")
        metrics = {
            "epoch": epoch, "learning_rate": lr, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy, "val_macro_f1": val_f1,
        }
        history.append(metrics)
        key = (val_f1, -val_loss)
        if key > best_key:
            best_key = key
            best = metrics
            checkpoint = make_checkpoint(
                model, experiment=name, preprocessing=preprocessing, selected_epoch=epoch,
                class_mapping=source["mapping"], preprocessing_config=source["config"],
                source_sha256=source["sha256"], validation=metrics, training_config=asdict(settings),
            )
        scheduler.step(val_f1)
        if epoch == 1 or epoch % 5 == 0:
            print(f"{name} epoch {epoch:3} | loss {train_loss:.3f}/{val_loss:.3f} | "
                  f"accuracy {train_accuracy:.1%}/{val_accuracy:.1%} | val macro F1 {val_f1:.4f}", flush=True)
        if epoch - best["epoch"] >= settings.patience:
            break

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = perf_counter() - start
    summary = {
        "experiment": name, "architecture": architecture, "preprocessing": preprocessing, "seed": settings.seed,
        "device": str(device), "parameters": parameter_count, "epochs_run": len(history),
        "best_epoch": best["epoch"], "duration_seconds": round(elapsed, 3),
        **{key: value for key, value in best.items() if key not in ("epoch", "learning_rate")},
    }
    torch.save(checkpoint, run_dir / "best.pt")
    csv_write(run_dir / "history.csv", history)
    json_write(run_dir / "summary.json", summary)
    print(f"{name} complete in {elapsed:.1f}s | best epoch {best['epoch']} | "
          f"val macro F1 {best['val_macro_f1']:.4f}", flush=True)
    return summary, history


def plot_curves(output: Path, results: list[dict], histories: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = (
        ("train_loss", "Training cross-entropy"), ("val_loss", "Validation cross-entropy"),
        ("train_accuracy", "Training accuracy"), ("val_accuracy", "Validation accuracy"),
        ("val_macro_f1", "Validation macro F1"),
    )
    colors = ["#22669b", "#9e4718", "#2b785d", "#7e5098"]
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), layout="constrained")
    for ax, (key, label) in zip(axes.flat, columns):
        for result, color in zip(results, colors):
            name = result["experiment"]
            history = histories[name]
            ax.plot([row["epoch"] for row in history], [row[key] for row in history], color=color,
                    label=name, linewidth=1.5)
            if key == "val_macro_f1":
                ax.scatter(result["best_epoch"], result[key], color=color, zorder=3, s=18)
        ax.set(title=label, xlabel="Epoch")
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def run_suite(output: Path, device_mode: str, threads: int) -> None:
    settings = TrainingConfig()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = validate_sources()
    output.mkdir(parents=True, exist_ok=True)
    json_write(output / "training_config.json", {
        **asdict(settings), "torch_version": str(torch.__version__), "device_mode": device_mode, "cpu_threads": threads,
        "deterministic_algorithms": True,
        "optimizer": "AdamW", "criterion": "CrossEntropyLoss",
        "augmentation": {"probability": AUGMENT_PROBABILITY, "scale_jitter": SCALE_JITTER,
                         "xy_shift": XY_JITTER, "train_only": True},
        "selection": "highest validation macro F1; ties prefer fewer parameters then lower validation loss",
    })
    results, histories = [], {}
    for name, architecture, preprocessing in EXPERIMENTS:
        backend = "mps" if device_mode == "mps" or (device_mode == "hybrid" and architecture == "lstm128") else "cpu"
        try:
            summary, history = run_experiment(
                name, architecture, preprocessing, sources[preprocessing], settings, torch.device(backend), output
            )
        except (RuntimeError, NotImplementedError) as error:
            if backend != "mps":
                raise
            print(f"{name}: MPS failed ({error}). Restarting on CPU with the same seed.", flush=True)
            summary, history = run_experiment(
                name, architecture, preprocessing, sources[preprocessing], settings, torch.device("cpu"), output
            )
        results.append(summary)
        histories[name] = history
    ranked = sorted(results, key=lambda x: (-x["val_macro_f1"], x["parameters"], x["val_loss"]))
    winner = ranked[0]
    for result in ranked:
        result["selected"] = result is winner
        result["accuracy_gap"] = result["train_accuracy"] - result["val_accuracy"]
    csv_write(output / "experiment_comparison.csv", ranked)
    plot_curves(output, results, histories)

    selected = output / "selected"
    selected.mkdir(exist_ok=True)
    checkpoint_path = selected / "model.pt"
    shutil.copyfile(output / winner["experiment"] / "best.pt", checkpoint_path)
    _, checkpoint = load_checkpoint(checkpoint_path)
    json_write(selected / "architecture.json", checkpoint["architecture"])
    source_root = DATASETS[winner["preprocessing"]]
    for name in ("class_mapping.json", "preprocessing_config.json"):
        shutil.copyfile(source_root / name, selected / name)

    paired = {x["preprocessing"]: x for x in results if x["architecture"] == "lstm64"}
    json_write(output / "training_report.json", {
        "status": "complete", "selected": winner, "experiments": ranked,
        "lstm64_ablation_improved_minus_original": {
            metric: paired["phase3.1"][metric] - paired["phase3"][metric]
            for metric in ("val_macro_f1", "val_accuracy", "val_loss")
        },
        "total_training_seconds": round(sum(x["duration_seconds"] for x in results), 3),
    })
    print(f"Selected {winner['experiment']} | validation macro F1 {winner['val_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps", "hybrid"), default="cpu",
                        help="Hybrid uses MPS for LSTM-128, CPU for both paired LSTM-64 runs and GRU-128.")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.device in ("mps", "hybrid") and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this session. Use --device cpu.")
    run_suite(args.output.expanduser(), args.device, args.threads)
