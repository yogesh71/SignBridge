"""Phase 5 validation-only preprocessing ablation and model optimization."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics

import torch

from sign_models import ARCHITECTURES
from train_models import ROOT, TrainingConfig, csv_write, digest, json_write, run_experiment, validate_sources


OUTPUT = ROOT / "outputs" / "models_phase5"
SEEDS = (1729, 3037, 6143)
PREPROCESSING = ("phase3", "phase3.1")
BASE = TrainingConfig()
CPU = torch.device("cpu")


def base_name(architecture: str, preprocessing: str) -> str:
    return f"{architecture}_{preprocessing.replace('.', '')}"


def experiment(output, sources, architecture, preprocessing, seed, variant="baseline", model=None, settings=None):
    model = model or ARCHITECTURES[architecture]
    settings = replace(settings or BASE, seed=seed)
    name = f"{base_name(architecture, preprocessing)}_{variant}_s{seed}"
    runs = output / "runs"
    path = runs / name
    source = sources[preprocessing]
    spec = {
        "architecture": asdict(model), "training": asdict(settings), "seed": seed,
        "source_sha256": source["sha256"], "torch": str(torch.__version__),
        "device": "cpu", "cpu_threads": 1,
        "implementation_sha256": {
            filename: digest(ROOT / filename) for filename in ("train_models.py", "sign_models.py", "sign_dataset.py")
        },
    }
    manifest = path / "run_config.json"
    if (
        manifest.is_file() and json.loads(manifest.read_text()) == spec
        and all((path / f).is_file() for f in ("summary.json", "history.csv", "best.pt"))
    ):
        print(f"Reusing {name}", flush=True)
        return json.loads((path / "summary.json").read_text())
    metrics, _ = run_experiment(name, architecture, preprocessing, source, settings, CPU, runs, model_config=model)
    json_write(manifest, spec)
    return metrics


def score(result):
    return (-result["val_macro_f1"], result["parameters"], result["val_loss"])


def aggregate(configuration, results):
    metrics = {
        "configuration": configuration, "architecture": results[0]["architecture"],
        "preprocessing": results[0]["preprocessing"], "parameters": results[0]["parameters"],
        "seeds": len(results),
    }
    for name in ("val_macro_f1", "val_accuracy"):
        values = [run[name] for run in results]
        metrics[f"mean_{name}"] = statistics.mean(values)
        metrics[f"sd_{name}"] = statistics.stdev(values)
    return metrics


def optimize(output: Path) -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "final" / "freeze.json").exists():
        raise SystemExit("Use a fresh --output directory to rerun model selection after freezing.")
    sources = validate_sources()
    base_runs = {}
    ablation = []
    for arch in ARCHITECTURES:
        original, improved = [
            experiment(output, sources, arch, prep, SEEDS[0]) for prep in PREPROCESSING
        ]
        base_runs.update({(arch, x["preprocessing"]): x for x in (original, improved)})
        ablation.append({
            "architecture": arch, "seed": SEEDS[0], "device": "cpu",
            **{f"{metric}_{tag}": result[metric] for metric in ("val_macro_f1", "val_accuracy")
               for tag, result in (("phase3", original), ("phase31", improved))},
            "delta_f1_phase31_minus_phase3": improved["val_macro_f1"] - original["val_macro_f1"],
            "delta_accuracy_phase31_minus_phase3": improved["val_accuracy"] - original["val_accuracy"],
        })
    csv_write(output / "preprocessing_ablation.csv", ablation)

    top_two = sorted(base_runs, key=lambda k: score(base_runs[k]))[:2]
    contenders = {}
    for arch, prep in top_two:
        contenders[base_name(arch, prep)] = [
            base_runs[arch, prep], *[experiment(output, sources, arch, prep, seed) for seed in SEEDS[1:]]
        ]
    repeated = [aggregate(name, runs) for name, runs in contenders.items()]
    repeated.sort(key=lambda row: (-row["mean_val_macro_f1"], row["parameters"]))
    csv_write(output / "baseline_three_seed_comparison.csv", repeated)

    arch, prep = repeated[0]["architecture"], repeated[0]["preprocessing"]
    family = ARCHITECTURES[arch]
    variants = {
        "lr_lower": (family, replace(BASE, initial_lr=0.0007)),
        "lr_higher": (family, replace(BASE, initial_lr=0.0014)),
        "hidden96": (replace(family, hidden_size=96), BASE),
        "dropout_higher": (replace(family, head_dropout=0.35), BASE),
        "decay_higher": (family, replace(BASE, weight_decay=0.03)),
        "no_augmentation": (family, replace(BASE, augment=False)),
    }
    screening = [{"variant": "baseline", **base_runs[arch, prep]}]
    for tag, (model, settings) in variants.items():
        screening.append({"variant": tag, **experiment(
            output, sources, arch, prep, SEEDS[0], tag, model, settings
        )})
    screening.sort(key=score)
    csv_write(output / "hyperparameter_screen.csv", screening)
    # Confirm the strongest non-baseline variant. This also measures robustness if
    # the unmodified model wins the initial screen.
    candidate = next(run for run in screening if run["variant"] != "baseline")
    tag = candidate["variant"]
    model, settings = variants[tag]
    contenders[f"{base_name(arch, prep)}_{tag}"] = [
        candidate, *[experiment(output, sources, arch, prep, seed, tag, model, settings) for seed in SEEDS[1:]]
    ]
    compared = [aggregate(name, runs) for name, runs in contenders.items()]
    compared.sort(key=lambda row: (-row["mean_val_macro_f1"], row["sd_val_macro_f1"], row["parameters"]))
    csv_write(output / "finalist_three_seed_comparison.csv", compared)
    csv_write(output / "finalist_seed_runs.csv", [
        {"configuration": name, **{key: value for key, value in run.items() if key != "variant"}}
        for name, runs in contenders.items() for run in runs
    ])
    winner = compared[0]
    # Freeze the seed whose validation macro F1 is closest to the winning mean.
    # This avoids choosing a lucky seed within the winning configuration.
    chosen = min(contenders[winner["configuration"]], key=lambda run: (
        abs(run["val_macro_f1"] - winner["mean_val_macro_f1"]), run["seed"]
    ))
    json_write(output / "validation_selection.json", {
        "seed_plan": list(SEEDS), "backend": "cpu", "winner": winner, "checkpoint_run": chosen,
        "selection": "Highest three-seed mean validation macro F1; ties use lower sample SD then fewer parameters. "
                     "Chosen seed has validation macro F1 closest to its configuration mean.",
        "screening": "One factor at a time on the strongest three-seed baseline; strongest non-baseline trial "
                     "confirmed on the other two fixed seeds.",
        "baseline_finalists": repeated, "all_finalists": compared,
    })
    print(f"Validation selected {chosen['experiment']} (mean macro F1 {winner['mean_val_macro_f1']:.4f})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    optimize(args.output)
