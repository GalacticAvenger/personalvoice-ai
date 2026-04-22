"""Ablation studies for PersonalVoice AI.

Aim 3 of the proposal calls for ablations on:
  - Training data size: 50 / 100 / 200 / 500 documents
  - Genre mix: emails-only vs essays-only vs mixed
  - Instruction diversity: simple (single template) vs synthetic (heuristic)
  - Target modules: attention-only vs attention+MLP

This module prepares the ablation datasets and dispatches training runs. It
reuses the sweep infrastructure so each ablation cell shares the same logging
and results-JSON shape as a hyperparameter sweep.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from rich.console import Console

from ..preprocessing.dataset_creator import DatasetCreator, detect_genre
from .sweep import SweepRun, _format_run_id, _save_results

console = Console()


ATTENTION_ONLY = ["q_proj", "k_proj", "v_proj", "o_proj"]
ATTENTION_PLUS_MLP = ATTENTION_ONLY + ["gate_proj", "up_proj", "down_proj"]


@dataclass
class AblationSpec:
    """A single ablation cell."""

    name: str
    description: str
    training_overrides: Dict = field(default_factory=dict)
    dataset_filter: Optional[Dict] = None  # {"genre": "email", "size": 100, ...}


DEFAULT_ABLATIONS: List[AblationSpec] = [
    # Data size
    AblationSpec("data_size_50", "50 source docs", dataset_filter={"size": 50}),
    AblationSpec("data_size_100", "100 source docs", dataset_filter={"size": 100}),
    AblationSpec("data_size_200", "200 source docs", dataset_filter={"size": 200}),
    AblationSpec("data_size_500", "500 source docs", dataset_filter={"size": 500}),

    # Genre mix
    AblationSpec("emails_only", "Emails only", dataset_filter={"genre": "email"}),
    AblationSpec("articles_only", "Articles/essays only",
                 dataset_filter={"genre": "article"}),
    AblationSpec("mixed", "Mixed genres (no filter)"),

    # Instruction diversity
    AblationSpec("simple_instructions", "Simple templates only",
                 dataset_filter={"synthetic_instructions": False}),
    AblationSpec("synthetic_instructions", "Synthetic heuristic instructions",
                 dataset_filter={"synthetic_instructions": True}),

    # Adapter placement
    AblationSpec("attention_only", "LoRA on attention modules only",
                 training_overrides={"target_modules": ATTENTION_ONLY}),
    AblationSpec("attention_plus_mlp", "LoRA on attention + MLP",
                 training_overrides={"target_modules": ATTENTION_PLUS_MLP}),
]


def _filter_texts(texts: List[str], filt: Dict, seed: int = 42) -> List[str]:
    """Apply a dataset filter in-place to a list of source texts."""
    result = texts
    if "genre" in filt:
        target = filt["genre"]
        result = [t for t in result if detect_genre(t) == target]
    if "size" in filt:
        rng = random.Random(seed)
        rng.shuffle(result)
        result = result[: filt["size"]]
    return result


def prepare_ablation_dataset(
    source_dir: Path,
    ablation_dir: Path,
    spec: AblationSpec,
    dataset_config: Dict,
) -> Path:
    """Build a JSONL dataset for one ablation cell."""
    source_dir = Path(source_dir)
    ablation_dir = Path(ablation_dir)
    ablation_dir.mkdir(parents=True, exist_ok=True)

    texts = []
    for fp in source_dir.glob("*.txt"):
        if "stats" in fp.name:
            continue
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            t = f.read().strip()
            if t:
                texts.append(t)

    filt = spec.dataset_filter or {}
    texts = _filter_texts(texts, filt)

    cfg = copy.deepcopy(dataset_config)
    if "synthetic_instructions" in filt:
        cfg["synthetic_instructions"] = filt["synthetic_instructions"]

    creator = DatasetCreator(cfg)
    if creator.synthetic_instructions:
        examples = creator.create_advanced_dataset(texts)
    else:
        examples = creator.create_simple_dataset(texts)

    if not examples:
        console.print(f"[yellow]No examples for {spec.name}; skipping[/yellow]")
        return ablation_dir / "train.jsonl"

    from sklearn.model_selection import train_test_split
    train_examples, test_examples = train_test_split(
        examples, train_size=cfg.get("train_test_split", 0.9), random_state=42,
    )
    creator.save_dataset(train_examples, ablation_dir, "train")
    creator.save_dataset(test_examples, ablation_dir, "test")

    with open(ablation_dir / "meta.json", "w") as f:
        json.dump({
            "spec": spec.name,
            "description": spec.description,
            "filter": filt,
            "source_texts": len(texts),
            "train_examples": len(train_examples),
            "test_examples": len(test_examples),
        }, f, indent=2)

    return ablation_dir / "train.jsonl"


def run_ablations(
    base_config: Dict,
    specs: List[AblationSpec],
    source_texts_dir: Path,
    output_root: Path,
    dry_run: bool = False,
) -> List[SweepRun]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_config = base_config.get("dataset", {})

    runs: List[SweepRun] = []
    for spec in specs:
        run_id = spec.name
        run_dir = output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        data_dir = run_dir / "data"

        console.print(f"\n[cyan]=== Ablation: {spec.name} — {spec.description} ===[/cyan]")

        train_file = prepare_ablation_dataset(source_texts_dir, data_dir, spec, dataset_config)
        if not train_file.exists():
            runs.append(SweepRun(run_id=run_id, overrides={"spec": spec.name},
                                 output_dir=str(run_dir), status="skipped_no_data"))
            continue

        run = SweepRun(run_id=run_id, overrides={"spec": spec.name, **spec.training_overrides},
                       output_dir=str(run_dir))
        runs.append(run)

        if dry_run:
            run.status = "dry_run"
            continue

        run_cfg = copy.deepcopy(base_config)
        training_cfg = run_cfg.setdefault("training", {})
        training_cfg.update(spec.training_overrides)
        training_cfg["output_dir"] = str(run_dir / "adapter")

        try:
            from .finetune_qlora import LoRATrainer

            trainer = LoRATrainer(training_cfg)
            trainer.train(
                train_file=str(train_file),
                test_file=str(data_dir / "test.jsonl") if (data_dir / "test.jsonl").exists() else None,
                output_dir=str(run_dir / "adapter"),
            )

            history = getattr(trainer.trainer.state, "log_history", []) if trainer.trainer else []
            train_losses = [h["loss"] for h in history if "loss" in h]
            eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]

            run.train_loss = train_losses[-1] if train_losses else None
            run.eval_loss = eval_losses[-1] if eval_losses else None
            run.status = "ok"

        except Exception as e:
            run.status = "error"
            run.error = repr(e)
            console.print(f"[red]Ablation {run_id} failed: {e}[/red]")

        _save_results(runs, output_root / "ablation_results.json")

    return runs


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--source", type=str, default="data/processed")
    parser.add_argument("--output-root", type=str, default="models/ablations")
    parser.add_argument("--only", type=str, nargs="*",
                        help="Subset of ablation names to run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)

    specs = DEFAULT_ABLATIONS
    if args.only:
        specs = [s for s in specs if s.name in args.only]

    run_ablations(
        base_config=base_config,
        specs=specs,
        source_texts_dir=Path(args.source),
        output_root=Path(args.output_root),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
