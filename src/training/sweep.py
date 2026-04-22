"""Hyperparameter sweep runner for QLoRA fine-tuning.

Covers the sweep grid specified in Aim 3 of the proposal:
  - learning_rate: [5e-5, 1e-4, 1.5e-4, 2e-4]
  - lora_rank:     [16, 32, 64, 128]
  - num_epochs:    [1, 2, 3]

Each run writes its own adapter directory and a results JSON row. Designed to
be invoked on Colab/Azure ML where a single process trains one config, or
iteratively on a local GPU that has capacity for sequential runs.
"""

from __future__ import annotations

import copy
import itertools
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml
from rich.console import Console
from rich.table import Table

console = Console()


DEFAULT_GRID: Dict[str, List] = {
    "learning_rate": [5e-5, 1e-4, 1.5e-4, 2e-4],
    "lora_rank": [16, 32, 64, 128],
    "num_epochs": [1, 2, 3],
}


@dataclass
class SweepRun:
    run_id: str
    overrides: Dict
    output_dir: str
    status: str = "pending"
    train_loss: Optional[float] = None
    eval_loss: Optional[float] = None
    runtime_seconds: Optional[float] = None
    error: Optional[str] = None


def expand_grid(grid: Dict[str, List]) -> Iterable[Dict]:
    keys = list(grid.keys())
    for combo in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, combo))


def _format_run_id(overrides: Dict) -> str:
    parts = []
    for k, v in overrides.items():
        if isinstance(v, float):
            parts.append(f"{k[:2]}-{v:.0e}".replace("e-0", "e-"))
        else:
            parts.append(f"{k[:2]}-{v}")
    return "_".join(parts)


def run_sweep(
    base_config: Dict,
    grid: Dict[str, List],
    output_root: Path,
    train_file: str,
    test_file: Optional[str] = None,
    dry_run: bool = False,
) -> List[SweepRun]:
    """Run all configs sequentially. Returns the list of SweepRun records."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    runs: List[SweepRun] = []
    for overrides in expand_grid(grid):
        run_id = _format_run_id(overrides)
        run_dir = output_root / run_id
        run = SweepRun(run_id=run_id, overrides=overrides, output_dir=str(run_dir))
        runs.append(run)

        console.print(f"\n[cyan]=== Sweep run: {run_id} ===[/cyan]")
        console.print(f"[dim]Overrides: {overrides}[/dim]")

        if dry_run:
            run.status = "dry_run"
            continue

        run_cfg = copy.deepcopy(base_config)
        training_cfg = run_cfg.setdefault("training", {})
        training_cfg.update(overrides)
        training_cfg["output_dir"] = str(run_dir)

        start = time.time()
        try:
            from .finetune_qlora import LoRATrainer

            trainer = LoRATrainer(training_cfg)
            trainer.train(train_file=train_file, test_file=test_file,
                          output_dir=str(run_dir))

            history = getattr(trainer.trainer.state, "log_history", []) if trainer.trainer else []
            train_losses = [h["loss"] for h in history if "loss" in h]
            eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]

            run.train_loss = train_losses[-1] if train_losses else None
            run.eval_loss = eval_losses[-1] if eval_losses else None
            run.status = "ok"

        except Exception as e:
            run.status = "error"
            run.error = repr(e)
            console.print(f"[red]Run {run_id} failed: {e}[/red]")

        run.runtime_seconds = time.time() - start
        _save_results(runs, output_root / "sweep_results.json")

    return runs


def _save_results(runs: List[SweepRun], path: Path):
    with open(path, "w") as f:
        json.dump([asdict(r) for r in runs], f, indent=2)


def summarize(runs: List[SweepRun]):
    table = Table(title="Hyperparameter Sweep Results")
    table.add_column("run_id", style="cyan")
    table.add_column("lr")
    table.add_column("rank")
    table.add_column("epochs")
    table.add_column("train_loss", style="yellow")
    table.add_column("eval_loss", style="green")
    table.add_column("runtime_s")
    table.add_column("status")

    for r in sorted(runs, key=lambda x: (x.eval_loss is None, x.eval_loss or 1e9)):
        o = r.overrides
        table.add_row(
            r.run_id,
            f"{o.get('learning_rate', '')}",
            f"{o.get('lora_rank', '')}",
            f"{o.get('num_epochs', '')}",
            f"{r.train_loss:.4f}" if r.train_loss is not None else "-",
            f"{r.eval_loss:.4f}" if r.eval_loss is not None else "-",
            f"{r.runtime_seconds:.0f}" if r.runtime_seconds else "-",
            r.status,
        )
    console.print(table)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="QLoRA hyperparameter sweep")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--grid", type=str, help="YAML file overriding DEFAULT_GRID")
    parser.add_argument("--train", type=str, default="data/datasets/train.jsonl")
    parser.add_argument("--test", type=str, default="data/datasets/test.jsonl")
    parser.add_argument("--output-root", type=str, default="models/sweeps")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the grid without running anything")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)

    grid = DEFAULT_GRID
    if args.grid:
        with open(args.grid, "r") as f:
            grid = yaml.safe_load(f)

    test_file = args.test if Path(args.test).exists() else None
    runs = run_sweep(
        base_config=base_config,
        grid=grid,
        output_root=Path(args.output_root),
        train_file=args.train,
        test_file=test_file,
        dry_run=args.dry_run,
    )
    summarize(runs)


if __name__ == "__main__":
    main()
