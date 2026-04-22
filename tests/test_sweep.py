"""Tests for hyperparameter sweep scaffolding (no actual training)."""

from src.training.sweep import expand_grid, _format_run_id, SweepRun


def test_expand_grid_cardinality():
    grid = {"a": [1, 2], "b": [3, 4, 5]}
    combos = list(expand_grid(grid))
    assert len(combos) == 6
    assert {"a": 1, "b": 3} in combos


def test_format_run_id_stable():
    id_ = _format_run_id({"learning_rate": 2e-4, "lora_rank": 64, "num_epochs": 2})
    assert "le-2e-4" in id_
    assert "lo-64" in id_
    assert "nu-2" in id_


def test_sweep_run_dataclass_roundtrip():
    run = SweepRun(run_id="x", overrides={"a": 1}, output_dir="/tmp/x")
    assert run.status == "pending"
    assert run.overrides["a"] == 1
