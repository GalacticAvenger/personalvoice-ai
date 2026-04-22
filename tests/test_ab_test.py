"""Tests for the blind A/B evaluation harness."""

import json
from pathlib import Path

from src.evaluation.ab_test import _wilson_ci, build_pairs, score


def test_wilson_ci_bounds():
    lo, hi = _wilson_ci(0, 0)
    assert lo == 0.0 and hi == 1.0

    lo, hi = _wilson_ci(50, 100)
    assert 0.4 < lo < 0.5
    assert 0.5 < hi < 0.6


def test_build_pairs_randomizes_sides(tmp_path: Path):
    prompts = [f"prompt_{i}" for i in range(20)]
    gens = [f"gen_{i}" for i in range(20)]
    refs = [f"ref_{i}" for i in range(20)]
    out = tmp_path / "pairs.json"
    pairs = build_pairs(prompts, gens, refs, out, seed=42)

    assert out.exists()
    truth_file = out.with_name(out.stem + "_truth.json")
    assert truth_file.exists()

    model_on_a = sum(1 for p in pairs if p.a_label == "model")
    model_on_b = sum(1 for p in pairs if p.b_label == "model")
    assert model_on_a + model_on_b == len(pairs)
    # Should not all be on one side
    assert 0 < model_on_a < len(pairs)


def test_score_perfect_model(tmp_path: Path, capsys):
    """If every rating picks the model side, win rate should be 100%."""
    prompts = [f"p{i}" for i in range(5)]
    gens = ["generated"] * 5
    refs = ["reference"] * 5
    pairs_file = tmp_path / "pairs.json"
    pairs = build_pairs(prompts, gens, refs, pairs_file, seed=1)

    ratings = []
    for p in pairs:
        model_side = "A" if p.a_label == "model" else "B"
        ratings.append({
            "pair_id": p.pair_id,
            "rater_id": "tester",
            "more_like_user": model_side,
            "more_publishable": model_side,
            "notes": "",
        })

    ratings_file = tmp_path / "ratings.json"
    with open(ratings_file, "w") as f:
        json.dump(ratings, f)

    truth_file = pairs_file.with_name(pairs_file.stem + "_truth.json")
    score(truth_file, ratings_file)

    captured = capsys.readouterr()
    assert "5/5" in captured.out
