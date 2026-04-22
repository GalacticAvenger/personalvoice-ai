"""Blind A/B test harness for human evaluation of style match.

Implements Aim 4's qualitative evaluation protocol:
  - Present raters with pairs: (A) generated, (B) real user text
    (or two model variants)
  - Tasks: "Which sounds more like the user?" and
           "Which is more publishable without edits?"
  - Report win-rate with 95% Wilson confidence interval.

Two modes:
  * `build` — generate a blinded pair JSON from a model + reference corpus.
  * `score` — ingest a filled-out ratings JSON and print the summary.

A CLI rater interface is included for running a terminal-based blind review.
"""

from __future__ import annotations

import json
import math
import random
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class Pair:
    pair_id: str
    prompt: str
    text_a: str
    text_b: str
    # Ground truth mapping: which of A/B is "model" vs which is "reference"
    a_label: str  # "model" | "reference" | model variant name
    b_label: str


@dataclass
class Rating:
    pair_id: str
    rater_id: str
    more_like_user: str   # "A" | "B" | "tie"
    more_publishable: str
    notes: str = ""


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson CI for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def build_pairs(
    prompts: List[str],
    model_outputs: List[str],
    reference_texts: List[str],
    output_file: Path,
    seed: int = 42,
) -> List[Pair]:
    """Create a blinded pairs file. A/B assignment is randomized per pair.

    Each row pairs one model output with one reference text. Ratings will be
    joined back to the ground-truth a_label/b_label to compute win-rate.
    """
    assert len(model_outputs) == len(reference_texts) == len(prompts), \
        "prompts, model_outputs, reference_texts must be equal length"

    rng = random.Random(seed)
    pairs: List[Pair] = []
    for prompt, gen, ref in zip(prompts, model_outputs, reference_texts):
        pair_id = uuid.uuid4().hex[:8]
        if rng.random() < 0.5:
            pair = Pair(pair_id, prompt, gen, ref, "model", "reference")
        else:
            pair = Pair(pair_id, prompt, ref, gen, "reference", "model")
        pairs.append(pair)

    # Save: the rater-facing version hides labels; the truth file keeps them.
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file.with_name(output_file.stem + "_truth.json"), "w") as f:
        json.dump([asdict(p) for p in pairs], f, indent=2, ensure_ascii=False)

    rater_view = [
        {"pair_id": p.pair_id, "prompt": p.prompt, "text_a": p.text_a, "text_b": p.text_b}
        for p in pairs
    ]
    with open(output_file, "w") as f:
        json.dump(rater_view, f, indent=2, ensure_ascii=False)

    console.print(f"[green]✓ Built {len(pairs)} pairs → {output_file}[/green]")
    console.print(f"[dim]Truth file (do not share): {output_file.stem}_truth.json[/dim]")
    return pairs


def cli_rate(pairs_file: Path, output_file: Path, rater_id: str):
    """Terminal UI for a single rater to score all pairs."""
    with open(pairs_file) as f:
        pairs = json.load(f)

    ratings: List[Rating] = []
    console.print(f"\n[bold]Blind rating — rater={rater_id} — {len(pairs)} pairs[/bold]\n")
    for i, p in enumerate(pairs, 1):
        console.print(f"\n[cyan]Pair {i}/{len(pairs)} (id={p['pair_id']})[/cyan]")
        console.print(f"[dim]Prompt:[/dim] {p['prompt']}\n")
        console.print(f"[yellow]A:[/yellow]\n{p['text_a']}\n")
        console.print(f"[yellow]B:[/yellow]\n{p['text_b']}\n")

        like = input("Which sounds more like the user? [A/B/tie]: ").strip().lower()
        pub = input("Which is more publishable without edits? [A/B/tie]: ").strip().lower()
        notes = input("Notes (optional): ").strip()

        def _norm(x): return {"a": "A", "b": "B"}.get(x, "tie")
        ratings.append(Rating(
            pair_id=p["pair_id"],
            rater_id=rater_id,
            more_like_user=_norm(like),
            more_publishable=_norm(pub),
            notes=notes,
        ))

    output_file = Path(output_file)
    existing: List[Dict] = []
    if output_file.exists():
        with open(output_file) as f:
            existing = json.load(f)
    existing.extend(asdict(r) for r in ratings)
    with open(output_file, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    console.print(f"\n[green]✓ Saved {len(ratings)} ratings → {output_file}[/green]")


def score(pairs_truth_file: Path, ratings_file: Path):
    """Aggregate ratings vs. truth and print win-rate with CI."""
    with open(pairs_truth_file) as f:
        truth = {p["pair_id"]: p for p in json.load(f)}
    with open(ratings_file) as f:
        ratings = json.load(f)

    like_wins_model = 0
    pub_wins_model = 0
    counted = 0
    for r in ratings:
        t = truth.get(r["pair_id"])
        if not t:
            continue
        counted += 1

        # Which side hosts the model output?
        model_side = "A" if t["a_label"] == "model" else "B"

        if r["more_like_user"] == model_side:
            like_wins_model += 1
        if r["more_publishable"] == model_side:
            pub_wins_model += 1

    if counted == 0:
        console.print("[red]No ratings matched the truth file.[/red]")
        return

    lo_l, hi_l = _wilson_ci(like_wins_model, counted)
    lo_p, hi_p = _wilson_ci(pub_wins_model, counted)

    table = Table(title="Blind A/B Summary")
    table.add_column("Question", style="cyan")
    table.add_column("Model-side wins")
    table.add_column("Rate")
    table.add_column("95% Wilson CI")

    table.add_row(
        "More like the user",
        f"{like_wins_model}/{counted}",
        f"{like_wins_model / counted:.1%}",
        f"[{lo_l:.1%}, {hi_l:.1%}]",
    )
    table.add_row(
        "More publishable",
        f"{pub_wins_model}/{counted}",
        f"{pub_wins_model / counted:.1%}",
        f"[{lo_p:.1%}, {hi_p:.1%}]",
    )
    console.print(table)

    target = 0.60
    verdict = ("[green]✓ Meets[/green]" if lo_l >= target
               else "[yellow]Below[/yellow]")
    console.print(f"\nTarget: >60% lower-bound on 'more like the user'. {verdict}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Blind A/B test harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build a pairs file from generated + reference texts")
    b.add_argument("--prompts", required=True, help="JSONL with 'prompt' key per line")
    b.add_argument("--generated", required=True, help="JSONL with 'text' key per line")
    b.add_argument("--reference", required=True, help="JSONL with 'text' key per line")
    b.add_argument("--output", required=True, help="Output pairs file (.json)")

    r = sub.add_parser("rate", help="Terminal UI for blind rating")
    r.add_argument("--pairs", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--rater-id", required=True)

    s = sub.add_parser("score", help="Compute win-rate with Wilson CI")
    s.add_argument("--truth", required=True, help="*_truth.json")
    s.add_argument("--ratings", required=True)

    args = parser.parse_args()

    if args.cmd == "build":
        def _load_field(path, field):
            with open(path) as f:
                return [json.loads(l)[field] for l in f if l.strip()]
        prompts = _load_field(args.prompts, "prompt")
        gen = _load_field(args.generated, "text")
        ref = _load_field(args.reference, "text")
        build_pairs(prompts, gen, ref, Path(args.output))
    elif args.cmd == "rate":
        cli_rate(Path(args.pairs), Path(args.output), args.rater_id)
    elif args.cmd == "score":
        score(Path(args.truth), Path(args.ratings))


if __name__ == "__main__":
    main()
