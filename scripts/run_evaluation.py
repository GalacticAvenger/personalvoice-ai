#!/usr/bin/env python3
"""End-to-end evaluation runner.

Loads the trained adapter, generates a response for each example in
data/datasets/test.jsonl, writes generated.jsonl + reference.jsonl, and runs
the metric suite (BERTScore, ROUGE, style similarity, perplexity).

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --n 30 --output eval/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console

console = Console()


def generate_outputs(config: dict, test_file: Path, output_file: Path,
                     reference_file: Path, n: int):
    """Load model, generate for first N test examples, save generations."""
    from src.inference.generator import generator_from_config

    console.print(f"[cyan]Loading model from config...[/cyan]")
    gen = generator_from_config(config)

    with open(test_file) as f:
        test_examples = [json.loads(line) for line in f if line.strip()][:n]

    inference_cfg = config.get("inference", {})
    gen_config = {
        "temperature": inference_cfg.get("temperature", 0.9),
        "top_p": inference_cfg.get("top_p", 0.95),
        "top_k": inference_cfg.get("top_k", 50),
        "max_new_tokens": min(inference_cfg.get("max_new_tokens", 512), 512),
        "repetition_penalty": inference_cfg.get("repetition_penalty", 1.1),
    }

    console.print(f"[cyan]Generating {len(test_examples)} responses (max_new_tokens={gen_config['max_new_tokens']})...[/cyan]")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    import time
    with open(output_file, "w", buffering=1) as gen_f, open(reference_file, "w", buffering=1) as ref_f:
        for i, ex in enumerate(test_examples, 1):
            start = time.time()
            print(f"  {i}/{len(test_examples)}: generating...", flush=True)
            prompt_input = ex.get("input") or ex.get("instruction", "")
            try:
                text = gen.generate_from_input(prompt_input, gen_config)
            except Exception as e:
                print(f"  Generation failed on {i}: {e}", flush=True)
                text = ""
            print(f"  {i}/{len(test_examples)}: done in {time.time() - start:.1f}s ({len(text.split())} words)",
                  flush=True)
            gen_f.write(json.dumps({
                "prompt": prompt_input,
                "text": text,
                "instruction": ex.get("instruction", ""),
            }) + "\n")
            gen_f.flush()
            ref_f.write(json.dumps({
                "prompt": prompt_input,
                "text": ex.get("output", ""),
            }) + "\n")
            ref_f.flush()

    console.print(f"[green]✓ Wrote generations → {output_file}[/green]")
    console.print(f"[green]✓ Wrote references → {reference_file}[/green]")


def score(output_file: Path, reference_file: Path, results_file: Path):
    """Run the full StyleEvaluator and save results."""
    from src.evaluation.metrics import StyleEvaluator

    with open(output_file) as f:
        generated = [json.loads(line)["text"] for line in f if line.strip()]
    with open(reference_file) as f:
        reference = [json.loads(line)["text"] for line in f if line.strip()]

    # Only score rows where we have both sides and nonempty generation
    pairs = [(g, r) for g, r in zip(generated, reference) if g and r]
    if not pairs:
        console.print("[red]No usable generations to score.[/red]")
        return
    generated_ok, reference_ok = zip(*pairs)
    console.print(f"[cyan]Scoring {len(generated_ok)} pairs...[/cyan]")

    evaluator = StyleEvaluator()
    results = evaluator.evaluate_batch(list(generated_ok), list(reference_ok))

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"[green]✓ Results saved to {results_file}[/green]")


def main():
    parser = argparse.ArgumentParser(description="End-to-end evaluation runner")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--test", default="data/datasets/test.jsonl")
    parser.add_argument("--output-dir", default="eval/")
    parser.add_argument("--n", type=int, default=20,
                        help="Number of test examples to evaluate")
    parser.add_argument("--skip-generation", action="store_true",
                        help="Skip generation and re-score existing files")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    gen_file = output_dir / "generated.jsonl"
    ref_file = output_dir / "reference.jsonl"
    results_file = output_dir / "results.json"

    if not args.skip_generation:
        generate_outputs(config, Path(args.test), gen_file, ref_file, args.n)

    score(gen_file, ref_file, results_file)


if __name__ == "__main__":
    main()
