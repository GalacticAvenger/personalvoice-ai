#!/usr/bin/env python3
"""Run evaluation metrics on the user's actual train vs test samples.

This is a zero-GPU sanity check that exercises metrics.py on real data:
  - reference  = first N outputs from data/datasets/test.jsonl
  - generated  = first N outputs from data/datasets/train.jsonl (also the user's
                 writing, so style_similarity should be high, while ROUGE will
                 be low because different samples)

It validates that the full metric suite runs on actual multi-paragraph user
text and produces the expected shape of results.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import StyleEvaluator


def load_outputs(path: Path, n: int):
    with open(path) as f:
        return [json.loads(l)["output"] for l in f if l.strip()][:n]


def main():
    n = 15  # cap — BERTScore + perplexity on large Roberta is slow on CPU
    train = ROOT / "data" / "datasets" / "train.jsonl"
    test  = ROOT / "data" / "datasets" / "test.jsonl"

    if not train.exists() or not test.exists():
        print("Error: run data pipeline first (run_pipeline.sh)", file=sys.stderr)
        return 1

    generated = load_outputs(train, n)
    reference = load_outputs(test, n)

    print(f"Evaluating {len(generated)} 'generated' (train samples) vs "
          f"{len(reference)} 'reference' (test samples) — both from the user.")

    evaluator = StyleEvaluator()

    # Truncate very long samples so CPU BERTScore remains feasible.
    def trim(text, max_words=80):
        words = text.split()
        return " ".join(words[:max_words])

    generated = [trim(t) for t in generated]
    reference = [trim(t) for t in reference]

    results = {}

    bs = evaluator.compute_bertscore(generated, reference)
    results.update({f"bertscore_{k}": v for k, v in bs.items()})

    rouges = [evaluator.compute_rouge(g, r) for g, r in zip(generated, reference)]
    for k in ("rouge1", "rouge2", "rougeL"):
        results[k] = sum(x[k] for x in rouges) / len(rouges)

    results["style_similarity"] = float(
        evaluator.compute_style_similarity(generated, reference)
    )

    out_file = ROOT / "eval" / "real_data_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Metrics on real user data (train vs test) ===")
    for k, v in results.items():
        print(f"  {k:25s} {v:.4f}")
    print(f"\nResults saved to {out_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
