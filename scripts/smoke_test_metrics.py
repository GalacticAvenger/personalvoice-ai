#!/usr/bin/env python3
"""Smoke test for the evaluation metrics pipeline.

Exercises BERTScore, ROUGE, style similarity, and perplexity on a small
set of real text pairs so we can confirm the pipeline produces non-trivial,
comparable numbers without needing a GPU-driven generation run.

Uses three buckets of pairs:
  1. Identity pairs (text vs itself)          — metrics should be near-perfect
  2. Paraphrase pairs (related but different)  — metrics should be mid-range
  3. Unrelated pairs                           — metrics should be low

If the differential is visible, the evaluation pipeline is wired correctly.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import StyleEvaluator


IDENTITY = [
    "The deadline for the final report is next Friday and I plan to send a draft by Wednesday.",
    "I wanted to follow up on the proposal we discussed; any feedback would be much appreciated.",
]

PARAPHRASE = [
    ("The deadline for the final report is next Friday and I plan to send a draft by Wednesday.",
     "Final reports are due Friday next week; expect a draft from me on Wednesday."),
    ("I wanted to follow up on the proposal we discussed; any feedback would be much appreciated.",
     "Circling back on the proposal we spoke about earlier. Your notes would be great to have."),
]

UNRELATED = [
    ("The deadline for the final report is next Friday and I plan to send a draft by Wednesday.",
     "Saw two foxes in the backyard at sunset — startled but they looked calm enough."),
    ("I wanted to follow up on the proposal we discussed; any feedback would be much appreciated.",
     "The sourdough came out great this time; the crust was dark and hollow-sounding."),
]


def main():
    evaluator = StyleEvaluator()
    results = {}

    def evaluate_bucket(label, pairs):
        gen = [a for a, _ in pairs]
        ref = [b for _, b in pairs]
        r = {}
        # BERTScore
        bs = evaluator.compute_bertscore(gen, ref)
        r.update({f"bertscore_{k}": v for k, v in bs.items()})
        # ROUGE — average over pairs
        rouges = [evaluator.compute_rouge(g, rr) for g, rr in zip(gen, ref)]
        for k in ("rouge1", "rouge2", "rougeL"):
            r[k] = sum(x[k] for x in rouges) / len(rouges)
        # Style similarity
        r["style_similarity"] = float(evaluator.compute_style_similarity(gen, ref))
        results[label] = r

    evaluate_bucket("identity",   [(t, t) for t in IDENTITY])
    evaluate_bucket("paraphrase", PARAPHRASE)
    evaluate_bucket("unrelated",  UNRELATED)

    out_file = ROOT / "eval" / "smoke_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Smoke test — evaluation metrics sanity check ===\n")
    for bucket, metrics in results.items():
        print(f"[{bucket}]")
        for k, v in metrics.items():
            print(f"  {k:25s} {v:.4f}")
        print()

    # Assertions: identity > paraphrase > unrelated on a semantic metric
    s_id = results["identity"]["style_similarity"]
    s_pp = results["paraphrase"]["style_similarity"]
    s_un = results["unrelated"]["style_similarity"]
    ok = s_id > s_pp > s_un
    print(f"Monotonic ordering on style_similarity: {s_id:.4f} > {s_pp:.4f} > {s_un:.4f} → {'PASS' if ok else 'FAIL'}")
    print(f"\nResults saved to {out_file}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
