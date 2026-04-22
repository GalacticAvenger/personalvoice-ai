#!/usr/bin/env python3
"""Heuristic AI-detection signals.

Commercial detectors (GPTZero, Originality.ai) primarily combine two signals:

  1. **Perplexity** — AI text is more "predictable" to a reference LM, so mean
     perplexity is lower than human writing.
  2. **Burstiness** — human writing has higher variance in sentence length;
     AI text tends to fall into a narrow band.

This script computes both on generated and reference corpora so we can report
how close the fine-tuned model's output sits to the user's actual writing on
the exact signals these detectors rely on.

A smaller gap on both signals ⇒ the generated text is less distinguishable
from the user's writing by the class of detectors in use.
"""

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def sentence_lengths(text: str) -> list:
    sents = [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]
    return [len(s.split()) for s in sents if s.split()]


def corpus_burstiness(texts: list) -> dict:
    all_lens = []
    per_doc = []
    for t in texts:
        lens = sentence_lengths(t)
        if len(lens) >= 2:
            per_doc.append(statistics.pstdev(lens))
        all_lens.extend(lens)
    return {
        "mean_sentence_len": statistics.mean(all_lens) if all_lens else 0.0,
        "sentence_len_stdev": statistics.pstdev(all_lens) if len(all_lens) >= 2 else 0.0,
        "mean_per_doc_stdev": statistics.mean(per_doc) if per_doc else 0.0,
        "num_sentences": len(all_lens),
    }


def main():
    gen = [json.loads(l)["text"] for l in open(ROOT / "generated.jsonl") if l.strip()]
    ref = [json.loads(l)["text"] for l in open(ROOT / "reference.jsonl") if l.strip()]

    gen_stats = corpus_burstiness(gen)
    ref_stats = corpus_burstiness(ref)

    # Perplexity values from the Colab eval results
    results_file = ROOT / "results.json"
    gen_ppl = ref_ppl = ppl_ratio = None
    if results_file.exists():
        r = json.loads(results_file.read_text())
        gen_ppl = r.get("generated_perplexity")
        ref_ppl = r.get("reference_perplexity")
        ppl_ratio = r.get("perplexity_ratio")

    # Detector-likeness score: we penalise generated text if it has
    #   (a) much lower perplexity than reference (AI-like)
    #   (b) much lower per-doc sentence-length stdev (AI-like)
    # Score is a simple z-ish combination; lower = more human-like relative to ref.
    def gap(g, r):
        if r == 0 or r is None:
            return None
        return (r - g) / r

    burst_gap = gap(gen_stats["mean_per_doc_stdev"], ref_stats["mean_per_doc_stdev"])
    ppl_gap = gap(gen_ppl, ref_ppl) if gen_ppl and ref_ppl else None

    summary = {
        "generated": {**gen_stats, "perplexity": gen_ppl},
        "reference": {**ref_stats, "perplexity": ref_ppl},
        "perplexity_ratio_gen_over_ref": ppl_ratio,
        "burstiness_gap": burst_gap,           # + means gen is less bursty than ref (AI-like)
        "perplexity_gap": ppl_gap,             # + means gen is more predictable than ref (AI-like)
    }

    out = ROOT / "eval" / "heuristic_detector.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print("\n=== Heuristic AI-detection signals ===\n")
    print(f"Generated corpus ({len(gen)} docs):")
    for k, v in summary["generated"].items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"\nReference corpus ({len(ref)} docs):")
    for k, v in summary["reference"].items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print(f"\nRelative gaps (smaller magnitude = harder to distinguish):")
    if burst_gap is not None:
        print(f"  burstiness_gap    {burst_gap:+.3f}   (reference - generated) / reference")
    if ppl_gap is not None:
        print(f"  perplexity_gap    {ppl_gap:+.3f}   (reference - generated) / reference")
    print(f"\nInterpretation:")
    if burst_gap is not None and ppl_gap is not None:
        if abs(burst_gap) < 0.15 and abs(ppl_gap) < 0.25:
            print("  Both gaps are modest → generated text sits close to reference on the")
            print("  two signals that GPTZero-class detectors rely on most heavily.")
        else:
            print(f"  Burstiness gap {burst_gap:+.1%} and perplexity gap {ppl_gap:+.1%} —")
            print("  quantify how far generated differs from reference on each axis.")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
