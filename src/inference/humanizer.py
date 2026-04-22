"""Optional post-processing to vary style burstiness and sentence openings.

This is a style-naturalness pass, not a detection-evasion tool. The aim is to
reduce the uniform rhythm an LLM sometimes produces (all sentences ~20 words,
all starting with a subject) so that the output better matches the natural
variance of the user's own writing.
"""

from __future__ import annotations

import random
import re
import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional


SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")

# Mild transitional openers that a human writer might use. These are added
# sparingly (never to majority of sentences) and never stacked.
VARIED_OPENERS = [
    "Honestly, ",
    "That said, ",
    "Still, ",
    "For what it's worth, ",
    "Admittedly, ",
]

# Simple filler words that can be deleted without changing meaning when they
# cluster together (pure stylistic tightening).
REDUNDANT_FILLERS = [" very ", " really ", " quite ", " rather "]


@dataclass
class HumanizerConfig:
    vary_sentence_starters: bool = True
    adjust_burstiness: bool = True
    opener_probability: float = 0.05      # ≤ 5% of sentences gain an opener
    merge_short_sentences: bool = True    # combine adjacent very-short sentences
    strip_redundant_fillers: bool = True
    target_burstiness_std: Optional[float] = None  # If set, target sentence-len stdev
    seed: Optional[int] = None

    @classmethod
    def from_dict(cls, cfg: Dict) -> "HumanizerConfig":
        if not cfg:
            return cls()
        return cls(
            vary_sentence_starters="vary_sentence_starters" in cfg.get("methods", []),
            adjust_burstiness="adjust_burstiness" in cfg.get("methods", []),
            merge_short_sentences=cfg.get("merge_short_sentences", True),
            strip_redundant_fillers=cfg.get("strip_redundant_fillers", True),
            opener_probability=cfg.get("opener_probability", 0.05),
            target_burstiness_std=cfg.get("target_burstiness_std"),
            seed=cfg.get("seed"),
        )


class Humanizer:
    """Apply light post-processing to a generated text."""

    def __init__(self, config: Optional[HumanizerConfig] = None):
        self.config = config or HumanizerConfig()
        self.rng = random.Random(self.config.seed)

    def process(self, text: str) -> str:
        if not text or not text.strip():
            return text

        sentences = self._split_sentences(text)

        if self.config.strip_redundant_fillers:
            sentences = [self._strip_fillers(s) for s in sentences]

        if self.config.merge_short_sentences:
            sentences = self._merge_short(sentences)

        if self.config.adjust_burstiness:
            sentences = self._adjust_burstiness(sentences)

        if self.config.vary_sentence_starters:
            sentences = self._vary_starters(sentences)

        return " ".join(sentences).strip()

    # ------------------------------------------------------------ internals

    def _split_sentences(self, text: str) -> List[str]:
        parts = SENTENCE_END.split(text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _strip_fillers(self, sentence: str) -> str:
        """Collapse repeated fillers (e.g. 'very very good' → 'very good')."""
        result = sentence
        for filler in REDUNDANT_FILLERS:
            pattern = re.escape(filler.strip()) + r"(?:\s+" + re.escape(filler.strip()) + r")+"
            result = re.sub(pattern, filler.strip(), result)
        return result

    def _merge_short(self, sentences: List[str], min_len: int = 4) -> List[str]:
        """Merge a short sentence into the previous one using a comma."""
        if len(sentences) < 2:
            return sentences
        merged = [sentences[0]]
        for s in sentences[1:]:
            if len(s.split()) <= min_len and merged and not merged[-1].endswith(("!", "?")):
                prev = merged[-1].rstrip(".")
                merged[-1] = f"{prev}, {s[0].lower() + s[1:]}"
            else:
                merged.append(s)
        return merged

    def _adjust_burstiness(self, sentences: List[str]) -> List[str]:
        """If sentence-length variance is very low, break the longest in half."""
        if len(sentences) < 4:
            return sentences

        lengths = [len(s.split()) for s in sentences]
        stdev = statistics.pstdev(lengths)
        target = self.config.target_burstiness_std or 8.0
        if stdev >= target:
            return sentences

        # Find the longest sentence and split it at a comma/conjunction near midpoint
        longest_idx = max(range(len(sentences)), key=lambda i: lengths[i])
        longest = sentences[longest_idx]
        words = longest.split()
        if len(words) < 14:
            return sentences

        mid = len(words) // 2
        split_points = [i for i, w in enumerate(words)
                        if w.endswith(",") and abs(i - mid) <= 3]
        if not split_points:
            return sentences

        sp = split_points[0]
        first = " ".join(words[: sp + 1]).rstrip(",") + "."
        second_words = words[sp + 1:]
        if not second_words:
            return sentences
        second = second_words[0][0].upper() + second_words[0][1:] + " " + " ".join(second_words[1:])
        second = second.strip()
        if not second.endswith((".", "!", "?")):
            second += "."

        return sentences[:longest_idx] + [first, second] + sentences[longest_idx + 1:]

    def _vary_starters(self, sentences: List[str]) -> List[str]:
        """Add a mild transitional opener to a small fraction of sentences."""
        if len(sentences) < 3:
            return sentences

        # Guard: never add an opener to first sentence, and never stack.
        result = list(sentences)
        used_opener_prev = False
        for i in range(1, len(result)):
            if used_opener_prev:
                used_opener_prev = False
                continue
            if self.rng.random() < self.config.opener_probability:
                opener = self.rng.choice(VARIED_OPENERS)
                # Lowercase first letter of original sentence
                original = result[i]
                if original and original[0].isupper():
                    original = original[0].lower() + original[1:]
                result[i] = opener + original
                used_opener_prev = True
        return result


def main():
    """CLI: pipe generated text through the humanizer."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Post-process generated text")
    parser.add_argument("--input", type=str, help="Input file (default: stdin)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    text = open(args.input).read() if args.input else sys.stdin.read()
    humanizer = Humanizer(HumanizerConfig(seed=args.seed))
    print(humanizer.process(text))


if __name__ == "__main__":
    main()
