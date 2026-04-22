"""Create instruction-tuning datasets from personal writing samples."""

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
from rich.console import Console
from rich.progress import track
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

console = Console()


# Genre detection heuristics -----------------------------------------------

EMAIL_MARKERS = ("dear ", "hi ", "hello ", "hey ", "to whom it may concern")
EMAIL_SIGNOFFS = ("best,", "best regards", "thanks,", "thank you,", "sincerely,",
                  "cheers,", "regards,", "-- ")
SOCIAL_MARKERS = ("#", "@", "http")
NOTE_MARKERS_SHORT_WORDS = 80  # notes tend to be short
ARTICLE_MARKERS_LONG_WORDS = 350  # longer pieces are essays/articles

INTENT_KEYWORDS = {
    "ask": ["could you", "would you", "please let me know", "can you",
            "do you have", "i was wondering", "any chance", "would it be possible"],
    "thank": ["thank you", "thanks for", "appreciate"],
    "update": ["wanted to update", "just to let you know", "quick update",
               "heads up", "fyi", "status"],
    "followup": ["following up", "circling back", "checking in", "any update",
                 "wanted to follow"],
    "apologize": ["sorry", "apologize", "my apologies"],
    "schedule": ["meet", "meeting", "schedule", "calendar", "available", "zoom", "call"],
    "introduce": ["my name is", "introducing", "introduce myself"],
}

FORMAL_MARKERS = ["therefore", "however", "furthermore", "regards", "sincerely",
                  "hereby", "pursuant", "accordingly"]
CASUAL_MARKERS = ["lol", "haha", "tbh", "btw", "idk", "gonna", "wanna", "lemme",
                  "kinda", "omg", "lmk"]


def detect_genre(text: str) -> str:
    """Heuristically classify a text into a genre label."""
    lower = text.lower()
    word_count = len(text.split())

    if any(m in lower[:300] for m in EMAIL_MARKERS) or any(
        s in lower for s in EMAIL_SIGNOFFS
    ):
        return "email"
    if word_count <= 40 and any(m in text for m in SOCIAL_MARKERS):
        return "social_post"
    if word_count <= NOTE_MARKERS_SHORT_WORDS:
        return "note"
    if word_count >= ARTICLE_MARKERS_LONG_WORDS:
        return "article"
    return "general"


def detect_intent(text: str) -> Optional[str]:
    """Detect the dominant intent in an email-like text."""
    lower = text.lower()
    scores = Counter()
    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                scores[intent] += 1
    if not scores:
        return None
    return scores.most_common(1)[0][0]


def detect_formality(text: str) -> str:
    """Return 'formal', 'casual', or 'neutral'."""
    lower = text.lower()
    formal = sum(lower.count(m) for m in FORMAL_MARKERS)
    casual = sum(lower.count(m) for m in CASUAL_MARKERS)
    if formal > casual and formal >= 1:
        return "formal"
    if casual > formal and casual >= 1:
        return "casual"
    return "neutral"


def extract_topic_keywords(text: str, top_k: int = 3) -> List[str]:
    """Pull the top-k salient nouns/words from a text via TF-IDF-like scoring."""
    words = re.findall(r"[A-Za-z]{4,}", text.lower())
    if not words:
        return []
    stop = {"about", "above", "after", "again", "because", "before", "below",
            "being", "between", "doing", "during", "having", "other",
            "should", "their", "these", "those", "through", "under",
            "until", "while", "would", "could", "there", "where", "which",
            "just", "this", "that", "with", "from", "your", "have", "been",
            "were", "they", "them", "also", "some", "more", "into", "than",
            "when", "what", "only", "very", "like", "going", "really",
            "think", "know", "want", "make", "over", "even"}
    filtered = [w for w in words if w not in stop]
    counts = Counter(filtered)
    return [w for w, _ in counts.most_common(top_k)]


# Dataset construction -----------------------------------------------------


class DatasetCreator:
    """Create Alpaca-style instruction tuning datasets."""

    GENRE_TEMPLATES = {
        "email": [
            "Write an email {audience} about {topic}.",
            "Draft a {formality} email {audience} regarding {topic}.",
            "Compose an email to {audience} to {intent_phrase} about {topic}.",
        ],
        "note": [
            "Write a short note about {topic}.",
            "Jot down a {formality} note on {topic}.",
        ],
        "article": [
            "Write a longer piece about {topic}.",
            "Draft an article-length reflection on {topic}.",
        ],
        "social_post": [
            "Write a social media post about {topic}.",
            "Compose a short post on {topic}.",
        ],
        "general": [
            "Write something about {topic}.",
            "Produce a {formality} piece on {topic}.",
        ],
    }

    INTENT_PHRASES = {
        "ask": "ask",
        "thank": "thank them",
        "update": "give an update",
        "followup": "follow up",
        "apologize": "apologize",
        "schedule": "schedule time",
        "introduce": "introduce myself",
    }

    AUDIENCE_POOL = ["a colleague", "a classmate", "a professor", "a friend",
                     "a teammate", "my manager", "a client", "someone"]

    BASE_INSTRUCTIONS = [
        "Write a response in my exact personal writing style.",
        "Compose text that matches my unique tone and voice.",
        "Generate content using my characteristic writing patterns.",
        "Write this in the way I would naturally express it.",
        "Create text that authentically sounds like me.",
    ]

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.format_type = self.config.get("format", "alpaca")
        self.train_split = self.config.get("train_test_split", 0.9)
        self.max_samples = self.config.get("max_samples", 5000)
        self.synthetic_instructions = self.config.get("synthetic_instructions", False)
        self.rng = random.Random(self.config.get("seed", 42))

    # ---------------------------------------------------------------- basic

    def create_simple_dataset(self, texts: List[str]) -> List[Dict]:
        """Continuation (70%) + first-sentence topic prompts (30%)."""
        examples = []
        for text in track(texts, description="Creating training examples..."):
            words = text.split()
            if len(words) < 30:
                continue

            if self.rng.random() < 0.7:
                split_point = self.rng.randint(len(words) // 4, len(words) // 2)
                prompt_text = " ".join(words[:split_point])
                examples.append({
                    "instruction": self.rng.choice(self.BASE_INSTRUCTIONS),
                    "input": f"Continue this text:\n\n{prompt_text}",
                    "output": text,
                })
            else:
                first_sentence = text.split(".")[0] if "." in text else text[:100]
                examples.append({
                    "instruction": self.rng.choice(self.BASE_INSTRUCTIONS),
                    "input": f"Write about: {first_sentence}",
                    "output": text,
                })

        console.print(f"[green]Created {len(examples)} training examples[/green]")
        return examples

    # ------------------------------------------------------------- advanced

    def _synthesize_prompt(self, text: str) -> str:
        """Build a heuristic context prompt that could have produced this text."""
        genre = detect_genre(text)
        formality = detect_formality(text)
        keywords = extract_topic_keywords(text, top_k=3)
        topic = ", ".join(keywords) if keywords else "this topic"

        template = self.rng.choice(self.GENRE_TEMPLATES[genre])

        audience = self.rng.choice(self.AUDIENCE_POOL) if "{audience}" in template else ""
        intent_phrase = ""
        if genre == "email" and "{intent_phrase}" in template:
            intent = detect_intent(text)
            intent_phrase = self.INTENT_PHRASES.get(intent, "write")

        return template.format(
            audience=audience,
            topic=topic,
            formality=formality,
            intent_phrase=intent_phrase,
        ).strip()

    def create_advanced_dataset(self, texts: List[str]) -> List[Dict]:
        """Synthetic instructions derived from per-text genre/intent heuristics.

        Matches the proposal's spec: "context prompts (topic, intent, audience)
        from metadata heuristics". Each text becomes 1-2 examples with either
        a synthesized context prompt or a continuation task.
        """
        examples = []
        for text in track(texts, description="Synthesizing instructions..."):
            words = text.split()
            if len(words) < 30:
                continue

            # Synthesized context prompt
            synth_prompt = self._synthesize_prompt(text)
            examples.append({
                "instruction": self.rng.choice(self.BASE_INSTRUCTIONS),
                "input": synth_prompt,
                "output": text,
            })

            # Continuation pair for half the samples to reinforce style flow
            if self.rng.random() < 0.5:
                split_point = self.rng.randint(len(words) // 4, len(words) // 2)
                prompt_text = " ".join(words[:split_point])
                examples.append({
                    "instruction": self.rng.choice(self.BASE_INSTRUCTIONS),
                    "input": f"Continue this text:\n\n{prompt_text}",
                    "output": text,
                })

        console.print(f"[green]Created {len(examples)} synthetic-instruction examples[/green]")
        return examples

    # ---------------------------------------------------------- categorize

    def create_style_categorized_dataset(
        self,
        texts: List[str],
        n_clusters: int = 4,
    ) -> Tuple[List[Dict], Dict[int, List[str]]]:
        """Cluster texts by TF-IDF and label each cluster with top terms."""
        if len(texts) < n_clusters:
            console.print("[yellow]Too few texts to cluster; using simple dataset.[/yellow]")
            return self.create_simple_dataset(texts), {}

        vectorizer = TfidfVectorizer(max_features=2000, stop_words="english",
                                     ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(matrix)

        terms = vectorizer.get_feature_names_out()
        cluster_terms: Dict[int, List[str]] = {}
        for cid in range(n_clusters):
            top_idx = kmeans.cluster_centers_[cid].argsort()[::-1][:5]
            cluster_terms[cid] = [terms[i] for i in top_idx]

        examples = []
        for text, label in zip(texts, labels):
            words = text.split()
            if len(words) < 30:
                continue
            label_terms = ", ".join(cluster_terms[label][:3])
            examples.append({
                "instruction": (
                    f"Write in my style on a topic typical of my "
                    f"'{label_terms}' writing."
                ),
                "input": self._synthesize_prompt(text),
                "output": text,
            })

        console.print(
            f"[green]Clustered {len(texts)} texts into {n_clusters} style groups[/green]"
        )
        return examples, cluster_terms

    # ------------------------------------------------------------- saving

    def save_dataset(self, examples: List[Dict], output_dir: Path, name: str = "train"):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{name}.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        console.print(f"[green]✓ Saved {len(examples)} examples to {output_file}[/green]")

        sample_file = output_dir / f"{name}_sample.json"
        with open(sample_file, "w", encoding="utf-8") as f:
            json.dump(examples[:5], f, indent=2, ensure_ascii=False)
        console.print(f"[cyan]Sample saved to {sample_file}[/cyan]")

    def create_full_dataset(self, input_dir: Path, output_dir: Path):
        input_dir = Path(input_dir)
        text_files = list(input_dir.glob("*.txt"))
        console.print(f"[cyan]Loading {len(text_files)} text files...[/cyan]")

        texts = []
        for fp in text_files:
            if "stats" in fp.name:
                continue
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
                if text:
                    texts.append(text)
        console.print(f"[green]Loaded {len(texts)} valid texts[/green]")

        if not texts:
            console.print("[red]Error: No valid texts found![/red]")
            return

        if self.synthetic_instructions:
            examples = self.create_advanced_dataset(texts)
        else:
            examples = self.create_simple_dataset(texts)

        if len(examples) > self.max_samples:
            console.print(f"[yellow]Limiting to {self.max_samples} samples[/yellow]")
            self.rng.shuffle(examples)
            examples = examples[: self.max_samples]

        train_examples: List[Dict] = []
        test_examples: List[Dict] = []
        if self.train_split < 1.0:
            train_examples, test_examples = train_test_split(
                examples, train_size=self.train_split, random_state=42,
            )
            console.print(
                f"[cyan]Split: {len(train_examples)} train, "
                f"{len(test_examples)} test[/cyan]"
            )
            self.save_dataset(train_examples, output_dir, "train")
            self.save_dataset(test_examples, output_dir, "test")
        else:
            train_examples = examples
            self.save_dataset(examples, output_dir, "train")

        info = {
            "total_examples": len(examples),
            "train_examples": len(train_examples),
            "test_examples": len(test_examples),
            "total_texts": len(texts),
            "format": self.format_type,
            "train_split": self.train_split,
            "synthetic_instructions": self.synthetic_instructions,
        }
        with open(Path(output_dir) / "dataset_info.json", "w") as f:
            json.dump(info, f, indent=2)

        console.print(f"[green]✓ Dataset creation complete![/green]")


def main():
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Create instruction-tuning dataset")
    parser.add_argument("--input", type=str, required=True, help="Processed texts dir")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL dir")
    parser.add_argument("--config", type=str, help="Config YAML file")
    parser.add_argument("--synthetic", action="store_true",
                        help="Override: use synthetic instruction generation")
    args = parser.parse_args()

    config: Dict = {}
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f).get("dataset", {})
    if args.synthetic:
        config["synthetic_instructions"] = True

    DatasetCreator(config).create_full_dataset(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
