"""Tests for dataset construction."""

import json
from pathlib import Path

from src.preprocessing.dataset_creator import (
    DatasetCreator,
    detect_genre,
    detect_intent,
    detect_formality,
    extract_topic_keywords,
)


SAMPLE_EMAIL = (
    "Hi Professor Smith,\n\n"
    "I wanted to follow up on our conversation from Tuesday. "
    "I have been working on the proposal and I think it is ready for review. "
    "Could you please take a look when you have a moment? Any feedback would be appreciated.\n\n"
    "Thanks,\n"
)

SAMPLE_ARTICLE = " ".join([
    "Machine learning has transformed the research landscape in ways that were",
    "unimaginable a decade ago. The confluence of data availability, compute",
    "power, and algorithmic progress created an environment where models can",
    "learn representations that generalize across domains. This essay examines",
    "three trends that I believe will define the next decade of research.",
] * 8)

SAMPLE_NOTE = "Quick reminder: pick up groceries and call the electrician tomorrow morning."


def test_detect_genre_email():
    assert detect_genre(SAMPLE_EMAIL) == "email"


def test_detect_genre_article():
    assert detect_genre(SAMPLE_ARTICLE) == "article"


def test_detect_genre_note():
    assert detect_genre(SAMPLE_NOTE) == "note"


def test_detect_intent_returns_valid_label():
    # The sample has both "follow up" and "could you" cues — either is correct.
    assert detect_intent(SAMPLE_EMAIL) in {"followup", "ask"}


def test_detect_intent_thank():
    text = "Thank you so much for your help last week, I really appreciate it."
    assert detect_intent(text) == "thank"


def test_detect_intent_none_on_empty():
    assert detect_intent("") is None


def test_detect_formality_on_casual():
    text = "lol that was wild, tbh i didn't think we'd finish in time."
    assert detect_formality(text) == "casual"


def test_extract_topic_keywords():
    kws = extract_topic_keywords(SAMPLE_ARTICLE, top_k=3)
    assert isinstance(kws, list)
    assert len(kws) <= 3


def test_create_simple_dataset_yields_examples():
    texts = [SAMPLE_ARTICLE, SAMPLE_EMAIL * 3]
    examples = DatasetCreator({"seed": 0}).create_simple_dataset(texts)
    assert examples, "Expected at least one example"
    for e in examples:
        assert {"instruction", "input", "output"} <= e.keys()


def test_advanced_dataset_uses_heuristics():
    texts = [SAMPLE_ARTICLE, SAMPLE_EMAIL * 3]
    examples = DatasetCreator({"seed": 0}).create_advanced_dataset(texts)
    assert examples
    # At least one example should reference an email-style audience
    joined = " ".join(e["input"] for e in examples)
    assert any(audience in joined for audience in
               ["colleague", "friend", "professor", "client", "manager", "classmate",
                "teammate", "someone"])


def test_save_and_load_roundtrip(tmp_path: Path):
    creator = DatasetCreator({"seed": 0})
    examples = creator.create_simple_dataset([SAMPLE_ARTICLE, SAMPLE_ARTICLE])
    creator.save_dataset(examples, tmp_path, "train")

    file = tmp_path / "train.jsonl"
    assert file.exists()
    lines = file.read_text().splitlines()
    assert len(lines) == len(examples)
    loaded = [json.loads(l) for l in lines]
    assert loaded == examples
