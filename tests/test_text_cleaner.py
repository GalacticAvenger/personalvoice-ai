"""Tests for the text cleaning pipeline."""

from src.preprocessing.text_cleaner import TextCleaner


def test_removes_email_headers():
    cleaner = TextCleaner({"anonymize_pii": False})
    raw = (
        "From: alice@example.com\n"
        "To: bob@example.com\n"
        "Subject: Hello\n"
        "Date: Monday\n"
        "\n"
        "Actual body paragraph that contains meaningful content."
    )
    cleaned = cleaner.clean_text(raw)
    assert "From:" not in cleaned
    assert "Subject:" not in cleaned
    assert "Actual body paragraph" in cleaned


def test_removes_signatures():
    cleaner = TextCleaner({"anonymize_pii": False})
    raw = "This is my note.\n\nBest regards,\nJohn Doe"
    cleaned = cleaner.clean_text(raw)
    assert "Best regards" not in cleaned
    assert "John Doe" not in cleaned
    assert "This is my note." in cleaned


def test_strips_urls():
    cleaner = TextCleaner({"anonymize_pii": False})
    text = "Check out https://example.com/path for details."
    cleaned = cleaner.clean_text(text)
    assert "example.com" not in cleaned


def test_filter_by_length_drops_short():
    cleaner = TextCleaner({"min_text_length": 10, "max_text_length": 1000})
    texts = ["short", "one two three four five six seven eight nine ten eleven"]
    kept = cleaner.filter_by_length(texts)
    assert len(kept) == 1


def test_deduplicate_removes_exact_duplicate():
    cleaner = TextCleaner({"deduplicate_threshold": 0.9})
    a = "The quick brown fox jumps over the lazy dog." * 5
    # Near-duplicate with trivial change
    b = a + " extra"
    c = "Completely different sentence about machine learning and neural networks." * 5
    unique = cleaner.deduplicate([a, b, c])
    assert len(unique) == 2
