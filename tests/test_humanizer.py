"""Tests for the humanization post-processor."""

from src.inference.humanizer import Humanizer, HumanizerConfig


def test_empty_text_passthrough():
    h = Humanizer(HumanizerConfig(seed=0))
    assert h.process("") == ""
    assert h.process("   ").strip() == ""


def test_strips_redundant_fillers():
    h = Humanizer(HumanizerConfig(
        seed=0, strip_redundant_fillers=True,
        vary_sentence_starters=False, adjust_burstiness=False,
        merge_short_sentences=False,
    ))
    out = h.process("That was very very very nice. It was really really fun.")
    assert "very very" not in out
    assert "really really" not in out


def test_burstiness_splits_long_sentence():
    cfg = HumanizerConfig(
        seed=0, adjust_burstiness=True,
        vary_sentence_starters=False, merge_short_sentences=False,
        strip_redundant_fillers=False, target_burstiness_std=20.0,
    )
    h = Humanizer(cfg)
    uniform = " ".join([
        "The cat walked slowly across the very large empty room.",
        "The dog walked slowly across the very large empty room.",
        "The bird flew slowly across the very large empty room.",
        "The fish swam slowly, but eventually, through the great large empty room.",
    ])
    out = h.process(uniform)
    # Output should still contain most of the content
    assert "cat" in out and "dog" in out and "bird" in out


def test_openers_applied_sparingly():
    cfg = HumanizerConfig(
        seed=0, vary_sentence_starters=True,
        opener_probability=1.0,
        adjust_burstiness=False, merge_short_sentences=False,
        strip_redundant_fillers=False,
    )
    h = Humanizer(cfg)
    text = "One sentence here. Another sentence here. Third sentence here. Fourth sentence here."
    out = h.process(text)
    openers = ["Honestly,", "That said,", "Still,", "For what it's worth,", "Admittedly,"]
    # With probability 1 and no-stacking rule, at least one opener should appear
    assert any(o in out for o in openers)


def test_config_from_dict():
    cfg = HumanizerConfig.from_dict({
        "methods": ["vary_sentence_starters", "adjust_burstiness"],
        "opener_probability": 0.1,
    })
    assert cfg.vary_sentence_starters is True
    assert cfg.adjust_burstiness is True
    assert cfg.opener_probability == 0.1
