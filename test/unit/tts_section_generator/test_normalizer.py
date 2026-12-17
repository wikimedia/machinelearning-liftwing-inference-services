"""Tests for the spoken-text cache in normalizer.py (T449499).

The cache must only ever save work: every result it returns is exactly what
clean_spoken_text would return, and no cache problem may fail a request.
"""

import hashlib
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from diskcache import Cache
from tts_generator import normalizer, text
from tts_generator.normalizer import SectionNormalizer, build_section_normalizer
from tts_generator.text import clean_spoken_text

TEXTS = [
    "Earth is the third planet from the Sun. It formed 4.54 billion years ago.",
    "The Dead Sea is 418 m below sea level, according to the 2019 survey.",
    "",  # normalizes to "": an empty result must be cached like any other
    "Kramer vs. Kramer won five Academy Awards in 1980.",
]


@pytest.fixture()
def cache(tmp_path):
    c = Cache(str(tmp_path / "cache"))
    yield c
    c.close()


@pytest.fixture()
def computed(monkeypatch):
    """Records every text the normalizer actually computes."""
    calls = []

    def counting_clean(raw):
        calls.append(raw)
        return clean_spoken_text(raw)

    monkeypatch.setattr(normalizer, "clean_spoken_text", counting_clean)
    return calls


def expected():
    return [clean_spoken_text(t) for t in TEXTS]


def test_without_cache_matches_clean_spoken_text():
    n = SectionNormalizer()

    assert not n.cache_enabled
    assert n.normalize_many(TEXTS) == expected()


def test_hit_is_identical_and_skips_normalizing(cache, computed):
    n = SectionNormalizer(cache)

    first = n.normalize_many(TEXTS)
    assert len(computed) == len(TEXTS)
    second = n.normalize_many(TEXTS)

    assert len(computed) == len(TEXTS)  # nothing recomputed, "" included
    assert first == second == expected()


def test_mixed_hits_and_misses_keep_order(cache, computed):
    n = SectionNormalizer(cache)
    n.normalize_many([TEXTS[1]])

    assert n.normalize_many(TEXTS) == expected()
    assert len(computed) == len(TEXTS)  # TEXTS[1] once, the rest once


def test_single_section_shares_entries_with_many(cache, computed):
    n = SectionNormalizer(cache)
    n.normalize_many(TEXTS)

    assert n.normalize(TEXTS[0]) == expected()[0]
    assert len(computed) == len(TEXTS)


def test_new_normalizer_version_misses(cache, computed, monkeypatch):
    n = SectionNormalizer(cache)
    n.normalize_many(TEXTS)
    monkeypatch.setattr(normalizer, "normalizer_version", lambda: "norm-next")

    assert n.normalize_many(TEXTS) == expected()
    assert len(computed) == 2 * len(TEXTS)


def test_changed_normalization_code_misses(cache, computed, monkeypatch):
    n = SectionNormalizer(cache)
    n.normalize_many(TEXTS)
    monkeypatch.setattr(normalizer, "_CODE_FINGERPRINT", "edited-text-py")

    assert n.normalize_many(TEXTS) == expected()
    assert len(computed) == 2 * len(TEXTS)


def test_fingerprint_is_of_text_py():
    source = Path(text.__file__).read_bytes()

    assert normalizer._CODE_FINGERPRINT == hashlib.sha256(source).hexdigest()[:12]


def test_entry_that_is_not_text_is_recomputed_and_replaced(cache, computed):
    n = SectionNormalizer(cache)
    n.normalize_many(TEXTS)
    for key in list(cache):
        cache.set(key, b"not text")

    assert n.normalize_many(TEXTS) == expected()
    assert len(computed) == 2 * len(TEXTS)
    assert all(isinstance(cache.get(key), str) for key in cache)


class _BrokenCache:
    def get(self, key):
        raise OSError("disk unavailable")

    def set(self, key, value):
        raise OSError("disk unavailable")

    def close(self):
        raise OSError("disk unavailable")


def test_failing_cache_returns_correct_text_and_warns(caplog):
    n = SectionNormalizer(_BrokenCache())

    with caplog.at_level(logging.WARNING, logger=normalizer.__name__):
        assert n.normalize_many(TEXTS) == expected()
        n.close()  # must not raise either

    assert "operation(s) failed" in caplog.text


def test_build_is_off_when_size_is_zero(monkeypatch):
    monkeypatch.setattr(normalizer, "TEXT_CACHE_MB", 0)

    assert not build_section_normalizer().cache_enabled


def test_build_is_on_when_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(normalizer, "TEXT_CACHE_MB", 1)
    monkeypatch.setattr(normalizer, "TEXT_CACHE_DIR", str(tmp_path / "cache"))

    n = build_section_normalizer()
    try:
        assert n.cache_enabled
        assert n.normalize_many(TEXTS) == expected()
    finally:
        n.close()


def test_build_with_unusable_directory_runs_without_cache(
    monkeypatch, tmp_path, caplog
):
    not_a_dir = tmp_path / "a-file"
    not_a_dir.write_text("")
    monkeypatch.setattr(normalizer, "TEXT_CACHE_MB", 1)
    monkeypatch.setattr(normalizer, "TEXT_CACHE_DIR", str(not_a_dir))

    with caplog.at_level(logging.ERROR, logger=normalizer.__name__):
        n = build_section_normalizer()

    assert not n.cache_enabled
    assert n.normalize_many(TEXTS) == expected()
    assert "could not open" in caplog.text


def test_build_without_fingerprint_runs_without_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(normalizer, "TEXT_CACHE_MB", 1)
    monkeypatch.setattr(normalizer, "TEXT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(normalizer, "_CODE_FINGERPRINT", None)

    assert not build_section_normalizer().cache_enabled


_WRITER = """
import sys
from diskcache import Cache
from tts_generator import normalizer
normalizer.normalizer_version = lambda: "norm-test"
normalizer.clean_spoken_text = lambda raw: "from-the-other-process:" + raw
cache = Cache(sys.argv[1])
normalizer.SectionNormalizer(cache).normalize_many(sys.argv[2:])
cache.close()
"""


def test_entries_are_shared_between_processes(tmp_path, monkeypatch, computed):
    cache_dir = str(tmp_path / "cache")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run(
        [sys.executable, "-c", _WRITER, cache_dir, *TEXTS],
        check=True,
        env=env,
        timeout=120,
    )
    monkeypatch.setattr(normalizer, "normalizer_version", lambda: "norm-test")

    with Cache(cache_dir) as shared:
        results = SectionNormalizer(shared).normalize_many(TEXTS)

    assert results == ["from-the-other-process:" + t for t in TEXTS]
    assert computed == []
