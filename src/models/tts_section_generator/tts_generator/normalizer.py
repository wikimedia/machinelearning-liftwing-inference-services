"""Section text normalization, with an optional on-disk cache.

Normalizing a section's text (``clean_spoken_text``) is the slow step of a
request: NeMo prepares about 2,400 characters per second, so a long article
takes tens of seconds (T449499). The result depends only on the input text
and the normalization code, so it is cached under a key built from:

- ``normalizer_version()``: ruleset, engine (NeMo version or regex),
  anyascii version and whitelist hash;
- a fingerprint of ``text.py``, which holds all normalization code, so a
  rule changed without a ruleset bump still misses;
- the SHA-256 of the section's raw text.

Whatever could change the result changes the key, so entries never expire;
the least recently used are evicted once the cache reaches its size limit.

The cache only ever saves work. If it cannot be opened, the service runs
without it; if a read or write fails, the failure is logged and the section
is computed as if there were no cache.
"""

import hashlib
import logging
import time
from pathlib import Path

from diskcache import Cache
from tts_generator import text as _text_module
from tts_generator.config import TEXT_CACHE_DIR, TEXT_CACHE_MB
from tts_generator.text import clean_spoken_text
from tts_generator.version import normalizer_version

logger = logging.getLogger(__name__)

# SQLite lock wait. diskcache's default is 60 s; a cache that slow is worse
# than none, so after 1 s the operation fails and the section is computed.
_CACHE_TIMEOUT_S = 1.0


def _code_fingerprint() -> str | None:
    """Short hash of text.py's source, or None if it cannot be read."""
    try:
        source = Path(_text_module.__file__).read_bytes()
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source).hexdigest()[:12]


_CODE_FINGERPRINT = _code_fingerprint()


class SectionNormalizer:
    """Normalizes section text, reusing cached results when given a cache.

    Without a cache it calls ``clean_spoken_text`` directly, exactly as the
    service did before the cache existed.
    """

    def __init__(self, cache: Cache | None = None) -> None:
        self._cache = cache

    @property
    def cache_enabled(self) -> bool:
        return self._cache is not None

    def normalize(self, raw_text: str) -> str:
        return self.normalize_many([raw_text])[0]

    def normalize_many(self, raw_texts: list[str]) -> list[str]:
        """Return ``clean_spoken_text`` of each text, in the same order."""
        if self._cache is None:
            return [clean_spoken_text(raw) for raw in raw_texts]

        started = time.perf_counter()
        # Built once per call: normalizer_version() re-reads the whitelist.
        prefix = f"spoken:{normalizer_version()}:{_CODE_FINGERPRINT}:"
        results: list[str] = []
        hits = 0
        failures: list[Exception] = []
        for raw in raw_texts:
            key = prefix + hashlib.sha256(raw.encode("utf-8")).hexdigest()
            try:
                cached = self._cache.get(key)
            except Exception as exc:  # the cache must never fail a request
                failures.append(exc)
                cached = None
            # A miss, or an entry that is not text, is computed afresh.
            if isinstance(cached, str):
                results.append(cached)
                hits += 1
                continue
            cleaned = clean_spoken_text(raw)
            try:
                self._cache.set(key, cleaned)
            except Exception as exc:  # the cache must never fail a request
                failures.append(exc)
            results.append(cleaned)

        if failures:
            logger.warning(
                "Spoken-text cache: %d operation(s) failed (first: %r); "
                "those sections were computed without it",
                len(failures),
                failures[0],
            )
        logger.info(
            "Normalized %d section(s): %d from cache, %d computed, in %.2f s",
            len(raw_texts),
            hits,
            len(raw_texts) - hits,
            time.perf_counter() - started,
        )
        return results

    def close(self) -> None:
        if self._cache is None:
            return
        try:
            self._cache.close()
        except Exception:
            logger.warning("Spoken-text cache: close failed", exc_info=True)


def build_section_normalizer() -> SectionNormalizer:
    """The normalizer the service runs with, as configured.

    Never raises: if the cache cannot be used, the reason is logged and the
    service runs without it.
    """
    if TEXT_CACHE_MB <= 0:
        logger.info("Spoken-text cache: off (TTS_GEN_TEXT_CACHE_MB=%d)", TEXT_CACHE_MB)
        return SectionNormalizer()
    if _CODE_FINGERPRINT is None:
        logger.error("Spoken-text cache: off, text.py could not be fingerprinted")
        return SectionNormalizer()
    try:
        cache = Cache(
            TEXT_CACHE_DIR,
            size_limit=TEXT_CACHE_MB * 1024 * 1024,
            eviction_policy="least-recently-used",
            timeout=_CACHE_TIMEOUT_S,
        )
    except Exception:
        logger.exception("Spoken-text cache: off, could not open %s", TEXT_CACHE_DIR)
        return SectionNormalizer()
    logger.info("Spoken-text cache: on, %s, %d MB", TEXT_CACHE_DIR, TEXT_CACHE_MB)
    return SectionNormalizer(cache)
