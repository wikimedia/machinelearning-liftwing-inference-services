"""TTS Section Generator service: the ML-owned compute function.

Two endpoints, per the contract in openapi.yaml:

* ``GET /sections``: enumerate the valid, generatable sections of a pinned
  revision, with content hashes. This is what the DE pipeline diffs
  against the artifact index; section validity (blocklist, min-length) is
  TTS business logic and lives HERE so it never leaks into the DAG.
* ``POST /generate-section``: produce the artifact family for one section
  of one pinned revision.

Error taxonomy (machine-readable ``code`` in every error body): 4xx codes
are DETERMINISTIC. The same request will always produce the same skip, so
the pipeline records them and never retries. 5xx codes are transient and
retryable. This split is a contract promise the DE retry logic depends on.

Artifact set (Phase 2 complete): audio_opus (recommended), audio_mp3
(config-free alternative pending the Apps codec decision), captions_vtt,
timestamps_json, audio_pcm_s16le (raw passthrough, mostly for debugging).
Artifact choice drives isvc request shaping: requests with no timing
artifact ride the isvc's alignment-free path (RTF ~0.22 vs ~0.27).
"""

import base64
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from tts_generator import isvc_client
from tts_generator.batching import partition
from tts_generator.chunking import split_text
from tts_generator.config import (
    DEFAULT_LANG,
    DEFAULT_VOICE,
    LOG_LEVEL,
    MAX_SEGMENT_CHARS,
    MIN_TEXT_LENGTH,
    SPLIT_BATCH_CHARS,
    SPLIT_GAP_MS,
)
from tts_generator.fetch import FetchError, fetch_revision_html, fetch_revision_meta
from tts_generator.normalizer import SectionNormalizer, build_section_normalizer
from tts_generator.paragraphs import paragraph_entries, paragraph_word_ranges
from tts_generator.sections import extract_sections, find_section
from tts_generator.sinks import InlineSink, SinkWriteError, artifact_key, build_sink
from tts_generator.text import clean_spoken_text, init_nemo
from tts_generator.transcode import TranscodeError, pcm_to_mp3, pcm_to_opus
from tts_generator.version import content_sha256, generation_version
from tts_generator.vtt import paragraphs_to_vtt, timestamps_to_vtt

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

SUPPORTED_ARTIFACTS = {
    "audio_opus",
    "audio_mp3",
    "captions_vtt",
    "timestamps_json",
    "paragraphs_json",
    "paragraphs_vtt",
    "audio_pcm_s16le",
}
# Artifacts built from word timestamps. Requesting one forces the
# alignment-bearing isvc path: the paragraph artifacts belong here too,
# because their boundaries are word timestamps looked up by index, and
# without alignment they would silently degrade to estimates.
TIMING_ARTIFACTS = {
    "captions_vtt",
    "timestamps_json",
    "paragraphs_json",
    "paragraphs_vtt",
}

MEDIA_TYPES = {
    "audio_opus": "audio/ogg; codecs=opus",
    "audio_mp3": "audio/mpeg",
    "captions_vtt": "text/vtt",
    "timestamps_json": "application/json",
    "paragraphs_json": "application/json",
    "paragraphs_vtt": "text/vtt",
    "audio_pcm_s16le": "audio/L16; rate=24000; channels=1",
}

# Safe default so the service functions even under runners that skip the
# lifespan (some test harnesses); startup replaces it with the configured
# sink, and a MISCONFIGURED sink still fails the deploy there.
_sink = InlineSink()

# Same pattern: no cache, i.e. clean_spoken_text called directly as before;
# startup replaces it with the configured normalizer.
_normalizer = SectionNormalizer()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _sink, _normalizer
    # Sink first: a misconfigured sink must fail the deploy, not request #1.
    _sink = build_sink()
    logger.info("Artifact sink: %s", _sink.mode)
    # NeMo grammar compilation takes 60+ seconds cold; the deployment image
    # bakes the cache at image build (see Dockerfile) so this is fast in prod.
    init_nemo()
    # Never fails startup: an unusable cache is logged and left out.
    _normalizer = build_section_normalizer()
    yield
    _normalizer.close()


app = FastAPI(title="TTS Section Generator", version="0.5.0", lifespan=_lifespan)


# ── Error helper ────────────────────────────────────────────────────────────


# PCM is signed 16-bit mono at the isvc's sample rate; both helpers work
# on the raw bytes so the timeline matches the audio actually written.
_BYTES_PER_SAMPLE = 2


def _pcm_duration_ms(pcm: bytes, sample_rate: int) -> float:
    """Playing time of ``pcm`` in milliseconds."""
    return len(pcm) / _BYTES_PER_SAMPLE / sample_rate * 1000


def _silence_pcm(gap_ms: float, sample_rate: int) -> bytes:
    """``gap_ms`` of silence, as PCM bytes."""
    return b"\x00" * (int(sample_rate * gap_ms / 1000) * _BYTES_PER_SAMPLE)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


# Deterministic (never retried): revision_not_found, revision_page_mismatch,
# section_not_found_at_revision (blocklisted sections are never addressable),
# text_below_minimum, text_not_synthesizable, artifact_type_not_available,
# unsupported_wiki.
# Transient (retryable): upstream_fetch_error, synthesis_error,
# transcode_error, blob_write_error.


def _fetch_and_verify(wiki_id: str, page_id: int, rev_id: int):
    """Shared fetch + integrity path. Returns (meta, html, render_id) or JSONResponse."""
    try:
        meta = fetch_revision_meta(wiki_id, rev_id)
    except FetchError as e:
        if e.status == 404:
            return _error(404, "revision_not_found", str(e))
        if e.status == 400:
            return _error(400, "unsupported_wiki", str(e))
        return _error(502, "upstream_fetch_error", str(e))

    actual_page_id = (meta.get("page") or {}).get("id")
    if actual_page_id != page_id:
        # Generating under a mislabeled key would poison the index; refuse.
        return _error(
            409,
            "revision_page_mismatch",
            f"rev_id {rev_id} belongs to page_id {actual_page_id}, not {page_id}",
        )

    try:
        html, render_id = fetch_revision_html(wiki_id, rev_id)
    except FetchError as e:
        return _error(502, "upstream_fetch_error", str(e))
    return meta, html, render_id


# ── /sections ───────────────────────────────────────────────────────────────


@app.get("/sections")
def get_sections(
    wiki_id: str = Query(...),
    page_id: int = Query(...),
    rev_id: int = Query(...),
    include_spoken_text: bool = Query(
        False,
        description=(
            "Also return each generatable section's spoken_text: the exact "
            "normalized text the voice reads. Off by default to keep "
            "enumeration responses small."
        ),
    ),
):
    result = _fetch_and_verify(wiki_id, page_id, rev_id)
    if isinstance(result, JSONResponse):
        return result
    meta, html, render_id = result

    sections = extract_sections(html)
    cleaned_texts = _normalizer.normalize_many([s.raw_text for s in sections])
    out = []
    for s, cleaned in zip(sections, cleaned_texts, strict=True):
        generatable = len(cleaned) > MIN_TEXT_LENGTH
        entry = {
            "section_id": s.section_id,
            "title": s.title,
            "level": s.level,
            "generatable": generatable,
            "char_count": len(cleaned),
        }
        if generatable:
            entry["content_sha256"] = content_sha256(cleaned)
            if include_spoken_text:
                # content_sha256 (set above) hashes this exact string.
                entry["spoken_text"] = cleaned
        else:
            entry["skip_reason"] = "text_below_minimum"
        out.append(entry)

    resp = {
        "wiki_id": wiki_id,
        "page_id": page_id,
        "rev_id": rev_id,
        "revision_timestamp": meta.get("timestamp"),
        "generation_version": generation_version(),
        "sections": out,
    }
    if render_id:
        resp["render_id"] = render_id
    return resp


# ── /generate-section ───────────────────────────────────────────────────────


class GenerationConfig(BaseModel):
    voice: str = DEFAULT_VOICE
    lang: str = DEFAULT_LANG
    timestamps: str = Field(default="full", pattern="^(full|proportional|none)$")
    artifacts: list[str] = ["audio_opus", "captions_vtt", "timestamps_json"]


class GenerateRequest(BaseModel):
    wiki_id: str
    page_id: int
    rev_id: int
    section_id: str
    generation_config: GenerationConfig = GenerationConfig()


@app.post("/generate-section")
def generate_section(req: GenerateRequest):
    cfg = req.generation_config

    unknown = set(cfg.artifacts) - SUPPORTED_ARTIFACTS
    if unknown:
        return _error(
            400,
            "artifact_type_not_available",
            f"Unknown artifact types: {sorted(unknown)}",
        )
    if not cfg.artifacts:
        return _error(400, "artifact_type_not_available", "No artifacts requested")

    result = _fetch_and_verify(req.wiki_id, req.page_id, req.rev_id)
    if isinstance(result, JSONResponse):
        return result
    _meta, html, render_id = result

    section = find_section(extract_sections(html), req.section_id)
    if section is None:
        return _error(
            404,
            "section_not_found_at_revision",
            f"No section {req.section_id!r} at rev {req.rev_id} "
            "(blocklisted sections are never addressable)",
        )

    cleaned = _normalizer.normalize(section.raw_text)
    if len(cleaned) <= MIN_TEXT_LENGTH:
        return _error(
            422,
            "text_below_minimum",
            f"Cleaned text is {len(cleaned)} chars (minimum {MIN_TEXT_LENGTH})",
        )

    chunks = split_text(cleaned, MAX_SEGMENT_CHARS)
    sha = content_sha256(cleaned)
    gv = generation_version(cfg.voice)

    # Request shaping: timing artifacts force the requested timestamps mode;
    # audio-only requests ride the isvc's alignment-free path (RTF ~0.22).
    ts_mode = cfg.timestamps if (set(cfg.artifacts) & TIMING_ARTIFACTS) else "none"

    # One isvc request per batch. A long section would otherwise be a
    # single request that outlives the 600 s chain: a 19,877-character
    # section did exactly that in the v2 trial (T441983). Sections at or
    # under the budget -- ~93% of them -- yield one batch and take the
    # same single-request path as before.
    batches = partition(chunks, SPLIT_BATCH_CHARS)

    t0 = time.perf_counter()
    pcm_parts: list[bytes] = []
    all_timestamps: list[dict] = []
    sample_rate = None
    offset_ms = 0.0
    try:
        for batch in batches:
            isvc = isvc_client.synthesize(
                [{"text": c} for c in batch],
                voice=cfg.voice,
                lang=cfg.lang,
                timestamps=ts_mode,
            )
            batch_pcm = base64.b64decode(isvc["audio_b64"])
            if sample_rate is None:
                sample_rate = isvc["sample_rate"]

            if pcm_parts:
                # Silence between batches: the isvc crossfades segments
                # within a request but cannot across requests, and the
                # join is at a sentence end, where a short pause is what
                # the voice would do anyway.
                gap = _silence_pcm(SPLIT_GAP_MS, sample_rate)
                pcm_parts.append(gap)
                offset_ms += _pcm_duration_ms(gap, sample_rate)

            for stamp in isvc.get("timestamps") or []:
                all_timestamps.append(
                    {
                        **stamp,
                        "start_ms": stamp["start_ms"] + offset_ms,
                        "end_ms": stamp["end_ms"] + offset_ms,
                    }
                )
            # Offset from the decoded audio, not the isvc's duration_ms:
            # the two agree, but deriving it here keeps the timestamps
            # exact against the bytes we actually concatenated.
            offset_ms += _pcm_duration_ms(batch_pcm, sample_rate)
            pcm_parts.append(batch_pcm)
            # Identical across batches (same isvc, same request shape);
            # captured so the artifact loop never reads a loop variable.
            timestamps_mode = isvc["timestamps_mode"]
            encoding = isvc["encoding"]
    except isvc_client.SynthesisNotPossible as e:
        # The section's text cannot be synthesized under this model's
        # limits: deterministic for this text + generation_version.
        # Recorded skip, never retried (by us or any pipeline).
        return _error(422, "text_not_synthesizable", str(e))
    except isvc_client.SynthesisRejected as e:
        # A 4xx from the isvc means WE built a bad request: a generator bug,
        # not load. Surfaced as transient so the pipeline flags it, and
        # logged loudly for us.
        logger.error("isvc rejected generator-built request: %s", e)
        return _error(502, "synthesis_error", f"internal request rejected: {e}")
    except isvc_client.SynthesisError as e:
        return _error(502, "synthesis_error", str(e))
    synth_s = time.perf_counter() - t0

    # Nothing is written until every batch has succeeded, so a failure
    # part-way through a section cannot leave a partial artifact set.
    pcm = b"".join(pcm_parts)
    duration_ms = _pcm_duration_ms(pcm, sample_rate)
    if len(batches) > 1:
        logger.info(
            "section split across %d isvc requests (%d chars, %d chunks)",
            len(batches),
            len(cleaned),
            len(chunks),
        )

    common = {
        "wiki_id": req.wiki_id,
        "page_id": req.page_id,
        "rev_id": req.rev_id,
        "section_id": req.section_id,
        "generation_version": gv,
        "content_sha256": sha,
        "duration_ms": duration_ms,
    }
    if render_id:
        common["render_id"] = render_id

    def _emit(entry: dict, data: bytes) -> None:
        # Binary bytes go through the configured sink: inline -> bytes_b64
        # in the response; file/s3 -> written out, response carries blob_uri.
        key = artifact_key(
            req.wiki_id,
            req.page_id,
            req.rev_id,
            req.section_id,
            entry["artifact_type"],
        )
        entry.update(_sink.store(key, data, entry["media_type"]))

    artifacts = []
    transcode_s = 0.0
    paragraph_entries_cache: list[dict] | None = None
    try:
        for kind in cfg.artifacts:
            entry = {**common, "artifact_type": kind, "media_type": MEDIA_TYPES[kind]}
            if kind == "audio_opus":
                _t = time.perf_counter()
                _emit(entry, pcm_to_opus(pcm, sample_rate))
                transcode_s += time.perf_counter() - _t
            elif kind == "audio_mp3":
                _t = time.perf_counter()
                _emit(entry, pcm_to_mp3(pcm, sample_rate))
                transcode_s += time.perf_counter() - _t
            elif kind == "captions_vtt":
                entry["timestamps_mode"] = timestamps_mode
                _emit(entry, timestamps_to_vtt(all_timestamps).encode("utf-8"))
            elif kind == "timestamps_json":
                entry["timestamps"] = all_timestamps
                entry["timestamps_mode"] = timestamps_mode
            elif kind in ("paragraphs_json", "paragraphs_vtt"):
                # Computed once even when both are requested: the second
                # branch reuses what the first put in paragraph_entries.
                if paragraph_entries_cache is None:
                    ranges, method = paragraph_word_ranges(
                        cleaned, section.blocks, clean_spoken_text
                    )
                    paragraph_entries_cache = paragraph_entries(
                        ranges,
                        section.blocks,
                        cleaned.split(),
                        all_timestamps,
                        duration_ms,
                        method,
                    )
                entry["timestamps_mode"] = timestamps_mode
                if kind == "paragraphs_json":
                    entry["paragraphs"] = paragraph_entries_cache
                else:
                    _emit(
                        entry,
                        paragraphs_to_vtt(paragraph_entries_cache).encode("utf-8"),
                    )
            elif kind == "audio_pcm_s16le":
                entry["sample_rate"] = sample_rate
                entry["encoding"] = encoding
                _emit(entry, pcm)
            artifacts.append(entry)
    except TranscodeError as e:
        return _error(502, "transcode_error", str(e))
    except SinkWriteError as e:
        # Blob write failed after synthesis succeeded. Transient: the
        # whole request is retryable (generation is idempotent), and the
        # bytes are simply regenerated on retry.
        return _error(502, "blob_write_error", str(e))

    logger.info(
        "generated %s/%s/%s/%s: %d segments in %d request(s), %.1fms audio "
        "(synth %.2fs, transcode %.2fs, ts=%s)",
        req.wiki_id,
        req.page_id,
        req.rev_id,
        req.section_id,
        len(chunks),
        len(batches),
        duration_ms,
        synth_s,
        transcode_s,
        ts_mode,
    )

    return {"artifacts": artifacts, "segment_count": len(chunks)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8081)  # noqa: S104
