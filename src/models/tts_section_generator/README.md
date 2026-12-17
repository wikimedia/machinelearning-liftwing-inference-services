# TTS Section Generator

The ML-owned **compute function** for the Wikipedia TTS Audio Archive: takes a
`(wiki_id, page_id, rev_id, section_id)` address and produces the audio
artifact family for that exact pinned revision. It is the layer that keeps all
TTS business logic (what to fetch, how text becomes speech, what an artifact
contains) out of the Data Engineering pipelines that invoke it.

Successor to the orchestration-adjacent parts of the v0 Toolforge prototype;
sits in front of the TTS inference service (T430536).

```
DE pipelines ──▶ THIS SERVICE ──▶ TTS isvc (Kokoro + Wav2Vec2, LiftWing)
(Airflow, Bento)    fetch pinned revision (MediaWiki REST, Parsoid HTML)
                    -> extract sections -> normalize -> chunk
                    -> synthesize + align -> transcode (Opus/MP3) -> VTT
```

> **NB: why this is a separate service from the TTS model-server.** Most
> LiftWing model-servers fetch Wikipedia content and do their own text
> processing inside the model-server, ahead of prediction. TTS v1
> deliberately splits that pattern in two, because no single TTS model can
> cover Wikipedia: Kokoro speaks 9 languages, Wikipedia is written in more
> than 300. Serving more languages means adding further TTS model-servers
> with different models, voices, segment limits, and alignment behavior,
> not extending this one. So the model-server owns synthesis only, and
> everything language-independent and Wikipedia-facing (revision-pinned
> fetch, section extraction, normalization, chunking, artifact identity,
> transcoding, the DE-facing contract) lives here exactly once. When
> additional model-servers exist, this service will route each request to
> the appropriate one based on the requested language and voice; the DE
> pipelines and the artifact contract will not change. The alternative
> (fetch and processing inside each model-server, per the usual pattern)
> would duplicate all of that per model and fragment the contract across N
> inference endpoints.

Two endpoints; full spec in [`openapi.yaml`](openapi.yaml) (the artifact DE
reviews). `GET /sections` enumerates the valid, generatable sections of a
pinned revision (what the DE pipeline diffs against the artifact index);
`POST /generate-section` produces the artifact family for one section. The
service is stateless: a pure function of its inputs plus
`generation_version`, so retries are always safe. See [Input](#input) and
[Output](#output) for the request and response contracts, including the
error taxonomy.

## How to run locally

In order to run the section generator locally, please choose one of the two
options below. Once the server is running, see [Input](#input) and
[Output](#output) for how to query it.

<details>
<summary>1. Automated setup using docker compose</summary>

### 1.1. Build

From the repo root, in the first terminal run:
```console
docker compose build tts-section-generator
```

This bakes the NeMo grammar cache into the image at build time (the build
fails if NeMo did not initialize, so an image can never silently fall back
to regex normalization).

### 1.2. Run

On the same terminal run the service:
```console
docker compose up tts-section-generator
```

The service listens on `http://localhost:8080`. Note that generation
requests need a reachable TTS inference service (`TTS_ISVC_URL`); from
outside WMF infrastructure, point it at an ssh tunnel or a locally running
model-server.

### 1.3. Remove

If you would like to remove the setup run:
```console
docker compose down -v --rmi all
```
</details>

<details>
<summary>2. Manual setup</summary>

### 2.1. Build Python venv and install dependencies

From `src/models/tts_section_generator/`:
```console
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`nemo_text_processing` is heavy; without it the service falls back to regex
normalization and `generation_version` reflects that via the `regex` engine
tag (fine for development, never for generating real artifacts).

### 2.2. Run the tests

```console
python3 -m pytest tests/
```

### 2.3. Run the server

```console
python3 -m tts_generator.service
```

The service listens on `http://localhost:8081` (the in-module runner;
the deployed entrypoint serves on 8080).
</details>

## Environment variables

All tunables live in [`tts_generator/config.py`](tts_generator/config.py);
deployment values (helm) set them as env vars. Defaults target local
development against the ml-staging TTS isvc.

| Variable | Default | Description |
| --- | --- | --- |
| `TTS_ISVC_URL` | ml-staging tts `:predict` URL | TTS inference service endpoint. |
| `TTS_ISVC_HOST` | `tts.experimental.wikimedia.org` | Host header (LiftWing routes on it, not the URL). |
| `TTS_ISVC_TIMEOUT_S` | `300` | isvc request timeout. Staging/production set `600`: the corpus tail exceeds 300 s (see SPIKE_ANSWERS.md before lowering). |
| `TTS_ISVC_VERIFY_TLS` | `true` | Verify isvc TLS. |
| `TTS_ISVC_TLS_CA_BUNDLE` | `/etc/ssl/certs/ca-certificates.crt` | CA bundle for isvc TLS (certifi's bundle cannot verify the LiftWing-internal certificate). |
| `TTS_ISVC_RETRIES` | `2` | Retries for transport failures and 5xx only; 4xx never retries. |
| `TTS_ISVC_BACKOFF_S` | `2.0` | Linear backoff factor between retries. |
| `TTS_GEN_MW_API_PROXY` | `http://localhost:6500` | MediaWiki API via the envoy services-proxy (LiftWing pods have no general egress). Set empty for local dev to hit Wikipedia directly. |
| `TTS_GEN_FETCH_TIMEOUT_S` | `30` | MediaWiki fetch timeout. |
| `TTS_GEN_FETCH_RETRIES` | `3` | MediaWiki fetch retries (429/5xx). |
| `TTS_GEN_USER_AGENT` | WMF-ML UA string | User-Agent for all outbound requests. |
| `TTS_GEN_MIN_TEXT_LENGTH` | `50` | Cleaned text at or below this length is a deterministic skip. |
| `TTS_GEN_MAX_SEGMENT_CHARS` | `400` | Segment size sent to the isvc (isvc practical ceiling 800). Quality knob. |
| `TTS_GEN_SPLIT_BATCH_CHARS` | `4000` | Long sections are synthesized in one isvc request per batch of chunks up to this many chars, sized so a batch finishes inside the 600 s chain. |
| `TTS_GEN_SPLIT_GAP_MS` | `250` | Silence inserted between batches (joins land at sentence ends). |
| `TTS_GEN_KOKORO_VERSION` | `kokoro-v1.0` | Model component of `generation_version`. |
| `TTS_GEN_DEFAULT_VOICE` | `af_heart` | Default voice. |
| `TTS_GEN_DEFAULT_LANG` | `en-us` | Default language. |
| `TTS_GEN_NORM_RULESET` | `2026.08.04` | Hand-bumped normalization ruleset tag; bump whenever cleaning rules change output text for identical input. |
| `TTS_GEN_LOG_LEVEL` | `INFO` | Python logging level for the service. |
| `TTS_GEN_NEMO_WHITELIST` | packaged `nemo_whitelist.tsv` | Pronunciation whitelist; its hash is part of `generation_version`. |
| `TTS_GEN_NEMO_CACHE` | `/tmp/tts-gen-nemo-grammars` | NeMo grammar cache dir (baked into the image at build in deployment). |
| `TTS_GEN_TEXT_CACHE_MB` | `0` | Size limit of the spoken-text cache, which keeps each section's normalized text on local disk, shared by every process in the pod. `0` turns it off. Keys include `normalizer_version()` and a fingerprint of `text.py`, so entries never go stale; the least recently used are evicted at the limit. |
| `TTS_GEN_TEXT_CACHE_DIR` | `/tmp/tts-gen-text-cache` | Spoken-text cache directory. Lost with the pod, so the first requests after a deploy are normalized afresh. |
| `TTS_GEN_FFMPEG` | `ffmpeg` | ffmpeg binary for transcoding. |
| `TTS_GEN_OPUS_BITRATE` | `32k` | Opus bitrate (mono speech). |
| `TTS_GEN_OPUS_APPLICATION` | `voip` | Opus encoder tuning (speech intelligibility). |
| `TTS_GEN_MP3_BITRATE` | `48k` | MP3 bitrate. |
| `TTS_GEN_BLOB_SINK` | `inline` | Artifact sink: `inline` (bytes_b64 in the response), `file` (writes under `TTS_GEN_BLOB_SINK_DIR`, returns `blob_uri`), `s3` (writes to S3-compatible object storage, returns `s3://` blob_uri; startup head_bucket probe fails the deploy on any misconfiguration). |
| `TTS_GEN_BLOB_SINK_DIR` | `/tmp/tts-artifacts` | Root directory for the `file` sink. |
| `TTS_GEN_S3_ENDPOINT` / `TTS_GEN_S3_BUCKET` / `TTS_GEN_S3_REGION` | empty / empty / `us-east-1` | S3 sink target (e.g. `https://thanos-swift.discovery.wmnet`). Path-style addressing is built in (required by Swift/MinIO). Credentials are NOT config: boto3 reads `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` from the environment (mounted from a Kubernetes Secret, swift-s3-credentials pattern). Region is signature-only; Swift ignores it. |

## Input

### `GET /sections`

Enumerates the valid, generatable sections of a pinned revision.
Blocklisted sections (References, See also, ...) are absent from the
response entirely; too-short sections appear with `generatable: false` so
"skipped" is distinguishable from "failed".

| Query parameter | Required | Description |
| --- | --- | --- |
| `wiki_id` | yes | e.g. `enwiki`. |
| `page_id` | yes | Page the revision must belong to (integrity-checked). |
| `rev_id` | yes | Exact revision to enumerate. |
| `include_spoken_text` | no (`false`) | Also return each generatable section's `spoken_text` (see Output). |

```console
curl -s "http://localhost:8080/sections?wiki_id=enwiki&page_id=9228&rev_id=1362915217"
curl -s "http://localhost:8080/sections?wiki_id=enwiki&page_id=9228&rev_id=1362915217&include_spoken_text=true"
```

### `POST /generate-section`

Produces the artifact family for one section of one pinned revision.

| Body field | Required | Description |
| --- | --- | --- |
| `wiki_id` | yes | e.g. `enwiki`. |
| `page_id` | yes | Page the revision must belong to (integrity-checked). |
| `rev_id` | yes | Exact revision to generate from. |
| `section_id` | yes | Section address from `GET /sections` (lowercase heading slug; `lead` for the lead). |
| `generation_config.voice` | no (`af_heart`) | Voice. |
| `generation_config.lang` | no (`en-us`) | Language. |
| `generation_config.timestamps` | no (`full`) | `full`, `proportional`, or `none`; ignored when no timing artifact (`captions_vtt` / `timestamps_json` / `paragraphs_json` / `paragraphs_vtt`) is requested (audio-only rides the isvc's cheapest path). |
| `generation_config.artifacts` | no | Any of `audio_opus`, `audio_mp3`, `captions_vtt`, `timestamps_json`, `paragraphs_json`, `paragraphs_vtt`, `audio_pcm_s16le`. `paragraphs_json` / `paragraphs_vtt` give paragraph-level timing for highlighting (see Output). `audio_mp3` is the v1 experiment delivery codec (audio_opus remains the recommended codec, regenerable from config). Default: `["audio_opus", "captions_vtt", "timestamps_json"]`. |

```console
curl -s -X POST http://localhost:8080/generate-section \
  -H 'Content-Type: application/json' \
  -d '{
    "wiki_id": "enwiki",
    "page_id": 9228,
    "rev_id": 1362915217,
    "section_id": "atmosphere",
    "generation_config": {"artifacts": ["audio_opus", "captions_vtt"]}
  }'
```

## Output

### `GET /sections` response

`wiki_id` / `page_id` / `rev_id` echo the request; `revision_timestamp` is
the revision's save time; `generation_version` is the version this service
would stamp on artifacts generated now (the pipeline compares index records
against it to find outdated artifacts); `sections` is an array in document
order:

| Field | Description |
| --- | --- |
| `section_id` | Lowercase heading slug, `-N` ordinal for duplicate headings, `lead` for the lead. |
| `title`, `level` | Heading text; 1 = lead, 2-6 = heading level. |
| `generatable` | Whether `POST /generate-section` would produce audio. |
| `char_count` | Length of the cleaned (normalized) text. |
| `content_sha256` | SHA-256 of the normalized text (present iff generatable). Only comparable within one `generation_version`. |
| `skip_reason` | Present iff not generatable (e.g. `text_below_minimum`). |
| `spoken_text` | The exact normalized text the voice reads, before it is cut into segments; `content_sha256` is its SHA-256. Present iff generatable and `include_spoken_text=true`. |
| `render_id` | MediaWiki Parser render identity (UUID from `X-MediaWiki-Render-ID` header). Absent when the header was not present on the Parsoid response (older MW installs). |

#### Using `spoken_text` with another voice

`spoken_text` lets a client synthesize audio itself while reusing this
service's text processing: content that is not read is removed, and
numbers, dates, units and abbreviations are written out as spoken.
Keep in mind:

- Pronunciation fixes are respellings tuned for this service's voice:
  Kokoro, whose phonemizer is eSpeak NG ("Echidna" becomes "akidna").
  A voice with a different phonemizer may need its own.
- The text is stable for one `generation_version`. Cache it with that
  version and fetch it again when the version changes, to pick up
  corrections.
- Each request fetches the revision. Normalizing every section takes
  seconds per article; with the spoken-text cache on
  (`TTS_GEN_TEXT_CACHE_MB`), sections normalized before are reused.

### `POST /generate-section` response

`{artifacts: [...], segment_count}` where every artifact carries the full
index-record field set:

| Field | Description |
| --- | --- |
| `wiki_id`, `page_id`, `rev_id`, `section_id` | The address generated. |
| `generation_version` | Model + voice + normalizer identity that produced the artifact. |
| `content_sha256` | Hash of the normalized text spoken. |
| `artifact_type`, `media_type` | e.g. `audio_opus` / `audio/ogg; codecs=opus`. |
| `duration_ms` | Audio duration. |
| `bytes_b64` **or** `blob_uri` (+ `size_bytes`) | Inline bytes or a written-blob pointer, depending on the configured sink; the schema differs by exactly this field. |
| `timestamps`, `timestamps_mode` | On `timestamps_json`; `timestamps_mode` also on `captions_vtt`, `paragraphs_json`, and `paragraphs_vtt`. |
| `paragraphs` | On `paragraphs_json`: one entry per source paragraph with `index`, `start_ms`, `end_ms`, `word_count`, `char_count`, `excerpt` (pruned prose, citation markers removed), and `method` (`identity` / `alignment` / `proportional`). |
| `sample_rate`, `encoding` | On `audio_pcm_s16le`. |
| `render_id` | MediaWiki Parser render identity (UUID). Present when captured from the Parsoid response; omitted otherwise. |

### Paragraph-level captions

`paragraphs_json` and `paragraphs_vtt` give the reading interface
paragraph-level timing for highlighting: `paragraphs_json` is the
structured form, `paragraphs_vtt` the WebVTT form (one cue per paragraph,
its text the pruned excerpt). Each paragraph carries `start_ms` / `end_ms`, an
`excerpt` of its pruned prose (citation markers and other non-spoken noise
removed, but not normalized), and a `method` field
marking how its boundary was located. Requesting either forces the
alignment-bearing isvc path, like the word-level timing artifacts.

Section extraction flattens a section's prose before normalization, so
paragraph boundaries are recovered afterwards from the section's source
blocks, in three tiers: `identity` (exact), `alignment` (difflib-matched),
and `proportional` (char-share estimate, flagged so a consumer never
mistakes an estimate for a measurement). Audio and word-level captions are
unchanged (`content_sha256` does not move), so the published corpus needs
no regeneration.

### Errors

Every non-2xx body is `{code, message}` with a machine-readable code.
**4xx codes are deterministic** (same request, same outcome; record, never
retry). **5xx codes are transient** (retry with backoff). This split is a
contract promise the DE retry logic depends on.

| Code | Status | Class |
| --- | --- | --- |
| `revision_not_found` | 404 | deterministic |
| `revision_page_mismatch` | 409 | deterministic (rev belongs to a different page; generating would poison the index) |
| `section_not_found_at_revision` | 404 | deterministic (blocklisted sections are never addressable) |
| `text_below_minimum` | 422 | deterministic |
| `text_not_synthesizable` | 422 | deterministic (e.g. phoneme limit exceeded; text is known to exceed model capacity) |
| `artifact_type_not_available` | 400 | deterministic |
| `unsupported_wiki` | 400 | deterministic |
| `upstream_fetch_error` | 502 | transient |
| `synthesis_error` | 502 | transient |
| `transcode_error` | 502 | transient |
| `blob_write_error` | 502 | transient |

## Contract decisions (Phase 1, locked)

| Decision | Definition | Rationale |
| --- | --- | --- |
| `section_id` | lowercase heading slug, `-N` ordinal for duplicates, `lead` for the lead | deterministic from heading text + document order; a renamed heading is a new section (a regeneration), accepted |
| `content_sha256` | SHA-256 of the **normalized** text | normalized text is what the voice speaks; markup-only edits hash identically and share artifacts. Only comparable within one `generation_version` |
| `generation_version` | `{kokoro_version}+{voice}+norm-{ruleset}-{engine}{engine_version}-{whitelist_sha8}` e.g. `kokoro-v1.0+af_heart+norm-2026.08.03-nemo1.2.0-98d86449` | identifies everything that changes audio for identical input; a bump = ML requests a DE backfill. The engine tag (`nemo1.2.0`/`regex`) embeds the NeMo package version (or omits it for the regex fallback), so a NeMo upgrade is visible. The whitelist hash catches pronunciation changes with no code change |
| Fetch source | Parsoid HTML via `GET /w/rest.php/v1/revision/{id}/html` | templates expanded (unlike wikitext), old revisions addressable (unlike TextExtracts), sections structurally marked (`<section data-mw-section-id>`) |
| Chunk size | `MAX_SEGMENT_CHARS=400` default (isvc hard ceiling 800) | quality knob owned here; tune with listening in Phase 4 |

## Phase status

**Phase 1 (done) -- contract + core library.** OpenAPI spec; revision-pinned
fetcher with page/rev integrity check; section extraction from Parsoid HTML
(blocklist, noise stripping, section_id scheme); normalization (v0 port, NeMo
+ regex fallback); chunking (v0 behavior, reimplemented to its test suite);
`generation_version` / `content_sha256`; both endpoints wired.
Validated: live run against Earth pinned at two revisions showed 32/34
sections hash-identical across revisions (the content-reuse property) and
only genuinely edited sections differing.

**Phase 2 (done) -- artifacts + error taxonomy hardening.** Opus transcode
(ffmpeg, `-bitexact` + pinned Ogg serial for byte-deterministic output) with
MP3 as a supported alternative artifact type pending the Apps codec decision;
`captions_vtt` formatting (v0 port with its tests); `media_type` on every
artifact for the storage layer; isvc client retries with linear backoff
(transient 5xx/transport only; 4xx from the isvc means a generator bug and
raises loudly); artifact-driven request shaping (no timing artifact ->
isvc `timestamps=none`, the RTF-0.22 path); `transcode_error` added to the
taxonomy. Includes empirical transcode-determinism tests and the golden test
(same pinned input twice -> byte-identical artifacts within a single
process; timing sidecars may differ by ±1 CTC frame across runs due to
ONNX Runtime nondeterminism).

**Phase 3 (done) -- deployment + de-risking spikes.** Image with the NeMo
grammar cache baked at build (a broken normalization stack fails the image
build, not the deploy; kills v0's 60s-cold-start / CrashLoopBackOff mode);
lifespan-API migration; artifact sinks behind one interface (see
`TTS_GEN_BLOB_SINK` above), closing the blob-write question as "both
supported, Data Persistence's call"; staging deployment; and the timeout
spike (see [SPIKE_ANSWERS.md](SPIKE_ANSWERS.md)): measured section-length
distribution, in-pod worst-case synthesis (242 s wall on the corpus-max
section), and the 600 s timeout chain provisioned and verified end to end.
The corpus scan also caught and fixed two real content bugs
(fallback-normalizer crash on 13-digit numbers; bibliography sections
reaching the voice through blocklist title variants, fixed structurally),
both regression-tested. The T426756 sup/superscript carry-over landed with
ruleset `2026.07.20` (markup-derived scientific notation is now spoken).

**Phase 4 (done, T432692) -- 50-article pilot run.** Produced the measured
numbers pack for the DE intake meeting: real artifact sizes, latency
distribution, skip/failure taxonomy rates, sections-per-article stats,
maxReplicas recommendation, and the permanent memory envelope.
Driver: `scripts/pilot_run.py`; pack: `scripts/pilot_summary.py`.

**Pre-batch hardening (in progress, T433594).** This service's half:
render_id capture (X-MediaWiki-Render-ID, T418792), structural IPA
stripping (T424378), mapping of isvc phoneme-limit rejections to the new
deterministic `text_not_synthesizable` code (the isvc-side guard lands
separately), NeMo 1.2.0 with the engine version embedded in
`generation_version` (rulesets 2026.07.30/31 at the time; the current
ruleset is in the env table above). The batch generation script and
per-article manifest landed as workstream B; see Scripts below.

**Paragraph-level captions (done, T444576).** New `paragraphs_json` and
`paragraphs_vtt` artifacts for the reading interface's paragraph-level
highlighting: each paragraph's start/end time plus its pruned prose
(citation markers and other non-spoken noise removed, but not
normalized). Paragraph boundaries are recovered from
the section's source blocks in three tiers (identity / alignment /
proportional), with `method` marking measured vs estimated. Audio and
word-level captions are unchanged (`content_sha256` does not move), so the
published corpus needs no regeneration.

## What this service deliberately does NOT do

No queueing, no scheduling, no event consumption, no index diffing, no
storage ownership. The moment this service grows a work queue it has rebuilt
v0's Celery layer and un-drawn the ML/DE boundary. Those concerns belong to
the DE pipelines (Airflow batch, Bento edit-stream) and Data Persistence
(blob store + index), per the Prep Pantry intake document. The per-article
manifest (static JSON enumerating artifact keys for one revision) is produced
by the batch generation script, not by this service; the manifest format is an
ML/Apps contract detail separate from the artifact contract itself.

## Audio quality evaluation (ASR round-trip)

`scripts/asr_wer_eval.py` scores generated audio by transcribing it
(faster-whisper) and comparing against the section's own caption text:
per-section Word Error Rate, speech to speech. Sections whose transcripts
diverge most from their intended words are where audio defects live; the
worst-N word diffs point at them directly (T433923).

Run it against any bucket of mp3+vtt pairs (see `Dockerfile.asreval` for
the eval image; build with `--build-arg BASE_IMAGE=<current service
image>`; config via `TTS_GEN_S3_ENDPOINT`/`TTS_GEN_S3_BUCKET` and AWS env
credentials; `HF_HOME` for the ASR model cache).

Reading rules, in order of importance: (1) there is no absolute WER
target; encyclopedic proper nouns inflate WER through no fault of the
audio, so read the distribution, the worst-N ranking, and paired deltas
between generation versions; (2) paired comparisons require the same
pinned sections and the same ASR model and version (pinned here:
faster-whisper 1.0.3, medium.en; changing either breaks pairing); (3)
the scoring folds recognizer orthography back to speech ("22nd" ->
"twenty second") and folds pronunciation-whitelist respellings and their
recognizer spellings to one token per name, or every whitelist fix would
score as an error. Extend `_NAME_ALIASES` when new whitelist entries
land.

Development note: the NeMo grammar cache is keyed by the whitelist
*filename*, not its content; after editing `nemo_whitelist.tsv` locally,
clear `TTS_GEN_NEMO_CACHE` or the old FST is silently reused (image
builds bake fresh).

## Scripts

Each script below answers "how do I run this *now*." Full transcripts
(proxy env blocks, bucket creation, kill/resume choreography) live in
the linked task comments, not here: duplicating 40-line docker commands
into the README guarantees drift.

### `scan_corpus.py`

```
python3 scripts/scan_corpus.py --sample 100 --seed 43 --delay 0.5 --out corpus_scan.json
```

The seed does **not** pin the population: the Featured Article list
shifts beneath it (promotions, delistings), so cross-scan section counts
are not comparable. Ruleset effects need pinned-revision comparison
instead.

### `pilot_run.py`

Frozen as the Phase 4 pilot record's reproduction path; do not evolve.
`batch_generate.py` is its successor. ([T432692](https://phabricator.wikimedia.org/T432692))

```
python3 pilot_run.py \
    --scan corpus_scan.json --articles 50 --seed 43 \
    --base https://tts-section-generator.k8s-ml-staging.discovery.wmnet:31443 \
    --out ./pilot-artifacts --log ./pilot_results.jsonl
```

### `batch_generate.py`

The v1 experiment's batch driver ([T433594](https://phabricator.wikimedia.org/T433594)
workstream B). Evolves the pilot driver into a one-shot run tool with
per-article manifest writing.

```
TTS_GEN_S3_ENDPOINT=<endpoint> TTS_GEN_S3_BUCKET=<bucket> \
python3 scripts/batch_generate.py \
    --dataset articles.json \
    --base https://tts-section-generator.discovery.wmnet:31443 \
    --log ./batch_results.jsonl --concurrency 4
```

Manifest destination is required: the S3 env pair above (plus AWS
credentials) or `--manifest-dir DIR` for local runs.

Pin a titles-only product list first:
```
python3 batch_generate.py --resolve titles.txt --dataset articles.json
```

Two footguns:
- **Requires a writing sink** on the generator (s3 or file): inline
  `bytes_b64` is a hard fail by design — a batch whose artifacts
  evaporate is not a batch.
- **Never reuse a results log against an empty store**: the log says
  settled, the batch writes manifests without audio.

#### `index.json`

Written at the root of the manifest destination when a run completes:
one entry per article that has audio, with its revision and the relative
paths of its audio, captions and manifest. Consumers fetch it once
rather than probing a manifest per article. It is never written
mid-run, so an interrupted run leaves the previous index in place.
`--no-index` skips it.

Partial regeneration must run against the **full dataset and the full
results log**: resume skips what is already settled, so only the
articles being regenerated cost anything, and the index comes out
complete. A partial run with a fresh log would write an index listing
only that run's articles.

### `batch_status.py`

```
python3 batch_status.py ~/tts/batch_results.jsonl [total_articles]
```

Progress of a running or finished batch, read from its log. Safe to run
against a live run: it only reads, and a partially written last line is
skipped. The optional `[total_articles]` adds a projected-remaining
estimate.

### `asr_wer_eval.py` + `Dockerfile.asreval`

See [Audio quality evaluation](#audio-quality-evaluation-asr-round-trip)
above. ([T433923](https://phabricator.wikimedia.org/T433923))

```
docker build -f scripts/Dockerfile.asreval \
    --build-arg BASE_IMAGE=<current service image> \
    -t tts-asr-eval .
docker run --rm --entrypoint python3 \
    -e TTS_GEN_S3_ENDPOINT -e TTS_GEN_S3_BUCKET \
    -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
    -e HF_HOME=/tmp/hf-cache \
    tts-asr-eval scripts/asr_wer_eval.py
```

Two pinned datasets live beside the script.
`scripts/eval_articles_shakedown.json` (Earth + Władysław II Jagiełło,
~50 sections) is the quick set for instrument checks and before/after
tests of single fixes. `scripts/eval_articles_benchmark.json`
(30 articles, 436 sections, chosen from the committed corpus scan to
cover defect-prone content: non-English names, designations, charts,
coordinates, plus plain-English controls) is the standing benchmark;
its first baseline is mean WER 5.3% under ruleset 2026.08.04 (T433923),
and every future generation version is compared against it. Both pin
exact revisions so a re-run is a paired comparison. Do not refresh the
pins: that breaks pairing with every recorded baseline.

### `derive_fold_set.py`

Regenerates and re-verifies `_UNREADABLE_LATIN` in `tts_generator/text.py`
— the Latin characters espeak cannot pronounce, which the generator folds
to ASCII before synthesis ([T438647](https://phabricator.wikimedia.org/T438647)).
It phonemizes every Latin codepoint through kokoro-onnx and lists the ones
espeak spells out, so an espeak or kokoro upgrade surfaces as a diff to
review rather than a silent change in pronunciation.

It runs inside the **tts model-server image** — the only image with espeak
and kokoro-onnx (the generator image has neither):

```
docker run --rm --user root -v "$(pwd)":/mnt \
  --entrypoint python3 \
  docker-registry.wikimedia.org/.../tts:<tag> /mnt/derive_fold_set.py
```

It prints the set as a Python literal and exits non-zero if it differs
from what the generator currently carries.
