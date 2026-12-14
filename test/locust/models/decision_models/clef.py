"""Load test for the Clef decision model server.

The test sends the T440223 example requests to the KServe v1 endpoint.
It rotates through the noul, choice and score questions.

    MODEL=decision_models locust --host https://inference.svc.eqiad.wmnet:30443

The examples are short, about 150 input tokens. To test long inputs, add
fictional wikitext to each state until the request has about N input tokens:

    MODEL=decision_models locust --input-tokens 12000

To test the image path, attach generated PNG images, 640 px wide. --images
sets the number of images in an image request (1 to 4, the server
MAX_IMAGES). --image-height sets their height (default 480). --image-share
sets the fraction of requests with images. The other requests are text only,
so one run mixes text and image requests in the same vLLM batches:

    MODEL=decision_models locust --input-tokens 8000 --images 2 --image-share 0.5

The server scales each image to 640 px wide, but it does not limit the
height. A taller image gives more image tokens: about 20 tokens for each 32 px
of height, so 640x480 gives about 300 tokens and a 640x853 portrait about 540.

The model takes at most 16,384 tokens (MAX_MODEL_LEN in model.py), images
included. The server cuts a longer state without an error, so the test refuses
an --input-tokens and --images combination that does not fit. The report at
the end shows the real token counts and how many requests the server cut.

clef-flash runs only on ml-serve-eqiad, so the staging host in locust.conf
does not work. A local server ignores the Host header, but it uses the
model.py default name:

    MODEL=decision_models MODEL_NAME=clef-flash locust --host http://localhost:8080 -u 8
"""

import base64
import itertools
import os
import random
import struct
import zlib

from locust import FastHttpUser, constant, events, task

EDIT = (
    "Edit replaced the article lead with promotional language "
    "and removed three citations."
)

# These are the request bodies from the T440223 examples.
TEXT_BODIES = [
    {
        "state": EDIT,
        "questions": {
            "revert": {"type": "noul", "instructions": "Should this edit be reverted?"}
        },
    },
    {
        "state": (
            "Article about a local restaurant, written by its owner, "
            "with no independent sources."
        ),
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "What should happen to this article?",
                "criteria": {
                    "keep": "Notable enough and fixable by editing.",
                    "improve": "Needs sources and a neutral rewrite before it can stay.",
                    "delete": "Not notable and unlikely to become so.",
                },
            }
        },
    },
    {
        "state": EDIT,
        "questions": {
            "severity": {
                "type": "score",
                "instructions": "How severe is this edit?",
                "criteria": ["Minor", "Moderate", "Severe"],
            }
        },
    },
]

# This is one paragraph of fictional wikitext. Wikitext gives about 3.4
# characters per token, so 12,000 tokens use about 41,000 characters. The
# server refuses a state above MAX_STATE_CHARS (default 60,000).
FILLER_PARAGRAPH = (
    "'''Market Square Kitchen''' is a restaurant in the old town of [[Northbridge]]. "
    "It opened in 1998 in a former bakery on the north side of the [[market square]]."
    "<ref>{{cite news |title=New kitchen for the old bakery |work=Northbridge Gazette "
    "|date=14 March 1998 |page=7}}</ref> The dining room seats about 40 guests, and "
    "the menu follows [[regional cuisine]] with modern touches.<ref>{{cite web "
    "|url=https://example.org/menu |title=Menu |access-date=2 June 2017}}</ref> "
    "The building dates from c. 1885 and was renovated in 2011, when the kitchen "
    "moved to the ground floor.\n\n== History ==\n"
    "The owner held cooking classes from 2003 to 2009, a monthly wine evening, and a "
    "summer festival ({{circa|2012}}–2019) for the neighbourhood."
    '<ref name="gazette2017"/>'
)
# The clef-flash tokenizer gives 222 tokens for one paragraph and its separator.
FILLER_PARAGRAPH_TOKENS = 222
# The prompt template, the questions and the short state give about 150 tokens.
BASE_TOKENS = 150

# The server refuses a state above MAX_STATE_CHARS (default 60,000).
MAX_STATE_CHARS = 60000
# MAX_MODEL_LEN in model.py. A request with more tokens is cut to this length.
MAX_MODEL_LEN = 16384
# MAX_IMAGES in model.py (default 4).
MAX_IMAGES = 4

# The server scales images to 640 px wide (DEFAULT_MAX_IMAGE_WIDTH), so the
# test sends this width.
IMAGE_WIDTH = 640
DEFAULT_IMAGE_HEIGHT = 480
# The vision encoder gives one token for each block of 32x32 px, and two
# more tokens mark the start and the end of the image. A 640x480 image gave
# 302 tokens on Lift Wing (T448702), which agrees with this.
IMAGE_BLOCK_PIXELS = 32
IMAGE_MARKER_TOKENS = 2
# The size check adds this margin to the image estimate. The server cuts a
# request above MAX_MODEL_LEN without an error, so a low estimate is worse
# than a high one. The report shows the real count from the server.
IMAGE_TOKEN_MARGIN = 1.05
IMAGE_COLOURS = [(220, 30, 30), (30, 180, 60), (30, 60, 220)]
IMAGE_STATE_PREFIX = "An editor added these images to the article.\n\n"

# The server returns the real token count. The test reports it at the end,
# with one line for text requests and one for image requests.
_input_tokens = {
    kind: {"requests": 0, "total": 0, "min": None, "max": None, "cut": 0}
    for kind in ("text", "image")
}


@events.init_command_line_parser.add_listener
def _add_arguments(parser):
    parser.add_argument(
        "--input-tokens",
        type=int,
        default=0,
        env_var="CLEF_BENCH_INPUT_TOKENS",
        help=(
            "Approximate input tokens per request. The test adds fictional "
            "wikitext to each state. The server truncates above 16,384 "
            "tokens. Default 0 sends the short examples."
        ),
    )
    parser.add_argument(
        "--images",
        type=int,
        default=0,
        env_var="CLEF_BENCH_IMAGES",
        help=(
            f"Generated images, {IMAGE_WIDTH} px wide, in each image request, "
            f"0 to {MAX_IMAGES}. Default 0 sends text only."
        ),
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=DEFAULT_IMAGE_HEIGHT,
        env_var="CLEF_BENCH_IMAGE_HEIGHT",
        help=(
            f"The height of each image in px. Default {DEFAULT_IMAGE_HEIGHT}. "
            "Use 853 for a 3:4 portrait. A taller image gives more tokens."
        ),
    )
    parser.add_argument(
        "--image-share",
        type=float,
        default=1.0,
        env_var="CLEF_BENCH_IMAGE_SHARE",
        help=(
            "The fraction of requests with images, 0 to 1, when --images is "
            "above 0. Default 1 attaches images to every request."
        ),
    )


def pad_body(body: dict, input_tokens: int) -> dict:
    """Add filler paragraphs to the state until the body has about input_tokens."""
    paragraphs = max(1, round((input_tokens - BASE_TOKENS) / FILLER_PARAGRAPH_TOKENS))
    filler = "\n\n".join([FILLER_PARAGRAPH] * paragraphs)
    return {**body, "state": f"{body['state']}\n\nArticle wikitext:\n\n{filler}"}


def image_tokens(image_height: int) -> int:
    """Return the estimated tokens for one image, without the margin."""
    columns = -(-IMAGE_WIDTH // IMAGE_BLOCK_PIXELS)
    rows = -(-image_height // IMAGE_BLOCK_PIXELS)
    return columns * rows + IMAGE_MARKER_TOKENS


def check_request_size(input_tokens: int, image_count: int, image_height: int) -> None:
    """Refuse a request size that the server would cut or refuse.

    The server cuts a request above MAX_MODEL_LEN without an error, so the
    test would measure a shorter request than the one it reports.
    """
    if not 0 <= image_count <= MAX_IMAGES:
        raise ValueError(f"--images must be 0 to {MAX_IMAGES}, not {image_count}.")
    if image_height < 1:
        raise ValueError(f"--image-height must be 1 or more, not {image_height}.")
    text_tokens = max(input_tokens, BASE_TOKENS)
    all_image_tokens = round(
        image_count * image_tokens(image_height) * IMAGE_TOKEN_MARGIN
    )
    estimated_tokens = text_tokens + all_image_tokens
    if estimated_tokens > MAX_MODEL_LEN:
        max_text_tokens = MAX_MODEL_LEN - all_image_tokens
        advice = f"Use --input-tokens {max_text_tokens} or less."
        if max_text_tokens < BASE_TOKENS:
            advice = "Use fewer or shorter images."
        raise ValueError(
            f"--input-tokens {input_tokens} with {image_count} images of "
            f"{IMAGE_WIDTH}x{image_height} is about {estimated_tokens} tokens, "
            f"over MAX_MODEL_LEN {MAX_MODEL_LEN}. {advice}"
        )
    if input_tokens > 0:
        longest_state = max(
            len(pad_body(body, input_tokens)["state"]) for body in TEXT_BODIES
        )
        if longest_state + len(IMAGE_STATE_PREFIX) > MAX_STATE_CHARS:
            raise ValueError(
                f"--input-tokens {input_tokens} makes a state of "
                f"{longest_state} characters, over MAX_STATE_CHARS "
                f"{MAX_STATE_CHARS}."
            )


def make_png(rgb: tuple[int, int, int], image_height: int) -> bytes:
    """Make a PNG in one colour, with random pixels in the first row.

    The random row makes each image different, so the vLLM caches cannot
    keep it.
    """
    noise_row = b"\x00" + os.urandom(IMAGE_WIDTH * 3)
    colour_row = b"\x00" + bytes(rgb) * IMAGE_WIDTH
    raw_pixels = noise_row + colour_row * (image_height - 1)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    header = struct.pack(">IIBBBBB", IMAGE_WIDTH, image_height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw_pixels))
        + chunk(b"IEND", b"")
    )


def add_images(body: dict, image_count: int, image_height: int) -> dict:
    """Return a copy of the body with image_count new images.

    clef-flash reads bare base64. It refuses a data: URL.
    """
    images = []
    for _ in range(image_count):
        png = make_png(random.choice(IMAGE_COLOURS), image_height)
        images.append(base64.b64encode(png).decode("ascii"))
    return {**body, "state": IMAGE_STATE_PREFIX + body["state"], "images": images}


def record_input_tokens(kind: str, tokens: int) -> None:
    stats = _input_tokens[kind]
    stats["requests"] += 1
    stats["total"] += tokens
    stats["min"] = tokens if stats["min"] is None else min(stats["min"], tokens)
    stats["max"] = tokens if stats["max"] is None else max(stats["max"], tokens)
    # A request at the limit was probably cut by the server.
    if tokens >= MAX_MODEL_LEN:
        stats["cut"] += 1


class ClefFlash(FastHttpUser):
    # The test measures the capacity of the service, so users do not wait.
    # Set the load with the user count.
    wait_time = constant(0)
    # The transformers server runs one request at a time. With many users and
    # long inputs, a request can wait in the queue for longer than the
    # default 60 s timeout.
    network_timeout = 600.0

    def on_start(self):
        self.model_name = os.environ.get("MODEL_NAME", "llm-clef-flash")
        hostname = os.environ.get("HOST", "llm-clef-flash")
        namespace = os.environ.get("NS", "llm")
        self.endpoint_url = f"/v1/models/{self.model_name}:predict"
        self.headers = {
            "Content-Type": "application/json",
            "Host": f"{hostname}.{namespace}.wikimedia.org",
        }
        options = self.environment.parsed_options
        input_tokens = options.input_tokens
        self.image_count = options.images
        self.image_height = options.image_height
        self.image_share = options.image_share
        if not 0 <= self.image_share <= 1:
            raise ValueError(f"--image-share must be 0 to 1, not {self.image_share}.")
        check_request_size(input_tokens, self.image_count, self.image_height)
        bodies = TEXT_BODIES
        # The short examples keep the plain endpoint as the request name, so
        # they match results/clef-flash_stats.csv. Long inputs get their own row.
        self.request_name = self.endpoint_url
        if input_tokens > 0:
            bodies = [pad_body(body, input_tokens) for body in TEXT_BODIES]
            self.request_name = f"{self.endpoint_url} [{input_tokens} tokens]"
        self.image_request_name = (
            f"{self.endpoint_url} [{max(input_tokens, BASE_TOKENS)} tokens, "
            f"{self.image_count} images {IMAGE_WIDTH}x{self.image_height}]"
        )
        self.bodies = itertools.cycle(bodies)

    @task
    def get_prediction(self):
        body = next(self.bodies)
        request_kind = "text"
        request_name = self.request_name
        if self.image_count and random.random() < self.image_share:
            body = add_images(body, self.image_count, self.image_height)
            request_kind = "image"
            request_name = self.image_request_name
        with self.client.post(
            self.endpoint_url,
            json=body,
            headers=self.headers,
            name=request_name,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                # After a connection error, the status is 0, the text is None
                # and the error holds the cause.
                text = (response.text or repr(response.error))[:120]
                response.failure(f"HTTP {response.status_code}: {text}")
                return
            try:
                result = response.json()
                answers = result["answers"]
            except (ValueError, KeyError, TypeError) as e:
                response.failure(f"unusable body: {e!r}")
                return
            if not answers:
                response.failure("empty answers")
                return
            response.success()
            tokens = (result.get("usage") or {}).get("input_tokens")
            if isinstance(tokens, int):
                record_input_tokens(request_kind, tokens)


@events.test_stop.add_listener
def _report(environment, **_kwargs):
    for kind, stats in _input_tokens.items():
        if not stats["requests"]:
            continue
        print(
            f"[clef] {kind} requests, input_tokens per request: mean "
            f"{stats['total'] / stats['requests']:.0f} (min {stats['min']}, "
            f"max {stats['max']}) over {stats['requests']} requests, "
            f"{stats['cut']} at the {MAX_MODEL_LEN} limit (cut by the server). "
            "Counted per worker process."
        )
