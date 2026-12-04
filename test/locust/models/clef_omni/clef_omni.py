"""Load test for Clef-Omni, served by native vLLM at /v1/systemone (T446314).

By default, the test sends requests to the copy in the experimental namespace,
not to a production service in the llm namespace:

    MODEL=clef_omni locust --host https://inference.svc.eqiad.wmnet:30443 -u 4 --category 20k

After the move to the llm namespace, set the names:

    NS=llm HOST=llm-clef-omni MODEL_NAME=llm-clef-omni MODEL=clef_omni locust ...

A local vLLM server (for example on ML-Lab) ignores the Host header:

    MODEL=clef_omni locust --host http://localhost:8000 -u 1 --category short

Each request has one category. Locust shows one row for each category and
question count, for example "/v1/systemone [20k 1q]":

    short   The three T440223 examples (about 150 tokens), as in the ClefFlash
            test, so the row compares with results/clef-flash_stats.csv.
    2k ...  Different fictional articles from data/cope_b_synthetic.json,
    60k     joined until the state has about this many tokens.
    image   One generated PNG as a data: URL and a short state.
    mixed   All categories in one run, with the weights in MIXED_REQUESTS.

Use one category per run for the main results and for tuning. A mixed run
shows how long requests in the same batch slow down short requests.

vLLM caches prompt prefixes by default. Each state starts with a unique line,
so the cache cannot keep a full prompt.
"""

from __future__ import annotations

import base64
import json
import os
import random
import struct
import zlib

from locust import FastHttpUser, constant, events, task

DATA_FILE = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "cope_b_synthetic.json"
)

# Clef-Omni accepts at most 64 questions in one request.
MAX_QUESTIONS = 64

# On ML-Lab, wikitext gave about 3.1 characters per token with the
# Clef-Omni tokenizer.
CHARS_PER_TOKEN = 3.1
TEXT_CATEGORY_TOKENS = {"2k": 2000, "8k": 8000, "20k": 20000, "60k": 60000}
CATEGORIES = ("short", *TEXT_CATEGORY_TOKENS, "image")

# The weights of the mixed run: (category, questions, weight). These are a
# guess. Change them when we know the real traffic.
MIXED_REQUESTS = [
    ("short", 1, 30),
    ("2k", 1, 25),
    ("8k", 1, 15),
    ("20k", 1, 10),
    ("60k", 1, 3),
    ("2k", MAX_QUESTIONS, 10),
    ("image", 1, 7),
]

EDIT = (
    "Edit replaced the article lead with promotional language "
    "and removed three citations."
)

# These are the T440223 examples. ClefFlash sends the same bodies.
SHORT_EXAMPLES = [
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

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
IMAGE_COLOURS = {"red": (220, 30, 30), "green": (30, 180, 60), "blue": (30, 60, 220)}
IMAGE_QUESTION_ID = "is_red"
IMAGE_QUESTION = {"type": "noul", "instructions": "Is the image mostly red?"}

# The input tokens and the label matches for each row, per worker process.
_row_stats: dict[str, dict] = {}


@events.init_command_line_parser.add_listener
def _add_arguments(parser):
    parser.add_argument(
        "--category",
        choices=[*CATEGORIES, "mixed"],
        default="mixed",
        env_var="CLEF_OMNI_CATEGORY",
        help="The request category. Default mixed sends all categories.",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=1,
        env_var="CLEF_OMNI_QUESTIONS",
        help=(
            f"Questions per request, 1 to {MAX_QUESTIONS}. A mixed run "
            "ignores this and uses MIXED_REQUESTS."
        ),
    )


def policy_question(policy_text: str) -> dict:
    """Make a noul question from the title and the purpose of a cope-b policy."""
    lines = policy_text.splitlines()
    title = lines[0].lstrip("# ").strip()
    purpose_lines = []
    in_purpose = False
    for line in lines[1:]:
        if line.startswith("## "):
            if in_purpose:
                break
            in_purpose = line.strip() == "## Purpose"
            continue
        if in_purpose:
            purpose_lines.append(line)
    purpose = " ".join(" ".join(purpose_lines).split())
    return {
        "type": "noul",
        "instructions": (
            f"Does this content violate the policy '{title}'? The policy: {purpose}"
        ),
    }


def load_dataset() -> tuple[list[dict], dict[str, dict]]:
    """Return the cope-b articles and one noul question for each policy."""
    with open(DATA_FILE) as f:
        dataset = json.load(f)
    policy_questions = {
        policy_id: policy_question(text)
        for policy_id, text in dataset["policies"].items()
    }
    return dataset["samples"], policy_questions


def make_png(rgb: tuple[int, int, int]) -> bytes:
    """Make a PNG in one colour, with random pixels in the first row.

    The random row makes each image different, so the vLLM caches cannot
    keep it.
    """
    noise_row = b"\x00" + os.urandom(IMAGE_WIDTH * 3)
    colour_row = b"\x00" + bytes(rgb) * IMAGE_WIDTH
    raw_pixels = noise_row + colour_row * (IMAGE_HEIGHT - 1)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    header = struct.pack(">IIBBBBB", IMAGE_WIDTH, IMAGE_HEIGHT, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw_pixels))
        + chunk(b"IEND", b"")
    )


def unique_line() -> str:
    return f"Revision ID: {random.randint(10**8, 10**9 - 1)}\n\n"


def record_row(row_name: str, input_tokens, label_match) -> None:
    stats = _row_stats.setdefault(
        row_name,
        {"requests": 0, "tokens": [], "labelled": 0, "label_matches": 0},
    )
    stats["requests"] += 1
    if isinstance(input_tokens, int):
        stats["tokens"].append(input_tokens)
    if label_match is not None:
        stats["labelled"] += 1
        stats["label_matches"] += int(label_match)


class ClefOmni(FastHttpUser):
    # The test measures the capacity of the service, so users do not wait.
    # Set the load with the user count.
    wait_time = constant(0)
    # A 60k-token request takes about 30 s with no other load, and longer in
    # the queue under load.
    network_timeout = 600.0

    def on_start(self):
        self.model_name = os.environ.get("MODEL_NAME", "clef-omni")
        hostname = os.environ.get("HOST", "clef-omni")
        namespace = os.environ.get("NS", "experimental")
        self.endpoint_url = "/v1/systemone"
        self.headers = {
            "Content-Type": "application/json",
            "Host": f"{hostname}.{namespace}.wikimedia.org",
        }
        options = self.environment.parsed_options
        if not 1 <= options.questions <= MAX_QUESTIONS:
            raise ValueError(
                f"--questions must be 1 to {MAX_QUESTIONS}, not {options.questions}."
            )
        if options.category == "mixed":
            self.request_kinds = [(c, q) for c, q, _ in MIXED_REQUESTS]
            self.request_weights = [w for _, _, w in MIXED_REQUESTS]
        else:
            self.request_kinds = [(options.category, options.questions)]
            self.request_weights = [1]
        self.articles, self.policy_questions = load_dataset()
        # The policy questions and the T440223 questions, in a fixed order.
        self.question_pool = list(self.policy_questions.items()) + [
            next(iter(example["questions"].items())) for example in SHORT_EXAMPLES
        ]

    def make_questions(self, first_id: str, first_question: dict, count: int) -> dict:
        """Return count questions. The first one is first_question.

        The other questions come from the pool in turn. Above the pool size, a
        number makes each question ID unique.
        """
        questions = {first_id: first_question}
        pool = [(qid, q) for qid, q in self.question_pool if qid != first_id]
        index = 0
        while len(questions) < count:
            qid, question = pool[index % len(pool)]
            repeat = index // len(pool)
            questions[qid if repeat == 0 else f"{qid}_{repeat + 1}"] = question
            index += 1
        return questions

    def make_body(
        self, category: str, question_count: int
    ) -> tuple[dict, str, bool | None]:
        """Return the request body, the first question ID and its label.

        The label is None when the test cannot know the correct answer.
        """
        if category == "short":
            example = random.choice(SHORT_EXAMPLES)
            first_id, first_question = next(iter(example["questions"].items()))
            body = {"state": unique_line() + example["state"]}
            label = None
        elif category == "image":
            colour = random.choice(list(IMAGE_COLOURS))
            png = make_png(IMAGE_COLOURS[colour])
            first_id, first_question = IMAGE_QUESTION_ID, IMAGE_QUESTION
            body = {
                "state": unique_line() + "An editor added this image to an article.",
                "images": [
                    "data:image/png;base64," + base64.b64encode(png).decode("ascii")
                ],
            }
            label = colour == "red"
        else:
            target_chars = TEXT_CATEGORY_TOKENS[category] * CHARS_PER_TOKEN
            shuffled_articles = random.sample(self.articles, len(self.articles))
            chosen_articles = []
            total_chars = 0
            for article in shuffled_articles:
                chosen_articles.append(article)
                total_chars += len(article["content"])
                if total_chars >= target_chars:
                    break
            first_article = chosen_articles[0]
            first_id = first_article["policy_id"]
            first_question = self.policy_questions[first_id]
            body = {
                "state": unique_line()
                + "\n\n".join(article["content"] for article in chosen_articles)
            }
            # The label is for one article only. A state with more articles
            # can also break the policy in another article.
            label = None
            if len(chosen_articles) == 1:
                label = first_article["has_violation"]
        body["model"] = self.model_name
        body["questions"] = self.make_questions(
            first_id, first_question, question_count
        )
        return body, first_id, label

    @task
    def get_decision(self):
        category, question_count = random.choices(
            self.request_kinds, weights=self.request_weights
        )[0]
        body, first_id, label = self.make_body(category, question_count)
        row_name = f"{self.endpoint_url} [{category} {question_count}q]"
        with self.client.post(
            self.endpoint_url,
            json=body,
            headers=self.headers,
            name=row_name,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                # The text is None after a connection error.
                text = (response.text or "")[:120]
                response.failure(f"HTTP {response.status_code}: {text}")
                return
            try:
                result = response.json()
                answers = result["answers"]
                answer_count = len(answers)
                p_yes = answers[first_id].get("noul")
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                response.failure(f"unusable body: {e!r}")
                return
            if answer_count != len(body["questions"]):
                response.failure(
                    f"{answer_count} answers for {len(body['questions'])} questions"
                )
                return
            response.success()
            label_match = None
            if label is not None and isinstance(p_yes, (int, float)):
                label_match = (p_yes >= 0.5) == label
            input_tokens = (result.get("usage") or {}).get("input_tokens")
            record_row(row_name, input_tokens, label_match)


@events.test_stop.add_listener
def _report(environment, **_kwargs):
    if not _row_stats:
        return
    print("[clef-omni] Counted per worker process.")
    for row_name, stats in sorted(_row_stats.items()):
        tokens = stats["tokens"]
        line = f"[clef-omni] {row_name}: {stats['requests']} requests"
        if tokens:
            line += (
                f", input_tokens mean {sum(tokens) / len(tokens):.0f}"
                f" (min {min(tokens)}, max {max(tokens)})"
            )
        if stats["labelled"]:
            line += f", labels matched {stats['label_matches']}/{stats['labelled']}"
        print(line)
