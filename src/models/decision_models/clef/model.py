import asyncio
import base64
import binascii
import io
import json
import logging
import os
import sys
import threading
import time
import uuid
import warnings
from pathlib import Path

import kserve
import torch
from kserve.errors import InferenceError, InvalidInput
from PIL import Image

logging.basicConfig(level=kserve.constants.KSERVE_LOGLEVEL)

# Clef is not an AutoModelForCausalLM. The release is a Qwen backbone plus a
# separate joint schema head, loaded by `joint_schema_model.py`, which ships
# with the weights. vLLM runs the backbone and returns the last hidden state of
# every token. The vendor head then runs on those hidden states in torch. The
# vendor module also builds the prompt and formats the answers, so this server
# follows its `systemone` and replaces only the backbone call.
# See https://huggingface.co/Cloudflare/clef-flash#jev--systemone-api
QUESTION_TYPES = ("noul", "choice", "score")

# The default `max_length` of `encode_record`. vLLM must accept the longest
# record that `encode_record` builds.
MAX_MODEL_LEN = 16384

# `encode_record` writes one run of this token for each image.
IMAGE_PAD_TOKEN = "<|image_pad|>"

# Downscaling to 640px wide costs nothing in answer quality and 1.73x less
# time. Measured on ML-Lab (MI210, gfx90a) with a 960x1279 Commons portrait:
# 960px 646ms, 640px 374ms, 480px 374ms, 320px 307ms, with the infobox verdict
# unchanged at every size and the largest drift 0.022 on a 0-1 probability.
# 480px and 640px cost the same because they land in the same vision tiling,
# so 640px is the most resolution available for the lower cost.
# LiftWing has MI300X, where these timings will differ; the ratios should hold.
DEFAULT_MAX_IMAGE_WIDTH = 640

# A base64 image arrives before anything can inspect it, so it is bounded by
# size first. 8 MiB encoded is far above a Commons thumbnail and far below
# what would trouble the pod's memory.
DEFAULT_MAX_IMAGE_BYTES = 8 * 1024 * 1024

# `encode_record` truncates the state to fit MAX_MODEL_LEN tokens, so an
# over-long state would be silently cut rather than refused. This bounds the
# state before it gets there. Four characters per token is the usual rough
# ratio for English, and the point is to refuse the obviously oversized rather
# than to count precisely.
DEFAULT_MAX_STATE_CHARS = 60000


def parse_bool(value: str) -> bool:
    """
    Parse a boolean environment variable.

    `distutils.util.strtobool` would do this, but distutils left the standard
    library in Python 3.12 and now resolves only through a setuptools shim, so
    using it makes the server depend on setuptools staying installed.
    """
    return value.strip().lower() in ("1", "true", "yes", "y", "on", "t")


def collapse_image_pads(input_ids: tuple[int, ...], image_pad_id: int) -> list[int]:
    """
    Keep one image pad token for each image.

    `encode_record` expands each image to the full run of pad tokens that the
    vision encoder fills. vLLM expands each pad token in a token prompt again,
    so vLLM must get one pad token for each image.
    """
    collapsed = []
    for token_id in input_ids:
        if token_id == image_pad_id and collapsed and collapsed[-1] == image_pad_id:
            continue
        collapsed.append(token_id)
    return collapsed


def positive_int(name: str, value: str) -> int:
    """
    Read a positive integer from the environment, failing at startup.

    A zero or negative bound would be accepted silently and then produce
    confusing failures per request, such as resizing an image to zero width.
    """
    try:
        parsed = int(value)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {value!r}") from e
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1, got {parsed}")
    return parsed


class ClefModel(kserve.Model):
    def __init__(
        self,
        name: str,
        model_path: str,
        device: str,
        max_images: int,
        max_questions: int,
        max_image_width: int,
        max_image_bytes: int,
        max_state_chars: int,
        warmup: bool,
        gpu_memory_utilization: float,
    ) -> None:
        super().__init__(name)
        self.name = name
        self.model_path = model_path
        self.device = device
        self.max_images = max_images
        self.max_questions = max_questions
        self.max_image_width = max_image_width
        self.max_image_bytes = max_image_bytes
        self.max_state_chars = max_state_chars
        self.warmup = warmup
        self.gpu_memory_utilization = gpu_memory_utilization
        # KServe calls `start_engine()` inside the server event loop when this
        # flag is True. The warmup runs there (see `start_engine`).
        self.engine = True
        self.vendor = None
        self.vllm_engine = None
        self.pooling_params = None
        self.head = None
        self.lm_head = None
        self.processor = None
        self.image_pad_id = None
        # vLLM batches the backbone passes of concurrent requests. The lock
        # holds only the head, so the head runs for one request at a time.
        # The head is small, so the lock costs little.
        self.inference_lock = threading.Lock()
        # The requests that vLLM runs now, by vLLM request ID. When the engine
        # dies, the server logs them. Then the log shows the batch at the time
        # of the failure. The entries hold sizes only, not request content.
        self.engine_requests: dict[str, dict] = {}
        self.engine_death_logged = False
        # vLLM raises this exception when its engine process is dead. load()
        # sets it, because the unit tests do not install vLLM.
        self.engine_dead_error: type[Exception] | None = None
        self.ready = False

    def load(self) -> None:
        """
        Load the Clef backbone into vLLM and the joint schema head into torch.

        The loader lives with the weights rather than in transformers, so the
        model directory goes on sys.path and `joint_schema_model` is imported
        from there. This runs vendor code in the server process, which is why
        the module is imported from the model path rather than pip installed.
        """
        try:
            # The GPU packages are imported here, so the unit tests do not
            # need them.
            from safetensors import safe_open
            from safetensors.torch import load_file
            from transformers import AutoProcessor
            from vllm import PoolingParams
            from vllm.config import PoolerConfig
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine
            from vllm.v1.engine.exceptions import EngineDeadError

            logging.info("Importing the release loader from %s...", self.model_path)
            if self.model_path not in sys.path:
                sys.path.insert(0, self.model_path)
            import joint_schema_model

            self.vendor = joint_schema_model
            self.engine_dead_error = EngineDeadError

            # vLLM starts first because at start it checks that its share of
            # the GPU memory is free. The head and lm_head use the rest.
            # `convert="embed"` with the `token_embed` task makes vLLM return
            # the last hidden state of every token instead of generated text.
            logging.info("Loading the backbone in vLLM...")
            self.vllm_engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(
                    model=self.model_path,
                    runner="pooling",
                    convert="embed",
                    pooler_config=PoolerConfig(task="token_embed"),
                    dtype="bfloat16",
                    max_model_len=MAX_MODEL_LEN,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    limit_mm_per_prompt={"image": self.max_images, "video": 0},
                    # vLLM never reads the prefix cache for a token_embed
                    # request, so the cache gives no reuse here. It also turns
                    # on the experimental Mamba "align" mode for the linear
                    # attention layers. In that mode, two or more long requests
                    # at the same time stop the engine.
                    enable_prefix_caching=False,
                )
            )
            # use_activation=False turns off the L2 normalisation. The head
            # then gets the raw hidden states, as it does with transformers.
            self.pooling_params = PoolingParams(
                task="token_embed", use_activation=False
            )

            # The same steps as the vendor `load_release_model`, without the
            # backbone.
            logging.info("Loading the joint schema head...")
            path = Path(self.model_path)
            head_config = json.loads((path / "joint_head_config.json").read_text())
            self.head = self.vendor.JointSchemaHead(**head_config)
            self.head.load_state_dict(
                load_file(path / "joint_head.safetensors"), strict=True
            )
            self.head = self.head.to(device=self.device, dtype=torch.bfloat16).eval()

            # The head uses lm_head rows as option token embeddings. vLLM does
            # not load lm_head for a pooling model, so this reads it from the
            # checkpoint shard that holds it.
            weight_map = json.loads(
                (path / "model.safetensors.index.json").read_text()
            )["weight_map"]
            with safe_open(
                path / weight_map["lm_head.weight"], framework="pt", device=self.device
            ) as shard:
                self.lm_head = shard.get_tensor("lm_head.weight").to(torch.bfloat16)

            self.processor = AutoProcessor.from_pretrained(path)
            self.image_pad_id = self.processor.tokenizer.convert_tokens_to_ids(
                IMAGE_PAD_TOKEN
            )

            self.ready = True
            logging.info("Model loaded successfully!")
        except Exception as e:
            error_message = f"Failed to load model. Reason: {e}"
            logging.critical(error_message)
            raise kserve.errors.ModelMissingError(error_message) from e

    async def start_engine(self) -> None:
        """
        Run the warmup inside the server event loop.

        The vLLM engine attaches to the first event loop that uses it, so the
        warmup cannot run inside `load()`, which runs before the server loop
        starts. KServe calls this method in the server loop because
        `self.engine` is True.

        The model stays ready during the warmup. KServe calls `load()` again
        for a request to a model that is not ready, so setting `ready` to False
        here would load a second engine.
        """
        if self.warmup:
            await self._warm_up()

    async def _warm_up(self) -> None:
        """
        Run one text request and one image request.

        A new input shape is compiled on first use, and the cost is large: on
        ML-Lab the first text request took 4.7s against 59ms warm, because
        Triton compiles its kernels on that request. Without this, the first
        real request after every deployment pays that.
        """
        warm_question = {"warm": {"type": "noul", "instructions": "Warm up."}}

        logging.info("Warming up the text path...")
        await self.predict(
            {"model": self.name, "state": "warmup", "questions": warm_question}
        )

        logging.info("Warming up the image path...")
        await self.predict(
            {
                "model": self.name,
                "state": "warmup",
                "images": [Image.new("RGB", (self.max_image_width, 480), "white")],
                "questions": warm_question,
            }
        )
        logging.info("Warmup complete.")

    def _decode_image(self, encoded: str, index: int) -> Image.Image:
        """
        Decode one base64 image and downscale it to the configured width.
        """
        if not isinstance(encoded, str):
            error_message = (
                f"Image at index {index} must be a base64 string, got "
                f"{type(encoded).__name__}."
            )
            logging.error(error_message)
            raise InvalidInput(error_message)

        if len(encoded) > self.max_image_bytes:
            error_message = (
                f"Image at index {index} is {len(encoded)} bytes encoded, "
                f"over the maximum of {self.max_image_bytes}."
            )
            logging.error(error_message)
            raise InvalidInput(error_message)

        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, TypeError, ValueError) as e:
            error_message = f"Image at index {index} is not valid base64: {e}"
            logging.error(error_message)
            raise InvalidInput(error_message) from e

        try:
            # Pillow only warns above MAX_IMAGE_PIXELS and raises above twice
            # that, so a small upload can still expand into hundreds of
            # megabytes: a 439 KiB PNG decodes to 12000x12000. Promoting the
            # warning to an error refuses those here.
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                image = Image.open(io.BytesIO(raw))
                image.load()
            image = image.convert("RGB")
        except Image.DecompressionBombWarning as e:
            error_message = f"Image at index {index} is too large to decode: {e}"
            logging.error(error_message)
            raise InvalidInput(error_message) from e
        except Exception as e:
            error_message = f"Image at index {index} could not be read: {e}"
            logging.error(error_message)
            raise InvalidInput(error_message) from e

        if image.size[0] > self.max_image_width:
            height = max(1, round(image.size[1] * self.max_image_width / image.size[0]))
            image = image.resize((self.max_image_width, height), Image.LANCZOS)

        return image

    def _validate_questions(self, questions: dict) -> None:
        """
        Check the question schema before it reaches the vendor code.
        """
        if not isinstance(questions, dict) or not questions:
            error_message = "'questions' must be a non-empty mapping of id to question."
            logging.error(error_message)
            raise InvalidInput(error_message)

        if len(questions) > self.max_questions:
            error_message = (
                f"{len(questions)} questions exceeds the maximum of "
                f"{self.max_questions}."
            )
            logging.error(error_message)
            raise InvalidInput(error_message)

        for question_id, question in questions.items():
            if not isinstance(question, dict):
                error_message = f"Question '{question_id}' must be an object."
                logging.error(error_message)
                raise InvalidInput(error_message)

            question_type = question.get("type")
            if question_type not in QUESTION_TYPES:
                error_message = (
                    f"Question '{question_id}' has type {question_type!r}; "
                    f"must be one of {', '.join(QUESTION_TYPES)}."
                )
                logging.error(error_message)
                raise InvalidInput(error_message)

            # A choice needs named options and a score needs ordered ones.
            # Without criteria the model has nothing to score against, and the
            # failure would otherwise surface inside the vendor code.
            criteria = question.get("criteria")
            if question_type == "choice" and (
                not isinstance(criteria, dict) or len(criteria) < 2
            ):
                error_message = (
                    f"Question '{question_id}' is a choice and needs "
                    "'criteria' as a mapping of at least two options."
                )
                logging.error(error_message)
                raise InvalidInput(error_message)

            if question_type == "score" and (
                not isinstance(criteria, list) or len(criteria) < 2
            ):
                error_message = (
                    f"Question '{question_id}' is a score and needs "
                    "'criteria' as a list of at least two options."
                )
                logging.error(error_message)
                raise InvalidInput(error_message)

    def preprocess(self, payload: dict, headers: dict[str, str] = None) -> dict:
        """
        Validate the payload and build a Jev/SystemOne request body.

        The payload is the SystemOne shape with one change: `images` are
        base64 strings rather than PIL images, because this arrives over HTTP.
        """
        if not isinstance(payload, dict):
            error_message = "Invalid payload format. Must be a JSON object."
            logging.error(error_message)
            raise InvalidInput(error_message)

        if "state" not in payload:
            error_message = "Invalid payload format. Must contain a 'state' field."
            logging.error(error_message)
            raise InvalidInput(error_message)

        if "questions" not in payload:
            error_message = "Invalid payload format. Must contain a 'questions' field."
            logging.error(error_message)
            raise InvalidInput(error_message)

        # Video is part of the SystemOne API but is not served here, and
        # ignoring the field silently would look like it had been used.
        if payload.get("videos"):
            error_message = "'videos' is not supported by this server."
            logging.error(error_message)
            raise InvalidInput(error_message)

        state = payload["state"]
        state_size = len(state if isinstance(state, str) else str(state))
        if state_size > self.max_state_chars:
            error_message = (
                f"'state' is {state_size} characters, over the maximum of "
                f"{self.max_state_chars}."
            )
            logging.error(error_message)
            raise InvalidInput(error_message)

        questions = payload["questions"]
        self._validate_questions(questions)

        body = {"model": self.name, "state": state, "questions": questions}

        encoded_images = payload.get("images") or []
        if not isinstance(encoded_images, list):
            error_message = "'images' must be a list of base64 encoded images."
            logging.error(error_message)
            raise InvalidInput(error_message)

        if len(encoded_images) > self.max_images:
            error_message = (
                f"{len(encoded_images)} images exceeds the maximum of "
                f"{self.max_images}."
            )
            logging.error(error_message)
            raise InvalidInput(error_message)

        if encoded_images:
            body["images"] = [
                self._decode_image(encoded, index)
                for index, encoded in enumerate(encoded_images)
            ]

        return body

    async def predict(self, inputs: dict, headers: dict[str, str] = None) -> dict:
        """
        Score every option of every question in a single forward pass.

        The steps are the vendor `systemone`, with the backbone call moved to
        vLLM. Async, and the CPU and torch work goes to a worker thread. KServe
        calls a sync `predict` directly from its async handler rather than
        through an executor, so a sync one would hold the event loop for the
        whole inference. Nothing else would run in that window, including the
        health and readiness probes, and under load that is enough to get a
        working pod restarted.
        """
        try:
            logging.info("Performing inference...")
            encoded = await asyncio.to_thread(
                self.vendor.encode_record,
                self.processor.tokenizer,
                inputs,
                max_length=MAX_MODEL_LEN,
                processor=self.processor,
            )
            hidden_states = await self._hidden_states(encoded, inputs.get("images"))
            return await asyncio.to_thread(self._score, inputs, encoded, hidden_states)
        except Exception as e:
            error_message = f"Error during inference: {e}"
            logging.error(error_message)
            raise InferenceError(error_message) from e

    async def _hidden_states(self, encoded, images: list | None):
        """
        Run the backbone in vLLM and return the last hidden state of each token.
        """
        prompt = {"prompt_token_ids": list(encoded.input_ids)}
        if images:
            prompt["prompt_token_ids"] = collapse_image_pads(
                encoded.input_ids, self.image_pad_id
            )
            prompt["multi_modal_data"] = {"image": images}

        request_id = uuid.uuid4().hex
        self.engine_requests[request_id] = {
            "input_tokens": len(encoded.input_ids),
            # The log must not stop a request, so an object without a size
            # gets None.
            "image_sizes": [getattr(image, "size", None) for image in images or []],
            "questions": len(encoded.questions),
            "start_time": time.monotonic(),
        }
        output = None
        try:
            async for output in self.vllm_engine.encode(
                prompt, self.pooling_params, request_id=request_id
            ):
                pass
        except Exception as e:
            if self.engine_dead_error and isinstance(e, self.engine_dead_error):
                self._log_engine_requests()
            raise
        finally:
            del self.engine_requests[request_id]

        # If vLLM ends the stream without an output, the token check below
        # fails with an AttributeError on None. This check gives a clear error.
        if output is None:
            raise InferenceError("vLLM returned no output for the request.")

        # The head finds each question and option by its token position. If
        # vLLM expands an image to a different number of tokens, every
        # position moves and the answers are wrong without an error. This
        # check makes that an error.
        if list(output.prompt_token_ids) != list(encoded.input_ids):
            raise InferenceError(
                "The vLLM prompt tokens do not match the encode_record tokens."
            )
        return output.outputs.data

    def _log_engine_requests(self) -> None:
        """
        Log the requests that were in vLLM when the engine died.

        A GPU fault stops the engine process without a Python traceback. This
        log shows which requests the engine ran at that time: their token
        counts, image sizes and question counts. It does not show the state
        text or the images.

        All the waiting requests get the error at the same time, so the server
        logs the list one time only. The first request runs this before any
        request removes its entry, so the list is complete. A request that
        arrives after the engine died fails at once, and it is in the list
        with a run time near zero.
        """
        if self.engine_death_logged:
            return
        self.engine_death_logged = True
        now = time.monotonic()
        request_lines = [
            f"  {request_id[:8]} input_tokens={request['input_tokens']} "
            f"images={len(request['image_sizes'])} "
            f"image_sizes={request['image_sizes']} "
            f"questions={request['questions']} "
            f"running={now - request['start_time']:.2f}s"
            for request_id, request in self.engine_requests.items()
        ]
        logging.critical(
            "The vLLM engine is dead. %d requests were in vLLM:\n%s",
            len(request_lines),
            "\n".join(request_lines),
        )

    def _score(self, inputs: dict, encoded, hidden_states) -> dict:
        """
        Run the joint schema head and build the SystemOne response.

        These are the steps of the vendor `systemone` after its backbone call.
        """
        with self.inference_lock, torch.inference_mode():
            input_ids = torch.tensor([encoded.input_ids], device=self.device)
            logits = self.head(
                hidden_states.to(device=self.device, dtype=torch.bfloat16).unsqueeze(0),
                input_ids,
                torch.ones_like(input_ids),
                [encoded],
                self.lm_head,
            )[0]
            answers = {
                question.question_id: self.vendor.systemone_answer(
                    inputs["questions"][question.question_id],
                    dict(
                        zip(
                            question.option_ids,
                            question_logits.float().softmax(-1).tolist(),
                        )
                    ),
                )
                for question, question_logits in zip(encoded.questions, logits)
            }
        return {
            "model": inputs["model"],
            "answers": answers,
            "usage": {"input_tokens": len(encoded.input_ids), "output_tokens": 0},
        }

    def postprocess(self, inputs: dict, headers: dict[str, str] = None) -> dict:
        """
        Return the SystemOne response unchanged.

        There is no text to parse: `answers` already holds a probability for
        every allowed option of every question, so reshaping it here would
        only hide information the caller asked for.
        """
        try:
            return {
                "model": inputs.get("model", self.name),
                "answers": inputs["answers"],
                "usage": inputs.get("usage"),
            }
        except KeyError as e:
            error_message = f"Error during post-processing: missing {e}"
            logging.error(error_message)
            raise InferenceError(error_message) from e


if __name__ == "__main__":
    model_name = os.environ.get("MODEL_NAME", "clef-flash")
    model_path = os.environ.get("MODEL_PATH", "/mnt/models")
    device = os.environ.get("DEVICE", "cuda")
    max_images = positive_int("MAX_IMAGES", os.environ.get("MAX_IMAGES", "4"))
    max_questions = positive_int("MAX_QUESTIONS", os.environ.get("MAX_QUESTIONS", "32"))
    max_image_width = positive_int(
        "MAX_IMAGE_WIDTH",
        os.environ.get("MAX_IMAGE_WIDTH", str(DEFAULT_MAX_IMAGE_WIDTH)),
    )
    max_image_bytes = positive_int(
        "MAX_IMAGE_BYTES",
        os.environ.get("MAX_IMAGE_BYTES", str(DEFAULT_MAX_IMAGE_BYTES)),
    )
    max_state_chars = positive_int(
        "MAX_STATE_CHARS",
        os.environ.get("MAX_STATE_CHARS", str(DEFAULT_MAX_STATE_CHARS)),
    )
    warmup = parse_bool(os.environ.get("WARMUP", "True"))
    # vLLM takes this share of the GPU memory. The head and lm_head need about
    # 3 GiB of the rest.
    gpu_memory_utilization = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))

    model = ClefModel(
        name=model_name,
        model_path=model_path,
        device=device,
        max_images=max_images,
        max_questions=max_questions,
        max_image_width=max_image_width,
        max_image_bytes=max_image_bytes,
        max_state_chars=max_state_chars,
        warmup=warmup,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    model.load()
    kserve.ModelServer().start([model])
