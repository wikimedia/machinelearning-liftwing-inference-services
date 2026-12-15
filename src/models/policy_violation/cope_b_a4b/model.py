import logging
import math
import os
import time
import uuid
from distutils.util import strtobool

import kserve
from kserve.errors import InferenceError, InvalidInput
from vllm.sampling_params import RequestOutputKind, SamplingParams

logging.basicConfig(level=kserve.constants.KSERVE_LOGLEVEL)

# Number of top-token logprobs to request for the generated position. CoPE-B
# emits a single 0/1 token, so both classes are virtually always in the top
# few; 20 is a generous margin to ensure both "0" and "1" appear.
LOGPROBS_TOP_K = 20

# Scheduler limits for the async engine. vLLM 0.22.1 picks its defaults by the
# usage context: the offline `LLM` class this server used before gets 16384
# tokens per step and 1024 sequences on MI300X, but
# `AsyncLLMEngine.from_engine_args()` runs in the engine context, which has no
# entry and falls back to 2048 and 128 (vllm/engine/arg_utils.py). A CoPE-B
# prompt is about 2,500 tokens, so 2048 would fit less than one prompt per
# step and leave nothing to batch. These defaults keep the old values; the
# environment variables below can tune them without a new image.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 16384
DEFAULT_MAX_NUM_SEQS = 1024

# A short request run once at start-up, so the first real request does not pay
# for kernel compilation.
WARMUP_PAYLOAD = {"policy": "Warm up.", "content": "Warm up."}

# CoPE-B prompt body. Unlike CoPE-A, there is NO "INSTRUCTIONS" header and NO
# "ANSWER" footer: the Gemma-4 chat template's role markers replace them. This
# string is passed as the user-turn content and rendered via the chat template.
PROMPT_TEMPLATE = """\
Examine the given POLICY and determine if the given CONTENT meets the criteria \
for ANY of the LABELS. Answer "1" if yes, and "0" if no.


POLICY
======

{policy}


CONTENT
=======

{content}
"""


class CoPEBModel(kserve.Model):
    def __init__(
        self,
        name: str,
        model_path: str,
        trust_remote_code: bool,
        dtype: str,
        quantization: str,
        max_model_len: int,
        disable_log_stats: bool,
        max_num_batched_tokens: int = DEFAULT_MAX_NUM_BATCHED_TOKENS,
        max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
        warmup: bool = True,
    ) -> None:
        super().__init__(name)
        self.name = name
        self.model_path = model_path
        self.trust_remote_code = trust_remote_code
        self.dtype = dtype
        self.quantization = quantization
        self.max_model_len = max_model_len
        self.disable_log_stats = disable_log_stats
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.warmup = warmup
        # KServe calls `start_engine()` inside the server event loop when this
        # flag is True, and `stop_engine()` when the model is unloaded. That
        # is why the vLLM engine is stored as `vllm_engine`, not `engine`.
        self.engine = True
        self.vllm_engine = None
        self.chat_params = None
        self.ready = False

    def load(self) -> None:
        """Load the async vLLM engine with the CoPE-B-A4B model."""
        try:
            # The GPU packages are imported here, so the unit tests do not
            # need them.
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.engine.async_llm_engine import AsyncLLMEngine
            from vllm.renderers import ChatParams

            logging.info("Loading vLLM model...")
            self.vllm_engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(
                    model=self.model_path,
                    trust_remote_code=self.trust_remote_code,
                    dtype=self.dtype,
                    max_model_len=self.max_model_len,
                    quantization=self.quantization,
                    served_model_name=self.name,
                    disable_log_stats=self.disable_log_stats,
                    max_num_batched_tokens=self.max_num_batched_tokens,
                    max_num_seqs=self.max_num_seqs,
                )
            )

            # The same chat settings `LLM.chat()` uses (vllm/entrypoints/
            # offline_utils.py). Rendering with them through the engine's own
            # renderer gives the same prompt tokens as before: vLLM picks the
            # chat template and its content format, and Gemma 4 sets
            # add_special_tokens=False, because the template already adds BOS.
            self.chat_params = ChatParams(
                chat_template=None,
                chat_template_content_format="auto",
                chat_template_kwargs={
                    "add_generation_prompt": True,
                    "continue_final_message": False,
                    "tools": None,
                    "tokenize": False,
                },
            )

            self.ready = True
            logging.info("Model loaded successfully!")
        except Exception as e:
            error_message = f"Failed to load model. Reason: {e}"
            logging.critical(error_message)
            raise kserve.errors.ModelMissingError(error_message)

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
            logging.info("Warming up...")
            start = time.perf_counter()
            await self.predict(self.preprocess(dict(WARMUP_PAYLOAD)))
            logging.info("Warmup done in %.1f s.", time.perf_counter() - start)

    def stop_engine(self) -> None:
        """Shut the vLLM engine down when KServe unloads the model."""
        if self.vllm_engine is not None:
            self.vllm_engine.shutdown()
        self.ready = False

    def preprocess(self, payload: dict, headers: dict[str, str] = None) -> dict:
        """Validate the payload and build the CoPE-B chat conversation."""
        if "content" not in payload:
            raise InvalidInput(
                "Invalid payload format. Must contain a 'content' field."
            )

        if "policy" not in payload:
            raise InvalidInput("Invalid payload format. Must contain a 'policy' field.")

        content = payload["content"]
        policy = payload["policy"]
        max_tokens = int(payload.get("max_tokens", 1))
        temperature = float(payload.get("temperature", 0.0))

        # CoPE-B is a binary classifier that emits a single 0/1 token, so a small
        # max_tokens is expected; the upper bound is a generous safety cap.
        if not 0 < max_tokens <= 256:
            raise InvalidInput(
                f"'max_tokens' must be between 1 and 256, got {max_tokens}."
            )

        if not 0.0 <= temperature <= 2.0:
            raise InvalidInput(
                f"'temperature' must be between 0.0 and 2.0, got {temperature}."
            )

        prompt = PROMPT_TEMPLATE.format(policy=policy, content=content)

        # CoPE-B requires the Gemma-4 chat template: the prompt is a user turn
        # and the verdict comes back as the assistant turn. `predict` renders
        # this messages list with the model's chat template (the role markers
        # that replace CoPE-A's INSTRUCTIONS/ANSWER text), unlike the CoPE-A
        # server which raw-concatenates its prompt.
        # See: https://huggingface.co/zentropi-ai/cope-b-a4b#1-cope-b-uses-the-gemma-4-chat-template
        messages = [{"role": "user", "content": prompt}]

        # Request top-k logprobs so postprocess can derive the class
        # probabilities from the verdict token. These probabilities are only
        # meaningful for a deterministic verdict, i.e. temperature == 0.0
        # (greedy). vLLM SamplingParams.logprobs (returns top-k token logprobs
        # per position): https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html
        # FINAL_ONLY makes the async engine yield the finished output once,
        # instead of one partial output per generated token.
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            logprobs=LOGPROBS_TOP_K,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )

        return {
            "messages": messages,
            "sampling_params": sampling_params,
        }

    async def predict(self, inputs: dict, headers: dict[str, str] = None) -> dict:
        """
        Perform inference using vLLM.

        Async, so that the event loop stays free while the engine works.
        KServe calls a sync `predict` directly from its async handler rather
        than through an executor, so a sync one would hold the event loop for
        the whole inference: one request at a time, and no health or readiness
        probes in that window. With an async `predict`, concurrent requests
        reach the engine together, and vLLM batches them.
        """
        try:
            logging.info("Performing inference...")

            # Render and tokenize the conversation the way `LLM.chat()` did,
            # off the event loop. vLLM recommends passing these outputs to
            # `generate()` (vllm/v1/engine/async_llm.py).
            renderer = self.vllm_engine.renderer
            _, (engine_input,) = await renderer.render_chat_async(
                [inputs["messages"]],
                self.chat_params,
                renderer.default_chat_tok_params,
            )

            # Every request needs its own id: vLLM rejects a duplicate.
            output = None
            async for output in self.vllm_engine.generate(
                engine_input,
                inputs["sampling_params"],
                request_id=uuid.uuid4().hex,
            ):
                pass

            if output is None:
                raise RuntimeError("vLLM returned no output.")

            completion = output.outputs[0]
            generated_text = completion.text.strip()

            # logprobs is a list with one entry per generated token. CoPE-B
            # generates a single verdict token, so the first position holds the
            # class logprobs: {token_id: Logprob(logprob=..., decoded_token=...)}.
            # vLLM output object (CompletionOutput.logprobs / Logprob):
            # https://docs.vllm.ai/en/latest/api/vllm/outputs.html
            first_token_logprobs = (
                completion.logprobs[0] if completion.logprobs else None
            )

            # Extract the logprob for the "0" and "1" tokens, if present. These
            # are used internally to compute p_safe / p_violation; the raw
            # logprobs are not returned in the response.
            logprob_0 = None
            logprob_1 = None
            if first_token_logprobs:
                for logprob_obj in first_token_logprobs.values():
                    token = (logprob_obj.decoded_token or "").strip()
                    if token == "0":
                        logprob_0 = logprob_obj.logprob
                    elif token == "1":
                        logprob_1 = logprob_obj.logprob

            return {
                "generated_text": generated_text,
                "logprob_0": logprob_0,
                "logprob_1": logprob_1,
            }

        except Exception as e:
            error_message = f"Error during inference: {e}"
            logging.error(error_message)
            raise InferenceError(error_message) from e

    def postprocess(self, inputs: dict, headers: dict[str, str] = None) -> dict:
        """Parse the model output into a binary verdict plus class probabilities."""
        try:
            generated_text = inputs["generated_text"]
            logprob_0 = inputs.get("logprob_0")
            logprob_1 = inputs.get("logprob_1")

            # CoPE-B outputs "0" or "1". If the output is unexpectedly not "0"
            # or "1", log a warning and return None.
            if generated_text in ("0", "1"):
                violation = int(generated_text)
            else:
                logging.warning(
                    "Unexpected model output: '%s', defaulting to raw text",
                    generated_text,
                )
                violation = None

            result = {"violation": violation}

            # Expose the per-class probabilities so callers can threshold both
            # positive and negative cases to trade recall for precision. Both
            # are returned (rather than just one) because CoPE-B is highly
            # peaked: at extreme confidence the winning class saturates toward
            # 1.0 and loses resolution to rounding, while the losing class still
            # carries usable precision. Probabilities should be calibrated
            # against a labeled sample of the caller's own traffic; using the
            # output token probability as a confidence signal, and the need to
            # recalibrate it, are described in the CoPE-B model card:
            # https://huggingface.co/zentropi-ai/cope-b-a4b#2-recalibrate-confidence-thresholds
            if logprob_1 is not None:
                result["p_violation"] = math.exp(logprob_1)
            if logprob_0 is not None:
                result["p_safe"] = math.exp(logprob_0)

            return result

        except Exception as e:
            error_message = f"Error during post-processing: {e}"
            logging.error(error_message)
            raise InferenceError(error_message)


if __name__ == "__main__":
    model_name = os.environ.get("MODEL_NAME", "cope-b-a4b")
    model_path = os.environ.get("MODEL_PATH", "/mnt/models/snapshots/cope-b-a4b")
    trust_remote_code = strtobool(os.environ.get("TRUST_REMOTE_CODE", "True"))
    dtype = os.environ.get("DTYPE", "bfloat16")
    quantization = os.environ.get("QUANTIZATION", None)
    max_model_len = int(os.environ.get("MAX_MODEL_LEN", 8192))
    disable_log_stats = strtobool(os.environ.get("DISABLE_LOG_STATS", "False"))
    max_num_batched_tokens = int(
        os.environ.get("MAX_NUM_BATCHED_TOKENS", DEFAULT_MAX_NUM_BATCHED_TOKENS)
    )
    max_num_seqs = int(os.environ.get("MAX_NUM_SEQS", DEFAULT_MAX_NUM_SEQS))
    warmup = strtobool(os.environ.get("WARMUP", "True"))

    model = CoPEBModel(
        name=model_name,
        model_path=model_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        quantization=quantization,
        max_model_len=max_model_len,
        disable_log_stats=disable_log_stats,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        warmup=warmup,
    )

    model.load()
    kserve.ModelServer().start([model])
