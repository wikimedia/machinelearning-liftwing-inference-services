"""Tests for the cope-b-a4b model-server.

The model is never loaded on a GPU: every test builds the server directly and
runs the KServe stages around a stand-in vLLM engine. What is worth testing
is the part this repo owns: what is refused, what reaches vLLM, what comes
back, and that requests run concurrently, which is why the server is async.

conftest.py stubs `vllm.sampling_params` before this module is imported.
"""

import asyncio
import inspect
import math
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from kserve.errors import InferenceError, InvalidInput, ModelMissingError

from src.models.policy_violation.cope_b_a4b import model as cope_model
from src.models.policy_violation.cope_b_a4b.model import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_NUM_SEQS,
    LOGPROBS_TOP_K,
    PROMPT_TEMPLATE,
    CoPEBModel,
)

TOK_PARAMS = object()
ENGINE_INPUT = object()
VALID = {"policy": "No spam.", "content": "Buy now!"}


def logprob(value, token):
    """One entry of vLLM's per-position logprobs."""
    return SimpleNamespace(logprob=value, decoded_token=token)


def request_output(text="1", logprobs=None):
    """A finished vLLM RequestOutput with one completion."""
    if logprobs is None:
        logprobs = [{15: logprob(-0.1, "1"), 16: logprob(-2.4, "0")}]
    return SimpleNamespace(outputs=[SimpleNamespace(text=text, logprobs=logprobs)])


class FakeRenderer:
    """Stands in for the engine's renderer, recording what it renders."""

    default_chat_tok_params = TOK_PARAMS

    def __init__(self, error=None):
        self.calls = []
        self.error = error

    async def render_chat_async(self, conversations, chat_params, tok_params):
        self.calls.append((conversations, chat_params, tok_params))
        if self.error:
            raise self.error
        return [conversations[0]], [ENGINE_INPUT]


class FakeEngine:
    """Stands in for AsyncLLMEngine: records requests, yields set outputs."""

    def __init__(self, outputs=None, gate=None, renderer=None):
        self.renderer = renderer or FakeRenderer()
        self.outputs = [request_output()] if outputs is None else outputs
        self.gate = gate
        self.requests = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.shutdown_calls = 0

    async def generate(self, prompt, sampling_params, request_id):
        self.requests.append((prompt, sampling_params, request_id))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            for output in self.outputs:
                yield output
        finally:
            self.in_flight -= 1

    def shutdown(self):
        self.shutdown_calls += 1


def make_model(engine=None, warmup=True):
    """A server with a stand-in engine, as if load() had run."""
    model = CoPEBModel(
        name="cope-b-a4b",
        model_path="/mnt/models",
        trust_remote_code=False,
        dtype="bfloat16",
        quantization=None,
        max_model_len=16384,
        disable_log_stats=False,
        warmup=warmup,
    )
    model.vllm_engine = engine or FakeEngine()
    model.chat_params = object()
    model.ready = True
    return model


class TestPreprocess:
    def test_builds_the_user_turn_from_the_template(self):
        inputs = make_model().preprocess(dict(VALID))
        assert inputs["messages"] == [
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(
                    policy="No spam.", content="Buy now!"
                ),
            }
        ]

    def test_sampling_params_default_to_one_greedy_token(self):
        params = make_model().preprocess(dict(VALID))["sampling_params"]
        assert params.max_tokens == 1
        assert params.temperature == 0.0
        assert params.logprobs == LOGPROBS_TOP_K
        # The engine yields the finished output once, not one per token.
        assert params.output_kind == cope_model.RequestOutputKind.FINAL_ONLY

    def test_sampling_params_take_the_payload_values(self):
        payload = {**VALID, "max_tokens": "3", "temperature": "0.5"}
        params = make_model().preprocess(payload)["sampling_params"]
        assert params.max_tokens == 3
        assert params.temperature == 0.5

    @pytest.mark.parametrize("missing", ["content", "policy"])
    def test_refuses_a_missing_field(self, missing):
        payload = {k: v for k, v in VALID.items() if k != missing}
        with pytest.raises(InvalidInput, match=missing):
            make_model().preprocess(payload)

    @pytest.mark.parametrize("max_tokens", [0, 257])
    def test_refuses_max_tokens_out_of_range(self, max_tokens):
        with pytest.raises(InvalidInput, match="max_tokens"):
            make_model().preprocess({**VALID, "max_tokens": max_tokens})

    @pytest.mark.parametrize("temperature", [-0.1, 2.1])
    def test_refuses_temperature_out_of_range(self, temperature):
        with pytest.raises(InvalidInput, match="temperature"):
            make_model().preprocess({**VALID, "temperature": temperature})

    @pytest.mark.parametrize(
        "extra",
        [
            {"max_tokens": 1},
            {"max_tokens": 256},
            {"temperature": 0.0},
            {"temperature": 2.0},
        ],
    )
    def test_accepts_the_range_limits(self, extra):
        make_model().preprocess({**VALID, **extra})


class TestPredict:
    def test_is_a_coroutine(self):
        # A sync predict would hold KServe's event loop for the whole
        # inference, and requests would run one at a time again.
        assert inspect.iscoroutinefunction(CoPEBModel.predict)

    def test_renders_with_the_chat_settings_then_generates(self):
        engine = FakeEngine()
        model = make_model(engine)
        inputs = model.preprocess(dict(VALID))
        asyncio.run(model.predict(inputs))

        ((conversations, chat_params, tok_params),) = engine.renderer.calls
        assert conversations == [inputs["messages"]]
        assert chat_params is model.chat_params
        assert tok_params is TOK_PARAMS

        ((prompt, sampling_params, request_id),) = engine.requests
        assert prompt is ENGINE_INPUT
        assert sampling_params is inputs["sampling_params"]
        assert request_id

    def test_every_request_gets_its_own_id(self):
        engine = FakeEngine()
        model = make_model(engine)
        for _ in range(3):
            asyncio.run(model.predict(model.preprocess(dict(VALID))))
        ids = [request_id for _, _, request_id in engine.requests]
        assert len(set(ids)) == 3

    def test_returns_the_text_and_both_class_logprobs(self):
        output = request_output(
            text=" 1 \n", logprobs=[{1: logprob(-0.05, " 1"), 2: logprob(-3.0, "0 ")}]
        )
        model = make_model(FakeEngine(outputs=[output]))
        result = asyncio.run(model.predict(model.preprocess(dict(VALID))))
        assert result == {"generated_text": "1", "logprob_0": -3.0, "logprob_1": -0.05}

    def test_uses_the_last_output_the_engine_yields(self):
        outputs = [request_output(text="0"), request_output(text="1")]
        model = make_model(FakeEngine(outputs=outputs))
        result = asyncio.run(model.predict(model.preprocess(dict(VALID))))
        assert result["generated_text"] == "1"

    def test_missing_logprobs_give_none(self):
        model = make_model(FakeEngine(outputs=[request_output(text="1", logprobs=[])]))
        result = asyncio.run(model.predict(model.preprocess(dict(VALID))))
        assert result["logprob_0"] is None
        assert result["logprob_1"] is None

    def test_no_output_is_an_inference_error(self):
        model = make_model(FakeEngine(outputs=[]))
        with pytest.raises(InferenceError, match="no output"):
            asyncio.run(model.predict(model.preprocess(dict(VALID))))

    def test_a_rendering_failure_is_an_inference_error(self):
        renderer = FakeRenderer(error=ValueError("prompt too long"))
        model = make_model(FakeEngine(renderer=renderer))
        with pytest.raises(InferenceError, match="prompt too long"):
            asyncio.run(model.predict(model.preprocess(dict(VALID))))

    def test_concurrent_requests_are_in_flight_together(self):
        # The reason for the change: requests must reach the engine at the
        # same time, so vLLM can batch them.
        async def run():
            gate = asyncio.Event()
            engine = FakeEngine(gate=gate)
            model = make_model(engine)
            tasks = [
                asyncio.create_task(model.predict(model.preprocess(dict(VALID))))
                for _ in range(4)
            ]
            while engine.in_flight < 4:
                await asyncio.sleep(0)
            gate.set()
            await asyncio.gather(*tasks)
            return engine

        assert asyncio.run(run()).max_in_flight == 4

    def test_cancellation_is_not_turned_into_an_inference_error(self):
        # A client that disconnects cancels the request. CancelledError must
        # reach vLLM's generator, which then aborts the request, rather than
        # be caught and reported as a failed inference.
        async def run():
            engine = FakeEngine(gate=asyncio.Event())
            model = make_model(engine)
            task = asyncio.create_task(model.predict(model.preprocess(dict(VALID))))
            while engine.in_flight < 1:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return engine

        assert asyncio.run(run()).in_flight == 0


class TestPostprocess:
    def test_a_violation_with_both_probabilities(self):
        result = make_model().postprocess(
            {"generated_text": "1", "logprob_0": -2.0, "logprob_1": -0.1}
        )
        assert result == {
            "violation": 1,
            "p_violation": math.exp(-0.1),
            "p_safe": math.exp(-2.0),
        }

    def test_safe_content(self):
        result = make_model().postprocess(
            {"generated_text": "0", "logprob_0": -0.1, "logprob_1": None}
        )
        assert result == {"violation": 0, "p_safe": math.exp(-0.1)}

    def test_unexpected_text_gives_no_verdict(self):
        result = make_model().postprocess({"generated_text": "maybe"})
        assert result == {"violation": None}


class TestEngineLifecycle:
    def test_the_vllm_engine_is_not_stored_as_engine(self):
        # KServe treats a truthy `engine` attribute as a flag: it calls
        # start_engine() at start-up and stop_engine() at unload.
        model = make_model()
        assert model.engine is True
        assert isinstance(model.vllm_engine, FakeEngine)

    def test_start_engine_warms_up_with_one_request(self):
        engine = FakeEngine()
        asyncio.run(make_model(engine).start_engine())
        assert len(engine.requests) == 1

    def test_start_engine_can_skip_the_warmup(self):
        engine = FakeEngine()
        asyncio.run(make_model(engine, warmup=False).start_engine())
        assert engine.requests == []

    def test_a_failed_warmup_stops_the_start(self):
        model = make_model(FakeEngine(outputs=[]))
        with pytest.raises(InferenceError):
            asyncio.run(model.start_engine())

    def test_stop_engine_shuts_vllm_down(self):
        engine = FakeEngine()
        model = make_model(engine)
        model.stop_engine()
        assert engine.shutdown_calls == 1
        assert model.ready is False

    def test_stop_engine_before_load_is_safe(self):
        model = make_model()
        model.vllm_engine = None
        model.stop_engine()
        assert model.ready is False


class TestLoad:
    """load() with stand-ins for the vLLM modules it imports."""

    def load_with_fakes(self, **kwargs):
        engine_args = mock.MagicMock(name="AsyncEngineArgs")
        async_engine = mock.MagicMock(name="AsyncLLMEngine")
        chat_params = mock.MagicMock(name="ChatParams")
        modules = {
            "vllm.engine": mock.MagicMock(),
            "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=engine_args),
            "vllm.engine.async_llm_engine": SimpleNamespace(
                AsyncLLMEngine=async_engine
            ),
            "vllm.renderers": SimpleNamespace(ChatParams=chat_params),
        }
        model = CoPEBModel(
            name="cope-b-a4b",
            model_path="/mnt/models",
            trust_remote_code=False,
            dtype="bfloat16",
            quantization=None,
            max_model_len=16384,
            disable_log_stats=False,
            **kwargs,
        )
        with mock.patch.dict(sys.modules, modules):
            model.load()
        return model, engine_args, async_engine, chat_params

    def test_engine_gets_the_offline_class_batching_limits(self):
        # Without these, AsyncLLMEngine falls back to 2048 tokens and 128
        # sequences per step: less than one CoPE-B prompt.
        model, engine_args, async_engine, _ = self.load_with_fakes()
        kwargs = engine_args.call_args.kwargs
        assert (
            kwargs["max_num_batched_tokens"] == DEFAULT_MAX_NUM_BATCHED_TOKENS == 16384
        )
        assert kwargs["max_num_seqs"] == DEFAULT_MAX_NUM_SEQS == 1024
        assert kwargs["model"] == "/mnt/models"
        assert kwargs["served_model_name"] == "cope-b-a4b"
        async_engine.from_engine_args.assert_called_once_with(engine_args.return_value)
        assert model.vllm_engine is async_engine.from_engine_args.return_value
        assert model.ready is True

    def test_load_leaves_the_kserve_engine_flag_alone(self):
        # Storing the vLLM engine as `engine` would replace KServe's flag with
        # the engine object, and change what KServe calls at start and unload.
        model, _, async_engine, _ = self.load_with_fakes()
        assert model.engine is True
        assert model.engine is not async_engine.from_engine_args.return_value

    def test_batching_limits_can_be_tuned(self):
        _, engine_args, _, _ = self.load_with_fakes(
            max_num_batched_tokens=8192, max_num_seqs=256
        )
        kwargs = engine_args.call_args.kwargs
        assert kwargs["max_num_batched_tokens"] == 8192
        assert kwargs["max_num_seqs"] == 256

    def test_chat_settings_match_llm_chat(self):
        # The same ChatParams vllm/entrypoints/offline_utils.py builds for
        # LLM.chat(), so the prompt tokens do not change.
        model, _, _, chat_params = self.load_with_fakes()
        chat_params.assert_called_once_with(
            chat_template=None,
            chat_template_content_format="auto",
            chat_template_kwargs={
                "add_generation_prompt": True,
                "continue_final_message": False,
                "tools": None,
                "tokenize": False,
            },
        )
        assert model.chat_params is chat_params.return_value

    def test_a_load_failure_is_a_missing_model(self):
        model = CoPEBModel(
            name="cope-b-a4b",
            model_path="/nowhere",
            trust_remote_code=False,
            dtype="bfloat16",
            quantization=None,
            max_model_len=16384,
            disable_log_stats=False,
        )
        broken = mock.MagicMock()
        broken.AsyncLLMEngine.from_engine_args.side_effect = OSError("no weights")
        modules = {
            "vllm.engine": mock.MagicMock(),
            "vllm.engine.arg_utils": mock.MagicMock(),
            "vllm.engine.async_llm_engine": broken,
            "vllm.renderers": mock.MagicMock(),
        }
        with (
            mock.patch.dict(sys.modules, modules),
            pytest.raises(ModelMissingError, match="no weights"),
        ):
            model.load()
        assert model.ready is False
