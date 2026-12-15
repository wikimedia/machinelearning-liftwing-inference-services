"""Stubs vLLM for every test in this directory.

`cope_b_a4b/model.py` imports `SamplingParams` and `RequestOutputKind` from
`vllm.sampling_params` at module level. The tests need neither for real: the
engine is never loaded, so CI does not pull a ROCm image to test payload
validation and the async request path. The engine classes are imported inside
`load()`, and the tests that call it put stand-ins in `sys.modules` themselves.

Two details follow test/unit/decision_models/conftest.py, and both matter
because test/unit/embeddings replaces `sys.modules["vllm"]` with a MagicMock
when its module is imported:

1. The stubs are installed from a hook, not only when this file is imported.
   `pytest_collectstart` runs immediately before pytest imports each module
   here, which is after every other directory has had its say.

2. A module another directory installed is filled in, not replaced. Only the
   names model.py reads are set, and only where they are absent or a MagicMock.

The stand-ins are real enough to test against: `SamplingParams` keeps the
keyword arguments it was given, and `RequestOutputKind` is an Enum with
vLLM's three members, so the tests can check what reaches the engine.
"""

import enum
import sys
from unittest.mock import MagicMock


class SamplingParams:
    """Keeps its keyword arguments as attributes, as vLLM's does."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class RequestOutputKind(enum.Enum):
    CUMULATIVE = 0
    DELTA = 1
    FINAL_ONLY = 2


_REQUIRED = {
    "vllm": {},
    "vllm.sampling_params": {
        "SamplingParams": SamplingParams,
        "RequestOutputKind": RequestOutputKind,
    },
}


def _stub_package(name):
    """A stand-in module that answers any attribute, and `from x import y`."""
    module = MagicMock()
    module.__path__ = []
    module.__name__ = name
    return module


def _install_stubs():
    for name, attributes in _REQUIRED.items():
        module = sys.modules.setdefault(name, _stub_package(name))
        for attribute, value in attributes.items():
            if not hasattr(module, attribute) or isinstance(
                getattr(module, attribute), MagicMock
            ):
                setattr(module, attribute, value)


def pytest_collectstart(collector):
    """Install the stubs just before pytest imports a module in this directory."""
    _install_stubs()


_install_stubs()
