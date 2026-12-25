from types import SimpleNamespace

import pytest
pytest.importorskip("vllm")
from PIL import Image
import src.sut._vlm_sut as module
from src.sut import VLMSUT


def test_served_payload_uses_configured_and_default_temperature(monkeypatch):
    captured = []
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "[]"}}], "usage": {"completion_tokens": 1}}
    monkeypatch.setattr(module.requests, "post", lambda *args, **kwargs: captured.append(kwargs["json"]) or Response())
    for temperature in (0.0, 0.75):
        sut = VLMSUT.__new__(VLMSUT)
        sut._served_url, sut._model_id, sut._max_new_tokens, sut._temperature = "http://test", "model", 9, temperature
        sut._image_resize, sut._prompt_mode = None, "plain"
        assert sut._post_served(Image.new("RGB", (2, 2)), "prompt")[0] == "[]"
    assert [payload["temperature"] for payload in captured] == [0.0, 0.75]


def test_local_sampling_receives_temperature_and_default(monkeypatch):
    sampling = []
    class FakeSampling:
        def __init__(self, **kwargs): sampling.append(kwargs)
    class FakeLLM:
        def __init__(self, **kwargs): pass
    monkeypatch.setattr(module, "SamplingParams", FakeSampling)
    monkeypatch.setattr(module, "LLM", FakeLLM)
    monkeypatch.setattr(VLMSUT, "_find_served_url", lambda self: None)
    VLMSUT("model", 1000)
    VLMSUT("model", 1000, temperature=0.5, sampling_params={"top_k": 1})
    assert sampling == [{"max_tokens": 2048, "temperature": 0.0}, {"top_k": 1, "temperature": 0.5}]
