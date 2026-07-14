import json
import random
import sys
from types import SimpleNamespace

import pytest

from needle.dataset import generate


class _FakeCompletions:
    def __init__(self, capture):
        self._capture = capture

    def create(self, **kwargs):
        self._capture.append(kwargs)
        message = SimpleNamespace(content="fake response")
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class _FakeOpenAI:
    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.api_key = api_key
        self.captured_calls = []
        self.chat = SimpleNamespace(completions=_FakeCompletions(self.captured_calls))


def test_make_clients_openai_backend_missing_key_exits(monkeypatch):
    monkeypatch.delenv("TOOLGEN_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        generate.make_clients(backend="openai", api_base="http://10.1.82.47:8000/v1")


def test_make_clients_openai_backend_missing_api_base_exits(monkeypatch):
    monkeypatch.setenv("TOOLGEN_API_KEY", "test-key")
    with pytest.raises(SystemExit):
        generate.make_clients(backend="openai", api_base=None)


def test_make_clients_openai_backend_builds_one_client(monkeypatch):
    monkeypatch.setenv("TOOLGEN_API_KEY", "test-key")
    monkeypatch.setattr(generate, "OpenAI", _FakeOpenAI)
    clients = generate.make_clients(backend="openai", api_base="http://10.1.82.47:8000/v1")
    assert len(clients) == 1
    assert isinstance(clients[0], generate._OpenAICompatClient)


def test_make_clients_gemini_backend_unchanged(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "key1,key2")
    clients = generate.make_clients()
    assert len(clients) == 2


def test_openai_compat_client_generate_content_forwards_args(monkeypatch):
    monkeypatch.setattr(generate, "OpenAI", _FakeOpenAI)
    client = generate._OpenAICompatClient("http://10.1.82.47:8000/v1", "test-key")
    result = client.generate_content(
        model="diffusion-gemma",
        contents="hello prompt",
        config={"temperature": 0.7, "max_output_tokens": 1024},
    )
    assert result.text == "fake response"
    call = client._client.captured_calls[0]
    assert call["model"] == "diffusion-gemma"
    assert call["messages"] == [{"role": "user", "content": "hello prompt"}]
    assert call["temperature"] == 0.7
    assert call["max_tokens"] == 1024


def test_resolve_call_type_for_fixed_tools_resamples_away_from_no_tools():
    rng = random.Random(1)
    call_type, call_desc = generate._resolve_call_type_for_fixed_tools(rng, "no_tools", "desc")
    assert call_type != "no_tools"
    assert call_type in {ct for ct, _ in generate.CALL_TYPES}


def test_resolve_call_type_for_fixed_tools_passthrough_otherwise():
    rng = random.Random(1)
    call_type, call_desc = generate._resolve_call_type_for_fixed_tools(rng, "single", "exactly 1 tool call")
    assert call_type == "single"
    assert call_desc == "exactly 1 tool call"


def test_generate_batch_fixed_tools_never_calls_pick_or_synthesize(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("should not be called when fixed_tools is set")

    monkeypatch.setattr(generate, "_pick_tools", _boom)
    monkeypatch.setattr(generate, "_synthesize_tools", _boom)
    monkeypatch.setattr(generate, "_semantic_check", lambda *a, **kw: True)

    fixed = [{
        "name": "send_key",
        "description": "Envia uma tecla do controle remoto para a TV.",
        "parameters": {
            "tv_name": {"type": "string", "description": "Nome da TV.", "required": True},
            "key": {"type": "string", "description": "Tecla: 'POWER', 'HOME'.", "required": True},
        },
    }]
    response_text = json.dumps([
        {"query": "desliga a tv 1", "answers": [
            {"name":"send_key","arguments":{"tv_name":"TV 1","key":"POWER"}}
        ]},
    ])

    class _FakeModels:
        @staticmethod
        def generate_content(model, contents, config):
            return SimpleNamespace(text=response_text)

    class _FakeClient:
        models = _FakeModels()

    class _FakeClientPool:
        def get(self):
            return _FakeClient()

    results = generate.generate_batch(
        _FakeClientPool(), batch_size=1, rng=random.Random(0),
        model="diffusion-gemma", fixed_tools=fixed,
    )

    assert len(results) == 1
    assert json.loads(results[0]["tools"]) == fixed
    assert results[0]["synth_tools"] is False
    assert results[0]["call_type"] != "no_tools"


def test_generate_all_forwards_fixed_tools_and_language_override(monkeypatch):
    calls = []

    def _fake_generate_batch(client_pool, batch_size, rng, model, language="English", fixed_tools=None):
        calls.append({"language": language, "fixed_tools": fixed_tools})
        return [{
            "query": f"q{len(calls)}", "tools": "[]", "answers": "[]",
            "call_type": "single", "num_tools": 0, "language": language,
        }]

    monkeypatch.setattr(generate, "generate_batch", _fake_generate_batch)

    fixed = [{"name": "send_key", "description": "d", "parameters": {}}]
    result = generate.generate_all(
        num_samples=3, workers=2, batch_size=1, model="diffusion-gemma",
        client_pool=object(), fixed_tools=fixed, language_override="Portuguese",
    )

    assert calls, "generate_batch should have been invoked"
    assert all(c["language"] == "Portuguese" for c in calls)
    assert all(c["fixed_tools"] == fixed for c in calls)
    assert len(result) >= 1
