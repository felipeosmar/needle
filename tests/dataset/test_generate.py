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
