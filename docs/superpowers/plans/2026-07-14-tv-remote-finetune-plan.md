# Finetune do Needle + Bridge de Voz para TV — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dar ao Needle a capacidade de traduzir comandos em português para chamadas de controle remoto de TV (3 tools: `send_key`, `launch_app`, `send_text`), e construir um serviço "bridge" separado que roda essa inferência e executa a ação via API do `controle_tv_philips`.

**Architecture:** `needle generate-data` ganha um backend OpenAI-compatible (para gerar dados via DiffusionGemma/GB10) e um modo de "tools fixas" (para restringir a geração ao domínio de controle de TV); `needle finetune` roda sem mudanças sobre o JSONL gerado; um novo projeto `~/work/tv_voice_bridge` carrega o checkpoint finetunado e expõe `POST /command`, resolvendo `tv_name` por fuzzy match contra as TVs reais do `controle_tv_philips` antes de chamar sua API HTTP.

**Tech Stack:** Python 3.11, JAX/Flax (Needle, inalterado), `openai` SDK (novo, backend de geração de dados), FastAPI + `httpx` (bridge), `pytest` (testes em ambos os projetos).

## Global Constraints

- A chave de API do DiffusionGemma vive **apenas** em uma variável de ambiente local (`TOOLGEN_API_KEY`) — nunca deve ser escrita em nenhum arquivo versionado (código, `.env` commitado, config, ou neste plano). Todo comando que a referencia deve usar `export TOOLGEN_API_KEY=<valor>` executado manualmente pelo operador, fora de qualquer arquivo do repositório.
- `needle generate-data` existente com Gemini não pode quebrar — todas as mudanças em `needle/dataset/generate.py` e `needle/cli.py` são aditivas (novos parâmetros com default `None`/comportamento antigo preservado).
- Schema das 3 tools é a fonte única de verdade em `needle/data/tv_remote_tools.json` (needle) e deve ser copiado/apontado via `TOOLS_FILE` no bridge — nunca duplicado manualmente.
- Meta de dados: ~200 exemplos por tool (600 total), mínimo 120/tool (gate interno do `needle finetune`).
- Critério de aceite do finetune: `call_f1 ≥ 0.90` no test set (`FINETUNED_EVAL`) antes de o checkpoint ser usado pelo bridge.
- Bridge é um projeto separado (`~/work/tv_voice_bridge`), comunicação com `controle_tv_philips` apenas via HTTP.
- Erro de match de TV, tool call inválida, ou JSON malformado do modelo → logar e não executar nenhuma ação (sem resposta de erro estruturada).
- Um único bridge multi-ambiente: `environment_id` vem no corpo de cada requisição `POST /command`.

---

## Parte 1 — Geração de dados (`needle/`)

### Task 1: Criar `tv_remote_tools.json`

**Files:**
- Create: `needle/data/tv_remote_tools.json`
- Test: `tests/dataset/test_tv_remote_tools.py`

**Interfaces:**
- Produces: `needle/data/tv_remote_tools.json` — lista JSON de 3 tool schemas (`send_key`, `launch_app`, `send_text`), no mesmo formato usado por `_pick_tools()`/`build_prompt()` em `needle/dataset/generate.py` (cada tool é `{"name": str, "description": str, "parameters": {param_name: {"type": str, "description": str, "required": bool}}}`). Usado por Task 3 (fixed_tools) e pelo bridge (`tv_voice_bridge/config.py`, Task 9+).

- [ ] **Step 1: Write the failing test**

Antes de criar o arquivo, escreva o teste que valida seu formato:

```python
# tests/dataset/test_tv_remote_tools.py
import json
import os

TOOLS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "needle", "data", "tv_remote_tools.json"
)


def _load_tools():
    with open(TOOLS_PATH) as f:
        return json.load(f)


def test_tv_remote_tools_has_exactly_three_tools():
    tools = _load_tools()
    names = {t["name"] for t in tools}
    assert names == {"send_key", "launch_app", "send_text"}


def test_every_tool_requires_tv_name():
    tools = _load_tools()
    for t in tools:
        assert "tv_name" in t["parameters"]
        assert t["parameters"]["tv_name"]["required"] is True
        assert t["parameters"]["tv_name"]["type"] == "string"


def test_send_key_key_param_lists_enum_values_in_description():
    tools = _load_tools()
    send_key = next(t for t in tools if t["name"] == "send_key")
    key_desc = send_key["parameters"]["key"]["description"]
    assert "'POWER'" in key_desc
    assert "'VOLUME_UP'" in key_desc
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "/home/felipe/work/mini-llm especialista" && pip install -e . && pip install pytest && pytest tests/dataset/test_tv_remote_tools.py -v`
Expected: FAIL — `FileNotFoundError` ou `json.JSONDecodeError` (arquivo ainda não existe).

- [ ] **Step 3: Create the fixture file**

```json
[
  {
    "name": "send_key",
    "description": "Envia uma tecla do controle remoto para a TV.",
    "parameters": {
      "tv_name": {"type": "string", "description": "Nome da TV (ex: 'TV 1', 'TV 2').", "required": true},
      "key": {"type": "string", "description": "Tecla: 'POWER', 'HOME', 'BACK', 'MENU', 'DPAD_UP', 'DPAD_DOWN', 'DPAD_LEFT', 'DPAD_RIGHT', 'DPAD_CENTER', 'VOLUME_UP', 'VOLUME_DOWN', 'MUTE', 'CHANNEL_UP', 'CHANNEL_DOWN', 'MEDIA_PLAY_PAUSE', 'MEDIA_PLAY', 'MEDIA_PAUSE', 'MEDIA_NEXT', 'MEDIA_PREVIOUS', 'MEDIA_STOP'.", "required": true}
    }
  },
  {
    "name": "launch_app",
    "description": "Abre um aplicativo na TV.",
    "parameters": {
      "tv_name": {"type": "string", "description": "Nome da TV (ex: 'TV 1', 'TV 2').", "required": true},
      "app": {"type": "string", "description": "Nome do app (ex: 'Netflix', 'YouTube').", "required": true}
    }
  },
  {
    "name": "send_text",
    "description": "Digita um texto na TV (ex: em um campo de busca).",
    "parameters": {
      "tv_name": {"type": "string", "description": "Nome da TV (ex: 'TV 1', 'TV 2').", "required": true},
      "text": {"type": "string", "description": "Texto a digitar.", "required": true}
    }
  }
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/dataset/test_tv_remote_tools.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add needle/data/tv_remote_tools.json tests/dataset/test_tv_remote_tools.py
git commit -m "Add fixed tool schema for TV remote control"
```

---

### Task 2: Backend OpenAI-compatible em `make_clients()`

**Files:**
- Modify: `needle/dataset/generate.py:20-21` (imports), `needle/dataset/generate.py:1066-1078` (`make_clients`)
- Modify: `pyproject.toml`, `requirements.txt` (dependência `openai`)
- Test: `tests/dataset/test_generate.py` (novo arquivo)

**Interfaces:**
- Consumes: nada de tasks anteriores.
- Produces: `needle.dataset.generate._OpenAICompatClient` (classe com `.models.generate_content(model, contents, config=None) -> object com atributo .text`), `needle.dataset.generate.make_clients(backend="gemini", api_base=None) -> list`. Usado por Task 5 (`main()`).

- [ ] **Step 1: Add dependency**

Em `pyproject.toml`, no array `dependencies`, adicione `"openai"` (mantendo o resto igual):

```toml
dependencies = [
    "jax", "jaxlib", "flax", "optax", "datasets", "huggingface_hub",
    "transformers", "wandb", "sentencepiece", "scipy", "gcsfs", "tqdm",
    "google-genai", "openai",
]
```

Em `requirements.txt`, adicione uma linha `openai` ao final.

Run: `pip install -e .`

- [ ] **Step 2: Write the failing tests**

```python
# tests/dataset/test_generate.py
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/dataset/test_generate.py -v`
Expected: FAIL — `AttributeError: module 'needle.dataset.generate' has no attribute 'OpenAI'` (ou `_OpenAICompatClient`, ou `make_clients() got an unexpected keyword argument 'backend'`).

- [ ] **Step 4: Implement the OpenAI-compatible backend**

Em `needle/dataset/generate.py:20-21`, troque:

```python
from google import genai
from tqdm import tqdm
```

por:

```python
from google import genai
from openai import OpenAI
from tqdm import tqdm
```

Em `needle/dataset/generate.py:1066-1078`, substitua a função `make_clients()` inteira por:

```python
class _OpenAICompatClient:
    """Adapts an OpenAI-compatible chat endpoint to genai.Client's
    .models.generate_content(model, contents, config).text interface."""

    def __init__(self, base_url, api_key):
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self.models = self

    def generate_content(self, model, contents, config=None):
        config = config or {}
        response = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": contents}],
            temperature=config.get("temperature", 1.0),
            max_tokens=config.get("max_output_tokens"),
        )
        return SimpleNamespace(text=response.choices[0].message.content)


def make_clients(backend="gemini", api_base=None):
    """Create LLM clients for data generation.

    backend="gemini" (default): Gemini clients from GEMINI_API_KEY
    (comma-separated for multiple keys).
    backend="openai": a single OpenAI-compatible client, reading its key
    from TOOLGEN_API_KEY and pointed at api_base.
    """
    if backend == "openai":
        api_key = os.environ.get("TOOLGEN_API_KEY", "")
        if not api_key:
            print("Error: TOOLGEN_API_KEY environment variable not set.", file=sys.stderr)
            print("  export TOOLGEN_API_KEY=<your-key>", file=sys.stderr)
            sys.exit(1)
        if not api_base:
            print("Error: --api-base is required when --backend openai.", file=sys.stderr)
            sys.exit(1)
        print(f"Using OpenAI-compatible backend at {api_base}")
        return [_OpenAICompatClient(api_base, api_key)]

    raw = os.environ.get("GEMINI_API_KEY", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        print("Error: GEMINI_API_KEY environment variable not set.", file=sys.stderr)
        print("Set one or more comma-separated keys:", file=sys.stderr)
        print("  export GEMINI_API_KEY=key1,key2,key3", file=sys.stderr)
        print("Get keys at https://aistudio.google.com/apikey", file=sys.stderr)
        sys.exit(1)
    clients = [genai.Client(api_key=k) for k in keys]
    print(f"Using {len(clients)} API key(s)")
    return clients
```

Também adicione, logo abaixo dos imports (linha 21), o import de `SimpleNamespace` usado por `_OpenAICompatClient`:

```python
from types import SimpleNamespace
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/dataset/test_generate.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add needle/dataset/generate.py pyproject.toml requirements.txt tests/dataset/test_generate.py
git commit -m "Add OpenAI-compatible backend option to generate-data"
```

---

### Task 3: Modo de tools fixas em `generate_batch()`

**Files:**
- Modify: `needle/dataset/generate.py:1471` (`generate_batch` — assinatura e corpo)
- Test: `tests/dataset/test_generate.py` (adicionar casos)

**Interfaces:**
- Consumes: nada de tasks de código anteriores (independente de Task 2).
- Produces: `generate_batch(client_pool, batch_size, rng, model, language="English", fixed_tools=None)` — quando `fixed_tools` não é `None`, ignora `_pick_tools`/`_synthesize_tools`/injeção de overlap/rephrase e usa sempre a lista fornecida; `generate._resolve_call_type_for_fixed_tools(rng, call_type, call_desc) -> (call_type, call_desc)`. Usado por Task 4 (`generate_all`).

- [ ] **Step 1: Write the failing tests**

Adicione ao final de `tests/dataset/test_generate.py`:

```python
import json
import random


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
            {"name": "send_key", "arguments": {"tv_name": "TV 1", "key": "POWER"}}
        ]}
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/dataset/test_generate.py -v`
Expected: FAIL — `AttributeError: ... has no attribute '_resolve_call_type_for_fixed_tools'`, and `generate_batch() got an unexpected keyword argument 'fixed_tools'`.

- [ ] **Step 3: Implement fixed_tools support**

Em `needle/dataset/generate.py`, logo antes de `def generate_batch(...)` (linha 1471), adicione:

```python
def _resolve_call_type_for_fixed_tools(rng, call_type, call_desc):
    """When using a fixed tool set, resample away from 'no_tools' — in
    production the bridge always presents all 3 TV tools to the model."""
    if call_type != "no_tools":
        return call_type, call_desc
    return rng.choice([ct for ct in CALL_TYPES if ct[0] != "no_tools"])
```

Modifique a assinatura e o início do corpo de `generate_batch` (linhas ~1471-1497). De:

```python
def generate_batch(client_pool, batch_size, rng, model, language="English"):
    """Generate one batch of examples. Returns list of dicts."""
    call_type, call_desc = rng.choice(CALL_TYPES)

    # ~15% of batches use synthesized novel tools for generalization
    # Only for call types that benefit from multiple tools (not few_tools types)
    use_synth = (
        call_type not in ("no_tools", "multi_few_tools")
        and rng.random() < 0.50
    )

    if use_synth:
        # Synthesize at least 3 tools so we get variety, up to 8
        target = max(3, rng.choices(_TOOL_COUNTS, weights=_TOOL_WEIGHTS, k=1)[0])
        target = min(target, 8)
        tools = _synthesize_tools(client_pool, rng, model, target)
        if tools is None:
            use_synth = False
            tools = _pick_tools(rng, force_empty=False,
                                 few_tools=(call_type in ("multi_few_tools", "multi_long_values")))
    else:
        tools = _pick_tools(
            rng,
            force_empty=(call_type == "no_tools"),
            few_tools=(call_type in ("multi_few_tools", "multi_long_values")),
        )
```

Para:

```python
def generate_batch(client_pool, batch_size, rng, model, language="English", fixed_tools=None):
    """Generate one batch of examples. Returns list of dicts."""
    call_type, call_desc = rng.choice(CALL_TYPES)

    if fixed_tools is not None:
        call_type, call_desc = _resolve_call_type_for_fixed_tools(rng, call_type, call_desc)
        tools = fixed_tools
        use_synth = False
    else:
        # ~15% of batches use synthesized novel tools for generalization
        # Only for call types that benefit from multiple tools (not few_tools types)
        use_synth = (
            call_type not in ("no_tools", "multi_few_tools")
            and rng.random() < 0.50
        )

        if use_synth:
            # Synthesize at least 3 tools so we get variety, up to 8
            target = max(3, rng.choices(_TOOL_COUNTS, weights=_TOOL_WEIGHTS, k=1)[0])
            target = min(target, 8)
            tools = _synthesize_tools(client_pool, rng, model, target)
            if tools is None:
                use_synth = False
                tools = _pick_tools(rng, force_empty=False,
                                     few_tools=(call_type in ("multi_few_tools", "multi_long_values")))
        else:
            tools = _pick_tools(
                rng,
                force_empty=(call_type == "no_tools"),
                few_tools=(call_type in ("multi_few_tools", "multi_long_values")),
            )
```

Logo depois, ainda dentro de `generate_batch`, as duas linhas que decidem injeção de overlap e rephrasing (originalmente):

```python
    # Inject overlapping tools ~20% of the time (only for pool tools)
    if tools and not use_synth and len(tools) >= 2 and rng.random() < 0.20:
```

e

```python
    if tools and rng.random() < 0.30:
        tools = _rephrase_tool_descriptions(tools, rng)
```

Troque as condições para também exigir `fixed_tools is None`:

```python
    # Inject overlapping tools ~20% of the time (only for pool tools)
    if fixed_tools is None and tools and not use_synth and len(tools) >= 2 and rng.random() < 0.20:
```

e

```python
    if fixed_tools is None and tools and rng.random() < 0.30:
        tools = _rephrase_tool_descriptions(tools, rng)
```

(Não altere mais nada no restante da função — a chamada ao client e a validação de exemplos continuam iguais.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/dataset/test_generate.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add needle/dataset/generate.py tests/dataset/test_generate.py
git commit -m "Add fixed_tools mode to generate_batch for narrow tool domains"
```

---

### Task 4: `fixed_tools` + `language_override` em `generate_all()`

**Files:**
- Modify: `needle/dataset/generate.py:1650-1673` (`generate_all` — assinatura e `_submit_one`)
- Test: `tests/dataset/test_generate.py` (adicionar caso)

**Interfaces:**
- Consumes: `generate_batch(..., language=..., fixed_tools=...)` de Task 3.
- Produces: `generate_all(num_samples, workers=8, batch_size=25, model=MODEL, client_pool=None, fixed_tools=None, language_override=None)`. Usado por Task 5 (`main()`).

- [ ] **Step 1: Write the failing test**

Adicione a `tests/dataset/test_generate.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/dataset/test_generate.py -v -k language_override`
Expected: FAIL — `generate_all() got an unexpected keyword argument 'fixed_tools'`.

- [ ] **Step 3: Implement threading**

Em `needle/dataset/generate.py:1650`, troque:

```python
def generate_all(num_samples, workers=8, batch_size=25, model=MODEL, client_pool=None):
```

por:

```python
def generate_all(num_samples, workers=8, batch_size=25, model=MODEL, client_pool=None,
                  fixed_tools=None, language_override=None):
```

E, no corpo (linhas ~1667-1673), troque:

```python
        def _submit_one():
            nonlocal submitted
            batch_rng = random.Random(rng.randint(0, 2**32))
            language = LANGUAGES[submitted % len(LANGUAGES)]
            f = pool.submit(generate_batch, client_pool, batch_size, batch_rng, model, language=language)
            pending.add(f)
            submitted += 1
```

por:

```python
        def _submit_one():
            nonlocal submitted
            batch_rng = random.Random(rng.randint(0, 2**32))
            language = language_override if language_override else LANGUAGES[submitted % len(LANGUAGES)]
            f = pool.submit(
                generate_batch, client_pool, batch_size, batch_rng, model,
                language=language, fixed_tools=fixed_tools,
            )
            pending.add(f)
            submitted += 1
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/dataset/test_generate.py -v -k language_override`
Expected: 1 passed

- [ ] **Step 5: Run the full generate.py test file to check for regressions**

Run: `pytest tests/dataset/test_generate.py -v`
Expected: 9 passed

- [ ] **Step 6: Commit**

```bash
git add needle/dataset/generate.py tests/dataset/test_generate.py
git commit -m "Thread fixed_tools and language_override through generate_all"
```

---

### Task 5: Flags de CLI (`--backend`, `--api-base`, `--tools-file`, `--language`) e wiring em `main()`

**Files:**
- Modify: `needle/cli.py:215-223` (subparser `generate-data`)
- Modify: `needle/dataset/generate.py:1835-1837`, `:1855` (`main`)
- Test: `tests/test_cli.py` (novo), `tests/dataset/test_generate.py` (adicionar caso de `main()`)

**Interfaces:**
- Consumes: `make_clients(backend=, api_base=)` de Task 2, `generate_all(..., fixed_tools=, language_override=)` de Task 4.
- Produces: `needle generate-data --backend {gemini,openai} --api-base URL --tools-file PATH --language LANG` funcionando ponta a ponta (sem rede — testado com mocks).

- [ ] **Step 1: Write the failing CLI-parsing test**

```python
# tests/test_cli.py
import sys

from needle import cli


def test_generate_data_new_flags_have_gemini_backward_compatible_defaults(monkeypatch):
    captured = {}

    def _fake_gendata_main(args):
        captured["args"] = args

    monkeypatch.setattr("needle.dataset.generate.main", _fake_gendata_main)
    monkeypatch.setattr(sys, "argv", ["needle", "generate-data", "--dry-run"])

    cli.main()

    args = captured["args"]
    assert args.backend == "gemini"
    assert args.api_base is None
    assert args.tools_file is None
    assert args.language is None


def test_generate_data_new_flags_parsed_and_forwarded(monkeypatch):
    captured = {}

    def _fake_gendata_main(args):
        captured["args"] = args

    monkeypatch.setattr("needle.dataset.generate.main", _fake_gendata_main)
    monkeypatch.setattr(
        sys, "argv",
        [
            "needle", "generate-data",
            "--tools-file", "tv_remote_tools.json",
            "--language", "Portuguese",
            "--backend", "openai",
            "--api-base", "http://10.1.82.47:8000/v1",
            "--dry-run",
            "--output-jsonl", "out.jsonl",
        ],
    )

    cli.main()

    args = captured["args"]
    assert args.tools_file == "tv_remote_tools.json"
    assert args.language == "Portuguese"
    assert args.backend == "openai"
    assert args.api_base == "http://10.1.82.47:8000/v1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `AttributeError: 'Namespace' object has no attribute 'backend'`.

- [ ] **Step 3: Add the CLI flags**

Em `needle/cli.py:215-223`, troque:

```python
    p = sub.add_parser("generate-data", add_help=False)
    p.add_argument("--num-samples", type=int, default=500, help="Number of samples to generate")
    p.add_argument("--batch-size", type=int, default=25, help="Examples per Gemini call")
    p.add_argument("--workers", type=int, default=8, help="Parallel Gemini calls")
    p.add_argument("--model", type=str, default=None, help="Gemini model override")
    p.add_argument("--dry-run", action="store_true", help="Generate only, skip save and upload")
    p.add_argument("--output-jsonl", type=str, default=None, help="Also save raw generations to JSONL")
    p.add_argument("--upload-every", type=int, default=None, help="Merge+upload every N samples")
```

por:

```python
    p = sub.add_parser("generate-data", add_help=False)
    p.add_argument("--num-samples", type=int, default=500, help="Number of samples to generate")
    p.add_argument("--batch-size", type=int, default=25, help="Examples per Gemini call")
    p.add_argument("--workers", type=int, default=8, help="Parallel Gemini calls")
    p.add_argument("--model", type=str, default=None, help="Gemini model override")
    p.add_argument("--dry-run", action="store_true", help="Generate only, skip save and upload")
    p.add_argument("--output-jsonl", type=str, default=None, help="Also save raw generations to JSONL")
    p.add_argument("--upload-every", type=int, default=None, help="Merge+upload every N samples")
    p.add_argument("--backend", type=str, default="gemini", choices=["gemini", "openai"],
                   help="LLM backend for data generation (default: gemini)")
    p.add_argument("--api-base", type=str, default=None,
                   help="Base URL for the OpenAI-compatible endpoint (required when --backend openai)")
    p.add_argument("--tools-file", type=str, default=None,
                   help="Path to a JSON file with a fixed tool list to use for every generated example")
    p.add_argument("--language", type=str, default=None,
                   help="Force a single language for all generated examples (default: cycle through all supported languages)")
```

- [ ] **Step 4: Run test to verify CLI parsing passes (main() wiring still missing)**

Run: `pytest tests/test_cli.py -v`
Expected: 2 passed (o dispatch em `cli.py` já repassa `args` inteiro para `gendata_main`, então só o parsing precisava dos novos atributos).

- [ ] **Step 5: Write the failing test for `generate.main()` wiring**

Adicione a `tests/dataset/test_generate.py`:

```python
import argparse


def test_main_loads_tools_file_and_forwards_backend_and_language(tmp_path, monkeypatch):
    fixed = [{"name": "send_key", "description": "d", "parameters": {}}]
    tools_file = tmp_path / "tv_remote_tools.json"
    tools_file.write_text(json.dumps(fixed))
    output_jsonl = tmp_path / "out.jsonl"

    captured = {}

    def _fake_make_clients(backend="gemini", api_base=None):
        captured["backend"] = backend
        captured["api_base"] = api_base
        return ["client"]

    def _fake_generate_all(chunk_size, workers, batch_size, model, client_pool=None,
                            fixed_tools=None, language_override=None):
        captured["fixed_tools"] = fixed_tools
        captured["language_override"] = language_override
        return [{"query": "q", "tools": "[]", "answers": "[]"}]

    monkeypatch.setattr(generate, "make_clients", _fake_make_clients)
    monkeypatch.setattr(generate, "generate_all", _fake_generate_all)

    args = argparse.Namespace(
        num_samples=1, workers=1, batch_size=1, model="diffusion-gemma",
        dry_run=True, output_jsonl=str(output_jsonl), upload_every=100000,
        backend="openai", api_base="http://10.1.82.47:8000/v1",
        tools_file=str(tools_file), language="Portuguese",
    )
    generate.main(args)

    assert captured["backend"] == "openai"
    assert captured["api_base"] == "http://10.1.82.47:8000/v1"
    assert captured["fixed_tools"] == fixed
    assert captured["language_override"] == "Portuguese"
    assert output_jsonl.exists()
```

- [ ] **Step 6: Run test to verify it fails**

Run: `pytest tests/dataset/test_generate.py -v -k tools_file_and_forwards`
Expected: FAIL — `make_clients() got an unexpected keyword argument 'backend'` não é chamado ainda com esses kwargs (o `main()` atual chama `make_clients()` sem args).

- [ ] **Step 7: Wire `main()`**

Em `needle/dataset/generate.py:1835-1837`, troque:

```python
def main(args):
    client_pool = ClientPool(make_clients())
```

por:

```python
def main(args):
    fixed_tools = None
    if getattr(args, "tools_file", None):
        with open(args.tools_file) as f:
            fixed_tools = json.load(f)

    client_pool = ClientPool(make_clients(
        backend=getattr(args, "backend", "gemini"),
        api_base=getattr(args, "api_base", None),
    ))
```

E na linha ~1855, troque:

```python
        examples = generate_all(chunk_size, args.workers, args.batch_size, args.model, client_pool=client_pool)
```

por:

```python
        examples = generate_all(
            chunk_size, args.workers, args.batch_size, args.model,
            client_pool=client_pool,
            fixed_tools=fixed_tools,
            language_override=getattr(args, "language", None),
        )
```

(Os usos de `getattr` com default preservam o comportamento do bloco legado `if __name__ == "__main__":` no fim do arquivo, que não define esses novos atributos — fora de escopo, sem uso pelo comando `needle generate-data`.)

- [ ] **Step 8: Run test to verify it passes**

Run: `pytest tests/dataset/test_generate.py -v -k tools_file_and_forwards`
Expected: 1 passed

- [ ] **Step 9: Run full test suite for regressions**

Run: `pytest tests/ -v`
Expected: all passed

- [ ] **Step 10: Commit**

```bash
git add needle/cli.py needle/dataset/generate.py tests/test_cli.py tests/dataset/test_generate.py
git commit -m "Wire generate-data CLI flags for OpenAI backend and fixed tool domains"
```

---

### Task 6: Gerar o dataset de TV via DiffusionGemma

Tarefa operacional — não há código novo, apenas execução e verificação.

- [ ] **Step 1: Export the API key (never write it to a file)**

Run (no terminal, não em nenhum script versionado):
```bash
export TOOLGEN_API_KEY=<a chave fornecida pelo usuário>
```

- [ ] **Step 2: Run generation**

Run (a partir de `/home/felipe/work/mini-llm especialista`):
```bash
needle generate-data \
  --backend openai \
  --api-base http://10.1.82.47:8000/v1 \
  --model diffusion-gemma \
  --tools-file needle/data/tv_remote_tools.json \
  --language Portuguese \
  --num-samples 700 \
  --batch-size 25 \
  --workers 8 \
  --dry-run \
  --output-jsonl tv_data.jsonl
```

Expected: barra de progresso do `tqdm` até ~700 exemplos, terminando com `Done. Total generated: ...` e `Raw JSONL: tv_data.jsonl`. Nenhum upload ao HuggingFace ocorre (`--dry-run`).

- [ ] **Step 3: Verify per-tool coverage meets the 120/tool minimum**

Run:
```bash
python3 -c "
import json, collections
counts = collections.Counter()
with open('tv_data.jsonl') as f:
    for line in f:
        ex = json.loads(line)
        for call in json.loads(ex['answers']):
            counts[call['name']] += 1
print(dict(counts))
"
```

Expected: cada uma de `send_key`, `launch_app`, `send_text` com contagem ≥ 120 (idealmente ~200). Se alguma tool ficar abaixo de 120, rode novamente `needle generate-data` com `--num-samples` maior, acrescentando ao mesmo `tv_data.jsonl` (o comando abre o arquivo em modo append).

- [ ] **Step 4: Do not commit `tv_data.jsonl`**

Adicione ao `.gitignore` (se ainda não estiver coberto por um padrão existente):
```bash
grep -qxF 'tv_data.jsonl' .gitignore || echo 'tv_data.jsonl' >> .gitignore
git add .gitignore
git commit -m "Ignore generated TV remote dataset"
```

---

### Task 7: Finetune e gate de qualidade

Tarefa operacional.

- [ ] **Step 1: Run finetune**

Run:
```bash
needle finetune tv_data.jsonl
```

Expected: baixa o checkpoint base do HuggingFace, faz split por tool, treina, e imprime duas linhas `BASE_EVAL:{...}` e `FINETUNED_EVAL:{...}` (JSON), além de `Base: call_f1=...` e `Finetuned: call_f1=...` legíveis.

- [ ] **Step 2: Check the acceptance gate**

Extraia `call_f1` de `FINETUNED_EVAL`:
```bash
needle finetune tv_data.jsonl 2>&1 | tee finetune_output.log
grep "FINETUNED_EVAL:" finetune_output.log | sed 's/FINETUNED_EVAL://' | python3 -c "import json,sys; print(json.load(sys.stdin)['call_f1'])"
```

Expected: valor ≥ `0.90`. Se abaixo, volte à Task 6 e gere mais dados (aumentar `--num-samples`) ou revisar diversidade de `call_type` antes de prosseguir — **não** avance para a Parte 2 com um checkpoint abaixo do gate.

- [ ] **Step 3: Locate the promoted checkpoint**

Run:
```bash
ls -la checkpoints/*_best.pkl
```

Expected: um arquivo `.pkl`, o mais recente. Anote o caminho absoluto — será usado como `CHECKPOINT_PATH` na Parte 2.

- [ ] **Step 4: Do not commit checkpoints or logs**

```bash
grep -qxF 'checkpoints/' .gitignore || echo 'checkpoints/' >> .gitignore
grep -qxF 'finetune_output.log' .gitignore || echo 'finetune_output.log' >> .gitignore
git add .gitignore
git commit -m "Ignore local checkpoints and finetune logs"
```

---

## Parte 2 — Bridge (`~/work/tv_voice_bridge`, projeto novo)

### Task 8: Scaffold do projeto

**Files:**
- Create: `~/work/tv_voice_bridge/pyproject.toml`
- Create: `~/work/tv_voice_bridge/tv_voice_bridge/__init__.py`
- Create: `~/work/tv_voice_bridge/tv_voice_bridge/config.py`
- Create: `~/work/tv_voice_bridge/tests/__init__.py`

**Interfaces:**
- Produces: `tv_voice_bridge.config.CHECKPOINT_PATH: str`, `tv_voice_bridge.config.CONTROLE_TV_BASE_URL: str`, `tv_voice_bridge.config.TOOLS_FILE: str` — usados por Tasks 10-12.

- [ ] **Step 1: Create the directory structure**

```bash
mkdir -p ~/work/tv_voice_bridge/tv_voice_bridge ~/work/tv_voice_bridge/tests
touch ~/work/tv_voice_bridge/tv_voice_bridge/__init__.py
touch ~/work/tv_voice_bridge/tests/__init__.py
cd ~/work/tv_voice_bridge && git init
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "tv-voice-bridge"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "fastapi",
    "uvicorn",
    "httpx",
    "needle @ file:///home/felipe/work/mini-llm especialista",
]

[project.optional-dependencies]
dev = ["pytest"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["tv_voice_bridge*"]
```

- [ ] **Step 3: Write `config.py`**

```python
# tv_voice_bridge/config.py
import os

CHECKPOINT_PATH = os.environ["CHECKPOINT_PATH"]
CONTROLE_TV_BASE_URL = os.environ.get("CONTROLE_TV_BASE_URL", "http://localhost:8000")
TOOLS_FILE = os.environ["TOOLS_FILE"]
```

- [ ] **Step 4: Install and verify import**

```bash
cd ~/work/tv_voice_bridge
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
CHECKPOINT_PATH=/tmp/x TOOLS_FILE=/tmp/y python3 -c "from tv_voice_bridge import config; print(config.CONTROLE_TV_BASE_URL)"
```

Expected: imprime `http://localhost:8000`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml tv_voice_bridge tests
git commit -m "Scaffold tv_voice_bridge project"
```

---

### Task 9: Fuzzy matcher de nome de TV

**Files:**
- Create: `tv_voice_bridge/matcher.py`
- Test: `tests/test_matcher.py`

**Interfaces:**
- Consumes: nada.
- Produces: `match_tv_name(spoken_name: str, tvs: list[dict]) -> dict | None`, onde cada item de `tvs` é um dict com pelo menos a chave `"name"` (formato retornado por `GET /api/tvs` do `controle_tv_philips`). Usado por Task 12 (`server.py`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_matcher.py
from tv_voice_bridge.matcher import match_tv_name


def test_exact_match_case_insensitive():
    tvs = [{"id": "1", "name": "tv 1"}, {"id": "2", "name": "TV 2"}]
    result = match_tv_name("TV 1", tvs)
    assert result["id"] == "1"


def test_number_word_normalization():
    tvs = [{"id": "1", "name": "TV 1"}, {"id": "2", "name": "TV 2"}]
    result = match_tv_name("TV Um", tvs)
    assert result["id"] == "1"


def test_partial_name_match():
    tvs = [{"id": "1", "name": "TV da Sala"}, {"id": "2", "name": "TV do Quarto"}]
    result = match_tv_name("sala", tvs)
    assert result["id"] == "1"


def test_no_match_returns_none():
    tvs = [{"id": "1", "name": "TV 1"}, {"id": "2", "name": "TV 2"}]
    assert match_tv_name("TV 9", tvs) is None


def test_empty_tv_list_returns_none():
    assert match_tv_name("TV 1", []) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_matcher.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tv_voice_bridge.matcher'`.

- [ ] **Step 3: Implement the matcher**

```python
# tv_voice_bridge/matcher.py
import unicodedata
from difflib import get_close_matches

_NUMBER_WORDS = {
    "zero": "0", "um": "1", "uma": "1", "dois": "2", "duas": "2",
    "tres": "3", "quatro": "4", "cinco": "5", "seis": "6",
    "sete": "7", "oito": "8", "nove": "9", "dez": "10",
}


def _normalize(name):
    stripped = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    stripped = stripped.lower().strip()
    words = [_NUMBER_WORDS.get(w, w) for w in stripped.split()]
    return " ".join(words)


def match_tv_name(spoken_name, tvs):
    """Resolve a spoken TV name against real TVs from GET /api/tvs.

    Returns the matching tv dict, or None if no TV matches confidently.
    """
    if not tvs or not spoken_name:
        return None

    normalized_spoken = _normalize(spoken_name)
    by_normalized = {_normalize(tv["name"]): tv for tv in tvs}

    if normalized_spoken in by_normalized:
        return by_normalized[normalized_spoken]

    for norm_name, tv in by_normalized.items():
        if normalized_spoken in norm_name or norm_name in normalized_spoken:
            return tv

    close = get_close_matches(normalized_spoken, by_normalized.keys(), n=1, cutoff=0.6)
    if close:
        return by_normalized[close[0]]

    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_matcher.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add tv_voice_bridge/matcher.py tests/test_matcher.py
git commit -m "Add fuzzy TV name matcher"
```

---

### Task 10: Cliente HTTP para `controle_tv_philips`

**Files:**
- Create: `tv_voice_bridge/controle_tv_client.py`
- Test: `tests/test_controle_tv_client.py`

**Interfaces:**
- Consumes: nada (usa `httpx` diretamente).
- Produces: `ControleTvClient(base_url: str, http_client: httpx.AsyncClient | None = None)` com métodos assíncronos `list_tvs(environment_id) -> list[dict]`, `send_key(tv_id, key, direction="SHORT") -> None`, `launch_app(tv_id, app) -> None`, `send_text(tv_id, text) -> None`. Usado por Task 12 (`server.py`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_controle_tv_client.py
import asyncio
import json

import httpx

from tv_voice_bridge.controle_tv_client import ControleTvClient


def _client_with_handler(handler):
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(base_url="http://tv-server", transport=transport)
    return ControleTvClient("http://tv-server", http_client=http_client)


def test_list_tvs_passes_environment_id_and_parses_json():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        return httpx.Response(200, json=[{"id": "1", "name": "TV 1"}])

    client = _client_with_handler(handler)
    result = asyncio.run(client.list_tvs("env-1"))

    assert result == [{"id": "1", "name": "TV 1"}]
    assert "environment_id=env-1" in captured["url"]


def test_send_key_posts_key_and_direction():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    client = _client_with_handler(handler)
    asyncio.run(client.send_key("tv-1", "POWER"))

    assert captured["path"] == "/api/tvs/tv-1/key"
    assert captured["body"] == {"key": "POWER", "direction": "SHORT"}


def test_launch_app_posts_app_name():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    client = _client_with_handler(handler)
    asyncio.run(client.launch_app("tv-1", "YouTube"))

    assert captured["path"] == "/api/tvs/tv-1/launch"
    assert captured["body"] == {"app": "YouTube"}


def test_send_text_posts_text():
    captured = {}

    def handler(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    client = _client_with_handler(handler)
    asyncio.run(client.send_text("tv-1", "hello"))

    assert captured["path"] == "/api/tvs/tv-1/text"
    assert captured["body"] == {"text": "hello"}


def test_non_2xx_response_raises():
    def handler(request):
        return httpx.Response(404, json={"detail": "TV não encontrada"})

    client = _client_with_handler(handler)
    try:
        asyncio.run(client.send_key("missing", "POWER"))
        assert False, "expected httpx.HTTPStatusError"
    except httpx.HTTPStatusError:
        pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_controle_tv_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tv_voice_bridge.controle_tv_client'`.

- [ ] **Step 3: Implement the client**

```python
# tv_voice_bridge/controle_tv_client.py
import httpx


class ControleTvClient:
    def __init__(self, base_url, http_client=None):
        self._client = http_client or httpx.AsyncClient(base_url=base_url, timeout=5.0)

    async def list_tvs(self, environment_id):
        resp = await self._client.get("/api/tvs", params={"environment_id": environment_id})
        resp.raise_for_status()
        return resp.json()

    async def send_key(self, tv_id, key, direction="SHORT"):
        resp = await self._client.post(f"/api/tvs/{tv_id}/key", json={"key": key, "direction": direction})
        resp.raise_for_status()

    async def launch_app(self, tv_id, app):
        resp = await self._client.post(f"/api/tvs/{tv_id}/launch", json={"app": app})
        resp.raise_for_status()

    async def send_text(self, tv_id, text):
        resp = await self._client.post(f"/api/tvs/{tv_id}/text", json={"text": text})
        resp.raise_for_status()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_controle_tv_client.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add tv_voice_bridge/controle_tv_client.py tests/test_controle_tv_client.py
git commit -m "Add async HTTP client for controle_tv_philips"
```

---

### Task 11: Wrapper de inferência do Needle

**Files:**
- Create: `tv_voice_bridge/needle_client.py`
- Test: `tests/test_needle_client.py`

**Interfaces:**
- Consumes: API pública do pacote `needle` (`needle.generate`, `needle.load_checkpoint`, `needle.get_tokenizer`, `needle.SimpleAttentionNetwork`).
- Produces: `NeedleClient(checkpoint_path: str, tools_json: str)` com método `infer(text: str) -> list[dict]` (levanta `json.JSONDecodeError` se a saída do modelo não for JSON válido). Usado por Task 12 (`server.py`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_needle_client.py
import json

import pytest

from tv_voice_bridge import needle_client as nc_module
from tv_voice_bridge.needle_client import NeedleClient


def test_infer_calls_generate_with_expected_args(monkeypatch):
    captured = {}

    def _fake_load_checkpoint(path):
        captured["checkpoint_path"] = path
        return ("params", "config")

    def _fake_generate(model, params, tokenizer, query, tools, stream, constrained):
        captured["call"] = {
            "params": params, "tokenizer": tokenizer, "query": query,
            "tools": tools, "stream": stream, "constrained": constrained,
        }
        return json.dumps([{"name": "send_key", "arguments": {"tv_name": "TV 1", "key": "POWER"}}])

    monkeypatch.setattr(nc_module, "load_checkpoint", _fake_load_checkpoint)
    monkeypatch.setattr(nc_module, "SimpleAttentionNetwork", lambda config: f"model({config})")
    monkeypatch.setattr(nc_module, "get_tokenizer", lambda: "tokenizer")
    monkeypatch.setattr(nc_module, "generate", _fake_generate)

    tools_json = json.dumps([{"name": "send_key", "description": "d", "parameters": {}}])
    client = NeedleClient("/path/to/checkpoint.pkl", tools_json)
    result = client.infer("desliga a tv 1")

    assert captured["checkpoint_path"] == "/path/to/checkpoint.pkl"
    assert captured["call"]["query"] == "desliga a tv 1"
    assert captured["call"]["tools"] == tools_json
    assert captured["call"]["stream"] is False
    assert captured["call"]["constrained"] is True
    assert result == [{"name": "send_key", "arguments": {"tv_name": "TV 1", "key": "POWER"}}]


def test_infer_raises_on_malformed_model_output(monkeypatch):
    monkeypatch.setattr(nc_module, "load_checkpoint", lambda path: ("params", "config"))
    monkeypatch.setattr(nc_module, "SimpleAttentionNetwork", lambda config: "model")
    monkeypatch.setattr(nc_module, "get_tokenizer", lambda: "tokenizer")
    monkeypatch.setattr(nc_module, "generate", lambda *a, **kw: "not json")

    client = NeedleClient("/path/to/checkpoint.pkl", "[]")
    with pytest.raises(json.JSONDecodeError):
        client.infer("texto qualquer")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_needle_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tv_voice_bridge.needle_client'`.

- [ ] **Step 3: Implement the wrapper**

```python
# tv_voice_bridge/needle_client.py
import json

from needle import generate, load_checkpoint, get_tokenizer, SimpleAttentionNetwork


class NeedleClient:
    def __init__(self, checkpoint_path, tools_json):
        params, model_config = load_checkpoint(checkpoint_path)
        self._params = params
        self._model = SimpleAttentionNetwork(model_config)
        self._tokenizer = get_tokenizer()
        self._tools_json = tools_json

    def infer(self, text):
        raw = generate(
            self._model,
            self._params,
            self._tokenizer,
            text,
            tools=self._tools_json,
            stream=False,
            constrained=True,
        )
        return json.loads(raw)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_needle_client.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add tv_voice_bridge/needle_client.py tests/test_needle_client.py
git commit -m "Add Needle inference wrapper"
```

---

### Task 12: Endpoint FastAPI `POST /command`

**Files:**
- Create: `tv_voice_bridge/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `match_tv_name` (Task 9), `ControleTvClient` (Task 10), `NeedleClient` (Task 11), `config` (Task 8).
- Produces: app FastAPI `tv_voice_bridge.server.app` com `POST /command` (body `{"text": str, "environment_id": str}` → `{}` sempre, 200), mais `get_needle_client`/`get_tv_client` como FastAPI dependencies sobrescrevíveis em teste via `app.dependency_overrides`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_server.py
import json

from fastapi.testclient import TestClient

from tv_voice_bridge.server import app, get_needle_client, get_tv_client


class _FakeNeedleClient:
    def __init__(self, calls_json):
        self._calls_json = calls_json

    def infer(self, text):
        return json.loads(self._calls_json)


class _FakeTvClient:
    def __init__(self, tvs):
        self._tvs = tvs
        self.executed = []

    async def list_tvs(self, environment_id):
        return self._tvs

    async def send_key(self, tv_id, key, direction="SHORT"):
        self.executed.append(("send_key", tv_id, key, direction))

    async def launch_app(self, tv_id, app_name):
        self.executed.append(("launch_app", tv_id, app_name))

    async def send_text(self, tv_id, text):
        self.executed.append(("send_text", tv_id, text))


def _override(needle_client, tv_client):
    app.dependency_overrides[get_needle_client] = lambda: needle_client
    app.dependency_overrides[get_tv_client] = lambda: tv_client


def test_command_executes_matching_tool_call():
    calls = json.dumps([{"name": "send_key", "arguments": {"tv_name": "TV 1", "key": "POWER"}}])
    needle_client = _FakeNeedleClient(calls)
    tv_client = _FakeTvClient([{"id": "tv-1", "name": "TV 1"}])
    _override(needle_client, tv_client)

    client = TestClient(app)
    resp = client.post("/command", json={"text": "desliga a tv 1", "environment_id": "env-1"})

    assert resp.status_code == 200
    assert tv_client.executed == [("send_key", "tv-1", "POWER", "SHORT")]
    app.dependency_overrides.clear()


def test_command_launch_app():
    calls = json.dumps([{"name": "launch_app", "arguments": {"tv_name": "TV 1", "app": "YouTube"}}])
    needle_client = _FakeNeedleClient(calls)
    tv_client = _FakeTvClient([{"id": "tv-1", "name": "TV 1"}])
    _override(needle_client, tv_client)

    client = TestClient(app)
    resp = client.post("/command", json={"text": "abre youtube na tv 1", "environment_id": "env-1"})

    assert resp.status_code == 200
    assert tv_client.executed == [("launch_app", "tv-1", "YouTube")]
    app.dependency_overrides.clear()


def test_command_no_matching_tv_takes_no_action():
    calls = json.dumps([{"name": "send_key", "arguments": {"tv_name": "TV 9", "key": "POWER"}}])
    needle_client = _FakeNeedleClient(calls)
    tv_client = _FakeTvClient([{"id": "tv-1", "name": "TV 1"}])
    _override(needle_client, tv_client)

    client = TestClient(app)
    resp = client.post("/command", json={"text": "desliga a tv 9", "environment_id": "env-1"})

    assert resp.status_code == 200
    assert tv_client.executed == []
    app.dependency_overrides.clear()


def test_command_malformed_model_output_takes_no_action():
    class _BrokenNeedleClient:
        def infer(self, text):
            raise __import__("json").JSONDecodeError("bad", "not json", 0)

    tv_client = _FakeTvClient([{"id": "tv-1", "name": "TV 1"}])
    _override(_BrokenNeedleClient(), tv_client)

    client = TestClient(app)
    resp = client.post("/command", json={"text": "???", "environment_id": "env-1"})

    assert resp.status_code == 200
    assert tv_client.executed == []
    app.dependency_overrides.clear()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tv_voice_bridge.server'`.

- [ ] **Step 3: Implement the server**

```python
# tv_voice_bridge/server.py
import json
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from . import config
from .controle_tv_client import ControleTvClient
from .matcher import match_tv_name
from .needle_client import NeedleClient

LOGGER = logging.getLogger("tv_voice_bridge")

app = FastAPI()


@lru_cache
def get_needle_client():
    with open(config.TOOLS_FILE) as f:
        tools_json = f.read()
    return NeedleClient(config.CHECKPOINT_PATH, tools_json)


@lru_cache
def get_tv_client():
    return ControleTvClient(config.CONTROLE_TV_BASE_URL)


class CommandRequest(BaseModel):
    text: str
    environment_id: str


@app.post("/command")
async def command(
    payload: CommandRequest,
    needle_client: NeedleClient = Depends(get_needle_client),
    tv_client: ControleTvClient = Depends(get_tv_client),
):
    try:
        calls = needle_client.infer(payload.text)
    except (json.JSONDecodeError, TypeError):
        LOGGER.warning("Could not parse model output for text=%r", payload.text)
        return {}

    if not isinstance(calls, list):
        LOGGER.warning("Model output is not a list of tool calls: %r", calls)
        return {}

    tvs = await tv_client.list_tvs(payload.environment_id)
    for call in calls:
        await _execute_call(call, tvs, tv_client)
    return {}


async def _execute_call(call, tvs, tv_client):
    if not isinstance(call, dict):
        LOGGER.warning("Malformed tool call: %r", call)
        return
    name = call.get("name")
    args = call.get("arguments") or {}
    tv_name = args.get("tv_name")
    tv = match_tv_name(tv_name, tvs) if tv_name else None
    if tv is None:
        LOGGER.warning("No matching TV for name=%r (tool=%s)", tv_name, name)
        return
    try:
        if name == "send_key":
            await tv_client.send_key(tv["id"], args["key"])
        elif name == "launch_app":
            await tv_client.launch_app(tv["id"], args["app"])
        elif name == "send_text":
            await tv_client.send_text(tv["id"], args["text"])
        else:
            LOGGER.warning("Unknown tool call: %r", name)
    except Exception:
        LOGGER.exception("Failed to execute %s on TV %s", name, tv["id"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_server.py -v`
Expected: 4 passed

- [ ] **Step 5: Run the full bridge test suite**

Run: `pytest tests/ -v`
Expected: all passed

- [ ] **Step 6: Commit**

```bash
git add tv_voice_bridge/server.py tests/test_server.py
git commit -m "Add POST /command bridge endpoint"
```

---

### Task 13: README e verificação manual ponta a ponta

**Files:**
- Create: `~/work/tv_voice_bridge/README.md`

**Interfaces:**
- Produces: instruções operacionais — sem interface de código.

- [ ] **Step 1: Write the README**

```markdown
# TV Voice Bridge

Serviço que recebe um comando de texto + `environment_id`, roda inferência
do Needle finetunado para controle de TV, e executa a ação via API do
`controle_tv_philips`.

## Configuração

Variáveis de ambiente obrigatórias:

- `CHECKPOINT_PATH`: caminho do checkpoint finetunado (`checkpoints/*_best.pkl`
  gerado por `needle finetune` no repo `mini-llm especialista`).
- `TOOLS_FILE`: caminho para `tv_remote_tools.json` (mesmo schema usado na
  geração de dados).
- `CONTROLE_TV_BASE_URL` (opcional, default `http://localhost:8000`): URL do
  `controle_tv_philips`.

## Rodar

```bash
export CHECKPOINT_PATH=/home/felipe/work/mini-llm\ especialista/checkpoints/<nome>_best.pkl
export TOOLS_FILE=/home/felipe/work/mini-llm\ especialista/needle/data/tv_remote_tools.json
export CONTROLE_TV_BASE_URL=http://localhost:8000
uvicorn tv_voice_bridge.server:app --host 0.0.0.0 --port 8100
```

## Testar

```bash
curl -X POST http://localhost:8100/command \
  -H "Content-Type: application/json" \
  -d '{"text": "aumenta o volume da tv 2", "environment_id": "<id do ambiente>"}'
```

Sempre retorna `{}` — erros (TV não encontrada, tool call inválida) são
apenas logados no console do servidor, sem feedback de erro na resposta.
```

- [ ] **Step 2: Manual sanity check of the finetuned checkpoint (before wiring the bridge)**

A partir de `/home/felipe/work/mini-llm especialista`:
```bash
needle run --checkpoint checkpoints/<nome>_best.pkl \
  --query "aumenta o volume da tv 2" \
  --tools "$(cat needle/data/tv_remote_tools.json)"
```

Expected: saída decodificada contém `send_key` com `"tv_name": "TV 2"` e uma tecla de volume (`VOLUME_UP`).

- [ ] **Step 3: Manual end-to-end check with the bridge running**

Com o `controle_tv_philips` rodando em `:8000` (com pelo menos um ambiente e uma TV cadastrados) e o bridge rodando em `:8100` (Step 1 do README acima):

```bash
curl -X POST http://localhost:8100/command \
  -H "Content-Type: application/json" \
  -d '{"text": "liga a tv 1", "environment_id": "<id real do ambiente>"}'
```

Expected: resposta `{}`, e a TV real recebe o comando `POWER` (verificar fisicamente ou pelo log do `controle_tv_philips`).

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "Add tv_voice_bridge README and manual verification steps"
```

---

## Self-Review

**1. Cobertura da spec:**
- Schema de 3 tools → Task 1. ✅
- Backend OpenAI-compatible (DiffusionGemma/GB10, chave só em env var) → Tasks 2, 6. ✅
- Modo de tools fixas → Tasks 3, 4, 5. ✅
- Geração em português → Task 4 (`language_override`), Task 6 (`--language Portuguese`). ✅
- Meta ~200/tool, mínimo 120/tool → Task 6 Step 3 (verificação explícita). ✅
- Finetune existente + gate `call_f1 ≥ 0.90` → Task 7. ✅
- Bridge como serviço separado, único endpoint `POST /command` → Tasks 8-12. ✅
- Fuzzy match de `tv_name` (case, número por extenso, nomes parciais) → Task 9. ✅
- Fluxo de 5 passos (inferência → parse → GET tvs → match → chamada HTTP) → Task 12 (`command`/`_execute_call`). ✅
- Erro: logar e não executar, sem resposta estruturada → Task 12 (`_execute_call`, `except`, retorno sempre `{}`). ✅
- Config via env vars (`CHECKPOINT_PATH`, `CONTROLE_TV_BASE_URL`, `TOOLS_FILE`) → Task 8. ✅
- Testes: matcher, integração com mock do `controle_tv_philips`, checagem manual, gate de `call_f1` → Tasks 9, 10, 12, 13, 7. ✅

**2. Placeholder scan:** nenhum "TBD"/"similar to Task N"/passo sem código — todos os steps de código têm blocos completos.

**3. Consistência de tipos/assinaturas:**
- `generate_batch(client_pool, batch_size, rng, model, language="English", fixed_tools=None)` — mesma assinatura em Tasks 3, 4, 5. ✅
- `generate_all(num_samples, workers=8, batch_size=25, model=MODEL, client_pool=None, fixed_tools=None, language_override=None)` — mesma assinatura em Tasks 4, 5. ✅
- `make_clients(backend="gemini", api_base=None)` — mesma assinatura em Tasks 2, 5. ✅
- `ControleTvClient.list_tvs/send_key/launch_app/send_text` — mesmos nomes/parâmetros em Tasks 10, 12. ✅
- `NeedleClient(checkpoint_path, tools_json).infer(text) -> list[dict]` — mesma interface em Tasks 11, 12. ✅
- `match_tv_name(spoken_name, tvs) -> dict | None` — mesma interface em Tasks 9, 12. ✅

---

**Plan complete and saved to `docs/superpowers/plans/2026-07-14-tv-remote-finetune-plan.md`. Two execution options:**

**1. Subagent-Driven (recommended)** — dispatco um subagent novo por task, com revisão em duas etapas entre elas, iteração rápida.

**2. Inline Execution** — executo as tasks nesta sessão via `executing-plans`, em lotes com checkpoints para revisão.

**Which approach?**
