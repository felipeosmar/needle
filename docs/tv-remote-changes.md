# TV Remote Finetune — mudanças no `needle`

Documentação do que foi criado/modificado neste repositório para dar suporte ao
domínio "controle de TV por voz" (Parte 1 do projeto "TV Remote Solution" —
veja o README de integração em [`tv-remote-solution`](https://github.com/felipeosmar/tv-remote-solution)).

Plano completo: `docs/superpowers/plans/2026-07-14-tv-remote-finetune-plan.md`.

## Arquivos novos

- **`needle/data/tv_remote_tools.json`** — schema das 3 tools de controle de TV,
  fonte única de verdade consumida tanto pela geração de dados aqui quanto pelo
  `tv_voice_bridge` (via `TOOLS_FILE`):
  - `send_key(tv_name, key, direction="SHORT")` — `key` é um enum de 20 valores
    (POWER, VOLUME_UP/DOWN, HOME, BACK, setas, números, etc.)
  - `launch_app(tv_name, app)`
  - `send_text(tv_name, text)`
- **`tests/dataset/test_tv_remote_tools.py`** — valida a estrutura do schema
  (nomes de tools, parâmetros obrigatórios, enum completo de `key`).
- **`tests/dataset/test_generate.py`** (190 linhas) — cobre o backend
  OpenAI-compatible, o modo `fixed_tools`, e `language_override`; inclui
  `test_make_clients_gemini_backend_unchanged` para garantir que o caminho
  Gemini original não regrediu.
- **`tests/test_cli.py`** — cobre as novas flags do `needle generate-data`.

## Arquivos modificados

### `needle/dataset/generate.py`
Mudanças **aditivas** — todo parâmetro novo tem default `None`/comportamento
antigo preservado; o caminho Gemini existente continua coberto por teste.

- `make_clients(backend="gemini", api_base=None)` — antes só instanciava
  clientes Gemini; agora aceita `backend="openai"` e monta um
  `_OpenAICompatClient` (classe nova) apontando para `api_base`, usado para
  falar com um endpoint OpenAI-compatible (ex: DiffusionGemma/GB10). A chave
  de API é lida **apenas** de `TOOLGEN_API_KEY` no ambiente — nunca aparece em
  código ou config versionada.
- `generate_batch(client_pool, batch_size, rng, model, language="English", fixed_tools=None)` —
  novo parâmetro `fixed_tools`: quando presente, o batch é gerado apenas sobre
  esse conjunto fixo de tools (em vez de sortear/sintetizar tools aleatórias),
  usado para gerar exemplos só do domínio de controle de TV. Toda a lógica de
  mutação de tools (overlap injection, rephrase) já existente é pulada quando
  `fixed_tools is not None` — o parâmetro é somente-leitura entre threads
  paralelas (ver observação de thread-safety abaixo).
- `generate_all(num_samples, workers=8, batch_size=25, model=MODEL, client_pool=None, fixed_tools=None, language_override=None)` —
  repassa `fixed_tools`/`language_override` para cada `generate_batch` disparado
  pelo pool de workers.
- `_resolve_call_type_for_fixed_tools` (novo, privado) — quando `fixed_tools`
  está ativo, força um call_type que sempre usa alguma tool do conjunto fixo
  (o domínio da TV nunca gera o exemplo negativo "nenhuma tool necessária" —
  decisão consciente, já que o bridge sempre apresenta as 3 tools).

> **Nota de thread-safety:** todas as threads de batch paralelas compartilham o
> mesmo objeto `fixed_tools` (lista). Isso é seguro porque toda mutação de
> tools (`tools[idx]=...`, `tools.insert`, rephrase) está protegida por guards
> `if fixed_tools is None`. Uma futura edição que remova esses guards
> reintroduziria uma condição de corrida.

### `needle/cli.py`
Novas flags em `generate-data`, todas opcionais com comportamento antigo como
default:
- `--backend {gemini,openai}` (default `gemini`)
- `--api-base` (usado só com `--backend openai`)
- `--tools-file` (aponta para um JSON de tools fixas, ex:
  `needle/data/tv_remote_tools.json`)
- `--language` (override do idioma de geração, ex: `Portuguese`)

### `.gitignore`
- `checkpoints/` e `finetune_output.log` ignorados (artefatos locais de
  finetune, não versionados).
- `tv_data.jsonl` (dataset gerado) ignorado.
- Negação `!needle/data/` mantida para que `tv_remote_tools.json` (o schema,
  que É versionado) continue rastreado apesar do padrão acima.

### `pyproject.toml` / `requirements.txt`
- Dependência do cliente `openai` adicionada (usada por `_OpenAICompatClient`).

## Geração de dados e finetune (execução, não código)

- Dataset gerado: ~200 exemplos por tool (600 total), acima do mínimo de
  120/tool exigido pelo gate interno do `needle finetune`.
- Geração em português via `--language Portuguese`.
- Finetune executado com o checkpoint resultante aprovado no gate de aceite:
  **`call_f1 = 0.9157`** (≥ 0.90 exigido) — checkpoint
  `checkpoints/needle_finetuned_20260714150647_1223980_12_512_best.pkl`
  (não versionado, fica local/no ambiente de deploy do bridge).

## Compatibilidade com o modo Gemini existente

`needle generate-data` sem as novas flags continua funcionando exatamente como
antes — confirmado por teste dedicado
(`test_make_clients_gemini_backend_unchanged`) e por revisão final de branch
completa, que não encontrou nenhuma regressão no caminho antigo.
