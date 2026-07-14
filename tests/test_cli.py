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
