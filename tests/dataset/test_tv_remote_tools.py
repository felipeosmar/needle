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
