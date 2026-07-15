import json
import os

TOOLS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "needle", "data", "tv_remote_tools.json"
)


def _load_tools():
    with open(TOOLS_PATH) as f:
        return json.load(f)


def test_tv_remote_tools_has_expected_tools():
    tools = _load_tools()
    names = {t["name"] for t in tools}
    # 3 tools originais (controle remoto) + 4 do navegador (webview_tv_philips)
    assert names == {
        "send_key", "launch_app", "send_text",
        "open_url", "reload_page", "clear_cache", "screenshot",
    }


def test_open_url_requires_url_param():
    tools = _load_tools()
    open_url = next(t for t in tools if t["name"] == "open_url")
    assert open_url["parameters"]["url"]["required"] is True
    assert open_url["parameters"]["url"]["type"] == "string"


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
    expected_values = [
        'POWER', 'HOME', 'BACK', 'MENU', 'DPAD_UP', 'DPAD_DOWN', 'DPAD_LEFT', 'DPAD_RIGHT',
        'DPAD_CENTER', 'VOLUME_UP', 'VOLUME_DOWN', 'MUTE', 'CHANNEL_UP', 'CHANNEL_DOWN',
        'MEDIA_PLAY_PAUSE', 'MEDIA_PLAY', 'MEDIA_PAUSE', 'MEDIA_NEXT', 'MEDIA_PREVIOUS', 'MEDIA_STOP'
    ]
    for value in expected_values:
        assert f"'{value}'" in key_desc, f"Expected value '{value}' not found in description"
