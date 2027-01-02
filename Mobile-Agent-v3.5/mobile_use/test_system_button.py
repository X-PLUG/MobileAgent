"""
Tests for the system_button action in run_gui_owl_1_5_for_mobile.py.

Run from this directory:
    python -m unittest test_system_button -v

No device or model is needed: main() runs with a fake model that returns
fixed tool calls, and every ADB command is captured by mocking
subprocess.run in utils. openai and qwen_vl_utils are stubbed when they
are not installed; Pillow is required.
"""

import argparse
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image


def _stub_missing(name, **attrs):
    """Insert a dummy module into sys.modules if `name` cannot be imported."""
    try:
        importlib.import_module(name)
    except ImportError:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


_stub_missing("openai", OpenAI=mock.MagicMock())
_stub_missing("qwen_vl_utils", smart_resize=mock.MagicMock())

import run_gui_owl_1_5_for_mobile as runner  # noqa: E402


def _tool_call(arguments):
    block = json.dumps({"name": "mobile_use", "arguments": arguments})
    return "Action: next step.\n<tool_call>\n" + block + "\n</tool_call>"


class _FakeModel:
    """Stands in for GUIOwlWrapper and replays a fixed list of outputs."""

    outputs = []

    def __init__(self, *args, **kwargs):
        pass

    def predict_mm(self, messages):
        return _FakeModel.outputs.pop(0), None, None


class SystemButtonTest(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        Image.new("RGB", (108, 240), "white").save(buffer, format="PNG")
        self.png = buffer.getvalue()
        self.commands = []

    def _fake_run(self, cmd, *args, **kwargs):
        self.commands.append(cmd)
        if isinstance(cmd, list) and "screencap" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=self.png, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _run_agent(self, *arguments):
        """Run main() for one step per action, then terminate."""
        _FakeModel.outputs = [_tool_call(a) for a in arguments]
        _FakeModel.outputs.append(_tool_call({"action": "terminate", "status": "success"}))
        args = argparse.Namespace(
            adb_path="adb",
            device=None,
            api_key="key",
            base_url="http://localhost:8000/v1",
            model="gui-owl",
            instruction="Search for coffee",
            add_info="",
            max_steps=len(arguments) + 1,
            max_parse_retries=0,
            app_resolver_api_key=None,
            app_resolver_base_url=None,
            app_resolver_model="qwen-plus",
        )
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with mock.patch.object(runner, "parse_args", return_value=args), \
                        mock.patch.object(runner, "GUIOwlWrapper", _FakeModel), \
                        mock.patch("utils.subprocess.run", side_effect=self._fake_run), \
                        mock.patch("time.sleep"), \
                        mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                    runner.main()
            finally:
                os.chdir(cwd)
        shell = [c for c in self.commands if isinstance(c, str)]
        return shell, out.getvalue()

    def test_enter_sends_the_enter_keyevent(self):
        shell, _ = self._run_agent({"action": "system_button", "button": "Enter"})
        self.assertEqual(shell, ["adb shell input keyevent 66"])

    def test_menu_opens_the_recent_apps_screen(self):
        shell, _ = self._run_agent({"action": "system_button", "button": "Menu"})
        self.assertEqual(shell, ["adb shell input keyevent 187"])

    def test_back_still_sends_the_back_keyevent(self):
        shell, _ = self._run_agent({"action": "system_button", "button": "Back"})
        self.assertEqual(shell, ["adb shell input keyevent 4"])

    def test_unknown_button_is_reported_not_dropped_silently(self):
        shell, out = self._run_agent({"action": "system_button", "button": "Recents"})
        self.assertEqual(shell, [])
        self.assertIn("[WARN] Unsupported system button: Recents", out)


if __name__ == "__main__":
    unittest.main()
