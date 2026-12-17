"""What every test run shares.

The test marked `voice` runs ffmpeg, whisper-cli and Piper with their model files. It is
left out of every run, whatever `-m` asks for, unless `CHIHOZHWA_VOICE_TESTS=1` is set:
the models are large, and the machine may be running something whose timings it would
disturb. Left out, it is reported as deselected, not as skipped, so it is never set up.
"""

import os

import pytest

VOICE_TESTS = "CHIHOZHWA_VOICE_TESTS"


def voice_tests_asked_for() -> bool:
    return os.environ.get(VOICE_TESTS) == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if voice_tests_asked_for():
        return
    left_out = [item for item in items if item.get_closest_marker("voice")]
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = [item for item in items if not item.get_closest_marker("voice")]
