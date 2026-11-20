"""The packaged-build self-test must pass (this is what CI runs on the .exe)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app import run_self_test  # noqa: E402


def test_self_test_reports_success(tmp_path):
    output = tmp_path / "self-test.json"
    code = run_self_test(str(output))

    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0, report
    assert report["ok"] is True
    assert report["error"] if "error" in report else True
    assert report["checks"]["database"] is True
    assert report["checks"]["grounded_prompt"] is True
    assert report["checks"]["question_detection"] is True
    assert report["checks"]["gui_pages"] == 7
    assert report["checks"]["retrieval"] is True
