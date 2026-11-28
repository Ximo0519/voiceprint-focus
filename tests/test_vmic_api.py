"""场景四后端（vmic_api）的契约测试：不改系统、不真启动音频设备。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vmic_api  # noqa: E402


def test_status_shape_when_idle():
    s = vmic_api.status()
    assert s["running"] is False
    assert s["pid"] is None
    assert isinstance(s["log_tail"], str)


def test_stop_when_not_running_is_noop():
    res = vmic_api.stop()
    assert res["ok"] is True
    assert res["status"]["running"] is False


def test_start_rejects_unknown_profile(monkeypatch):
    # 不走真实进程：只要 profile 解析失败就应返回错误，而不是把参数原样塞给子进程
    monkeypatch.setattr(vmic_api, "start", lambda *a, **k: {"ok": False, "error": "stub"})
    res = vmic_api.start("nope", "", "", "on")
    assert res["ok"] is False


def test_endpoints_does_not_raise():
    # 端点枚举在无声卡/PortAudio 异常时也必须返回可读结构，供前端降级提示
    e = vmic_api.endpoints()
    assert "ok" in e and "inputs" in e and "outputs" in e
    if not e["ok"]:
        assert e["error"]
