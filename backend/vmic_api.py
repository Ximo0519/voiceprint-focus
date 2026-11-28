"""场景四（虚拟麦克风）的后端控制。

只做三件事：列音频端点、启动一个受管的 vmic 子进程、停止它。
不做：安装虚拟声卡、改系统默认设备、模拟键盘。
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
LOG_PATH = Path(__file__).resolve().parent / "data" / "vmic.log"

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_meta: dict = {}


def _brief(d: dict, virtual: bool) -> dict:
    return {"index": d["index"], "name": d["name"], "hostapi": d["hostapi"],
            "sr": d["sr"], "virtual": virtual}


def endpoints() -> dict:
    """列出端点。失败时返回 ok=False + 原因，由前端显示降级提示。"""
    try:
        if str(APP_DIR) not in sys.path:
            sys.path.insert(0, str(APP_DIR))
        from vmic.audio import devices, looks_virtual
        ins = devices("in")
        outs = devices("out")
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "inputs": [], "outputs": []}
    return {
        "ok": True,
        "error": "",
        "inputs": [_brief(d, looks_virtual(d["name"])) for d in ins],
        "outputs": [_brief(d, looks_virtual(d["name"])) for d in outs],
        "virtual_outputs": [d["name"] for d in outs if looks_virtual(d["name"])],
    }


def log_tail(n: int = 40) -> str:
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-n:]
        return "".join(lines)[-8000:]
    except FileNotFoundError:
        return ""


def status() -> dict:
    with _lock:
        running = _proc is not None and _proc.poll() is None
        code = None if _proc is None else _proc.poll()
        meta = dict(_meta)
    started = meta.get("started_at") or 0
    return {
        "running": running,
        "pid": meta.get("pid"),
        "exit_code": code,
        "started_at": started,
        "elapsed_s": round(time.time() - started, 1) if running and started else 0,
        "profile": meta.get("profile", ""),
        "input": meta.get("input", ""),
        "output": meta.get("output", ""),
        "post_denoise": meta.get("post_denoise", ""),
        "warning": meta.get("warning", ""),
        "log_tail": log_tail(),
    }


def start(profile: str, input_spec: str, output_spec: str, post_denoise: str) -> dict:
    """启动 vmic run。返回 {ok, error, status}。"""
    global _proc, _meta
    with _lock:
        if _proc is not None and _proc.poll() is None:
            return {"ok": False, "error": "虚拟麦克风已在运行", "status": status()}
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "vmic", "run",
               "--profile", profile, "--threads", "1", "--buffer", "60",
               "--post-denoise", post_denoise or "on", "--no-hotkey"]
        if input_spec:
            cmd += ["--input", input_spec]
        if output_spec:
            cmd += ["--output", output_spec]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(APP_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        log = open(LOG_PATH, "w", encoding="utf-8")
        try:
            _proc = subprocess.Popen(
                cmd, cwd=str(APP_DIR), env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:  # noqa: BLE001
            log.close()
            return {"ok": False, "error": f"启动失败：{type(e).__name__}: {e}", "status": status()}
        finally:
            try:
                log.close()
            except Exception:  # noqa: BLE001
                pass
        _meta = {"pid": _proc.pid, "started_at": time.time(), "profile": profile,
                 "input": input_spec, "output": output_spec, "post_denoise": post_denoise}
        proc = _proc
    # 给模型加载与端点打开留时间；提前退出就当作失败，把日志尾巴交给前端
    time.sleep(2.0)
    if proc.poll() is not None:
        return {"ok": False, "error": f"进程已退出（code {proc.returncode}）", "status": status()}
    return {"ok": True, "error": "", "status": status()}


def stop() -> dict:
    global _proc
    with _lock:
        proc = _proc
    if proc is None or proc.poll() is not None:
        return {"ok": True, "error": "", "status": status()}
    proc.terminate()
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        proc.kill()
    return {"ok": True, "error": "", "status": status()}
