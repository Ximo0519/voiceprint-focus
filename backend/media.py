"""场景一：媒体导入（视频转音频）。

只依赖 ffmpeg/ffprobe 可执行文件，不捆绑（许可原因）。
所有失败都转换成可读中文错误，交由接口层返回。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

WHITELIST = {".mp4", ".mov", ".m4a", ".wav", ".mp3", ".flac"}
MAX_BYTES = 200 * 1024 * 1024
MAX_DURATION_S = 30 * 60
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class MediaError(ValueError):
    """可读的媒体处理错误。"""


def _run(cmd: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        creationflags=CREATE_NO_WINDOW,
    )


def find_ffmpeg() -> str | None:
    for key in ("FFMPEG_PATH",):
        p = os.environ.get(key)
        if p and os.path.isfile(p):
            return p
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    p = os.environ.get("FFPROBE_PATH")
    if p and os.path.isfile(p):
        return p
    return shutil.which("ffprobe")


def install_hint() -> str:
    return (
        "未找到 ffmpeg。请任选其一：① winget install Gyan.FFmpeg；"
        "② 从 ffmpeg.org 下载后把 bin 目录加入 PATH；"
        "③ 设置环境变量 FFMPEG_PATH 指向 ffmpeg.exe。"
    )


def validate_upload(filename: str, size_bytes: int) -> None:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in WHITELIST:
        raise MediaError(
            f"不支持的格式 {ext or '(无扩展名)'}；当前支持："
            + "、".join(sorted(WHITELIST))
        )
    if size_bytes <= 0:
        raise MediaError("文件为空")
    if size_bytes > MAX_BYTES:
        raise MediaError(
            f"文件过大：{size_bytes / 1024 / 1024:.1f}MB，上限 {MAX_BYTES // 1024 // 1024}MB"
        )


def probe(path: str) -> dict:
    exe = find_ffprobe()
    if not exe:
        raise MediaError(install_hint())
    try:
        cp = _run(
            [
                exe, "-v", "error",
                "-show_entries",
                "format=duration,size:stream=codec_type,codec_name,sample_rate,channels",
                "-of", "json", path,
            ],
            timeout=60.0,
        )
    except subprocess.TimeoutExpired as e:
        raise MediaError("探测媒体信息超时") from e
    if cp.returncode != 0:
        tail = cp.stderr.decode("utf-8", "ignore").strip().splitlines()[-1:]
        raise MediaError("无法解析该文件：" + (tail[0] if tail else "ffprobe 失败"))
    data = json.loads(cp.stdout.decode("utf-8", "ignore") or "{}")
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(fmt.get("duration") or 0.0)
    if audio is None:
        raise MediaError("该文件不含音轨")
    if duration and duration > MAX_DURATION_S:
        raise MediaError(f"时长 {duration / 60:.1f} 分钟，超过上限 {MAX_DURATION_S // 60} 分钟")
    return {
        "duration_s": round(duration, 3),
        "size_bytes": int(fmt.get("size") or os.path.getsize(path)),
        "codec": audio.get("codec_name", ""),
        "sample_rate": int(audio.get("sample_rate") or 0),
        "channels": int(audio.get("channels") or 0),
    }


def extract_audio(src: str, dst: str, sample_rate: int = 16000) -> dict:
    """抽音轨并转 16k 单声道 PCM16 WAV。返回 probe 结果。"""
    exe = find_ffmpeg()
    if not exe:
        raise MediaError(install_hint())
    info = probe(src)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cmd = [
        exe, "-hide_banner", "-loglevel", "error", "-y",
        "-i", src, "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-c:a", "pcm_s16le", dst,
    ]
    try:
        cp = _run(cmd, timeout=600.0)
    except subprocess.TimeoutExpired as e:
        raise MediaError("转码超时（超过 10 分钟）") from e
    if cp.returncode != 0 or not os.path.isfile(dst):
        tail = cp.stderr.decode("utf-8", "ignore").strip().splitlines()[-2:]
        raise MediaError("转码失败：" + (" / ".join(tail) if tail else f"退出码 {cp.returncode}"))
    info["out_path"] = dst
    info["out_bytes"] = os.path.getsize(dst)
    return info
