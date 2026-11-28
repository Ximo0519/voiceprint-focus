import os
import shutil
import subprocess

import pytest

import media


def test_validate_upload_whitelist_and_size():
    media.validate_upload("a.mp4", 1024)
    media.validate_upload("a.MOV", 1024)
    for bad in ("a.txt", "a.exe", "noext"):
        with pytest.raises(media.MediaError):
            media.validate_upload(bad, 1024)
    with pytest.raises(media.MediaError):
        media.validate_upload("a.mp4", 0)
    with pytest.raises(media.MediaError):
        media.validate_upload("a.mp4", media.MAX_BYTES + 1)


def test_find_ffmpeg_returns_path_or_none():
    p = media.find_ffmpeg()
    assert p is None or os.path.isfile(p)


def test_install_hint_mentions_ffmpeg():
    assert "ffmpeg" in media.install_hint().lower()


needs_ffmpeg = pytest.mark.skipif(
    media.find_ffmpeg() is None or media.find_ffprobe() is None,
    reason="本机未安装 ffmpeg/ffprobe",
)


@needs_ffmpeg
def test_extract_audio_from_generated_mp4(tmp_path):
    src = str(tmp_path / "in.mp4")
    cp = subprocess.run(
        [
            media.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1.5",
            "-shortest", "-c:v", "libx264", "-c:a", "aac", src,
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if cp.returncode != 0 or not os.path.isfile(src):
        pytest.skip("本机 ffmpeg 不含 libx264，跳过生成用例")

    info = media.probe(src)
    assert 1.0 < info["duration_s"] < 2.0
    assert info["channels"] >= 1

    dst = str(tmp_path / "out.wav")
    out = media.extract_audio(src, dst)
    assert os.path.isfile(dst)
    assert abs(out["duration_s"] - 1.5) < 0.15
    # 16k 单声道 PCM16：字节数 ≈ 时长 × 16000 × 2
    assert abs(out["out_bytes"] - 1.5 * 16000 * 2) < 0.2 * 16000 * 2


@needs_ffmpeg
def test_probe_rejects_missing_file(tmp_path):
    with pytest.raises(media.MediaError):
        media.probe(str(tmp_path / "nope.mp4"))
