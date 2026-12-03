"""长音频声纹提取：一个 job = 一个 StreamSession = 整个文件。

状态（LSTM h/c、iSTFT 的 OLA 尾部、pause 前馈、后置降噪平滑）全部活在
同一个 StreamSession 里，因此**不支持跨 job / 跨进程分段续跑**：
中途取消即丢弃，重来必须从文件头开始。
"""
from __future__ import annotations

import os
import time
import wave

import numpy as np

from dsp import HOP
from engine import StreamSession

SR = 16000


class Cancelled(Exception):
    """用户在块边界取消。"""


def process_file_to_wav(
    x: np.ndarray,
    E: np.ndarray,
    g: np.ndarray,
    out_path: str,
    *,
    spk_emb: np.ndarray,
    step_path: str,
    chunk_frames: int = 8,
    threads: int = 1,
    post_denoise: bool | None = None,
    on_progress=None,
    should_cancel=None,
) -> dict:
    x = np.ascontiguousarray(x, np.float32)
    total = int(x.size)
    sess = StreamSession(step_path, E, g, chunk_frames=chunk_frames,
                         threads=threads, post_denoise=post_denoise,
                         spk_emb=spk_emb)
    chunk_samples = chunk_frames * HOP
    produced = 0
    n = 0
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".part"

    def run_block(block):
        sess.feed_pause(block)
        if sess.cur_block_skip:
            return sess.bypass(block, True, True)
        if sess.should_bypass(0.0, pause=sess.cur_block_pause):
            return sess.bypass(block, True)
        return sess.push(block, True)

    try:
        with wave.open(tmp, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)

            def emit(arr):
                nonlocal produced
                arr = np.asarray(arr, np.float32)
                if produced >= total:
                    return
                if produced + arr.size > total:
                    arr = arr[: total - produced]
                produced += arr.size
                w.writeframes(
                    (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

            while n + chunk_samples <= total:
                if should_cancel and should_cancel():
                    raise Cancelled()
                for arr in run_block(x[n:n + chunk_samples]):
                    emit(arr)
                n += chunk_samples
                if on_progress:
                    on_progress(min(0.99, n / total))
            if n < total:                      # 末尾不足一块也过模型，避免丢音
                for arr in run_block(x[n:total]):
                    emit(arr)
            for arr in sess.flush():
                emit(arr)
            if produced < total:               # 兜底补零，保持输出长度 = 输入长度
                w.writeframes(np.zeros(total - produced, np.int16).tobytes())
        os.replace(tmp, out_path)
    except BaseException:
        try:
            if os.path.isfile(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise

    sm = sess.summary()
    return {
        "audio_path": out_path,
        "duration_s": round(total / SR, 3),
        "compute_s": round((time.perf_counter() - t0), 3),
        "rtf": sm.get("rtf", 0.0),
        "sample_rate": SR,
        "channels": 1,
    }
