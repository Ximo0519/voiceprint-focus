"""把现有 x16 声纹档案重编码为 S5 档案（不重录）。

S5 的注册编码器输出多一路 spk_emb，且 E/g 的编码空间与 x16 不同，旧的
registrations/*.npz 不能直接复用。注册留档 wav 全部保留在 enrollments/ 下，
本脚本按「旧档案 json 的 archive 字段」找到对应 wav，用 S5 enroll.onnx 重新编码：
  E (1,Ne,192) + g (1,32) + spk_emb (1,192)
写入新的 registrations/<new_id>.npz/.json，json 标 model_tag=s5。

用法（在 app/backend 下）：
  python tools/reencode_s5.py
  python tools/reencode_s5.py --all --force
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import wave

import numpy as np

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from engine import Enroller, SR, vad_report  # noqa: E402

APP_DIR = os.path.dirname(BACKEND)


def read_wav16(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SR:
            raise ValueError(f"需要 16k/单声道/PCM16: {path}")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(
            np.float32) / 32767.0


def save_reg(reg_dir: str, E, g, spk, meta: dict) -> str:
    os.makedirs(reg_dir, exist_ok=True)
    rid = "reg_%s_%s" % (time.strftime("%Y%m%d-%H%M%S"), os.urandom(3).hex())
    np.savez(os.path.join(reg_dir, rid + ".npz"), E=E, g=g, spk_emb=spk)
    with open(os.path.join(reg_dir, rid + ".json"), "w", encoding="utf-8") as f:
        json.dump({**meta, "id": rid, "model_tag": "s5"},
                  f, ensure_ascii=False, indent=2)
    return rid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enroll-dir",
                    default=os.environ.get("VF_ENROLL_DIR")
                    or os.path.join(BACKEND, "enrollments"))
    ap.add_argument("--model-dir",
                    default=os.path.join(APP_DIR, "models", "s5_stream"))
    ap.add_argument("--all", action="store_true",
                    help="除旧档案映射外，把 enrollments 下所有达标的 wav 也编码一份")
    ap.add_argument("--force", action="store_true", help="同名 archive 已迁移也重做")
    a = ap.parse_args()

    reg_dir = os.path.join(a.enroll_dir, "registrations")
    enr = Enroller(os.path.join(a.model_dir, "enroll.onnx"))

    wavs = {os.path.basename(p): p
            for p in glob.glob(os.path.join(a.enroll_dir, "*.wav"))}
    old = []
    done_arch = set()
    for jp in glob.glob(os.path.join(reg_dir, "*.json")):
        try:
            with open(jp, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if str(m.get("model_tag") or "x16") == "x16":
            m["_json"] = jp
            old.append(m)
        elif m.get("model_tag") == "s5" and m.get("archive"):
            done_arch.add(m["archive"])

    jobs = []
    used = set()
    for m in old:
        arch = m.get("archive") or ""
        if arch and arch in wavs:
            jobs.append((m, wavs[arch]))
            used.add(arch)
    if a.all:
        for name, p in wavs.items():
            if name not in used:
                jobs.append(({}, p))

    ok = skip = fail = 0
    for meta, path in jobs:
        arch = os.path.basename(path)
        if arch in done_arch and not a.force:
            skip += 1
            continue
        try:
            x = read_wav16(path)
            q = vad_report(x)
            E, g, spk, ms = enr.encode_reg(x)
            new_meta = {
                "name": meta.get("name") or os.path.splitext(arch)[0],
                "filename": meta.get("filename") or arch,
                "source": "s5-migrate",
                "duration_s": round(len(x) / SR, 2),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "vad": q, "archive": arch,
                "migrated_from": meta.get("id", ""),
            }
            rid = save_reg(reg_dir, E, g, spk, new_meta)
            ok += 1
            print(f"[ok] {arch} -> {rid}  {ms:.0f}ms  dur={len(x)/SR:.2f}s")
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"[fail] {path}: {type(e).__name__}: {e}")

    print(f"\n迁移完成：ok={ok} skip={skip} fail={fail}  reg_dir={reg_dir}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
