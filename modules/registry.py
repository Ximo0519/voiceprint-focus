"""模块注册表：按 module.json 发现、校验、列出可用模块。

设计约束（U7）：
- 模块只依赖 core 的契约，不跨模块 import；
- 清单字段固定：name/version/title/core_api/assets/license/ui；
- 比赛期单包全量，下载器不在本轮范围。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

REQUIRED_KEYS = ("name", "version", "title", "core_api", "assets", "ui")


@dataclass
class ModuleInfo:
    name: str
    version: str
    title: str
    core_api: str
    assets: list[dict[str, Any]] = field(default_factory=list)
    license: list[dict[str, Any]] = field(default_factory=list)
    ui: dict[str, Any] = field(default_factory=dict)
    path: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "title": self.title,
            "core_api": self.core_api,
            "assets": self.assets,
            "license": self.license,
            "ui": self.ui,
            "ok": self.ok,
            "error": self.error,
        }


def _read_manifest(path: str) -> tuple[dict[str, Any] | None, str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None, "清单文件不存在"
    except json.JSONDecodeError as e:
        return None, f"清单不是合法 JSON: {e}"
    if not isinstance(data, dict):
        return None, "清单顶层必须是对象"
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        return None, f"缺少字段: {', '.join(missing)}"
    return data, ""


class ModuleRegistry:
    """扫描 modules/*/module.json。缺失或损坏的模块只记录错误，不抛异常。"""

    def __init__(self, modules_dir: str):
        self.modules_dir = modules_dir
        self._items: dict[str, ModuleInfo] = {}

    def discover(self) -> list[ModuleInfo]:
        self._items = {}
        if not os.path.isdir(self.modules_dir):
            return []
        for entry in sorted(os.listdir(self.modules_dir)):
            mdir = os.path.join(self.modules_dir, entry)
            if not os.path.isdir(mdir):
                continue
            manifest = os.path.join(mdir, "module.json")
            if not os.path.isfile(manifest):
                continue
            data, err = _read_manifest(manifest)
            if data is None:
                self._items[entry] = ModuleInfo(
                    name=entry, version="", title=entry, core_api="",
                    path=mdir, error=err,
                )
                continue
            info = ModuleInfo(
                name=str(data.get("name", entry)),
                version=str(data.get("version", "")),
                title=str(data.get("title", entry)),
                core_api=str(data.get("core_api", "")),
                assets=list(data.get("assets") or []),
                license=list(data.get("license") or []),
                ui=dict(data.get("ui") or {}),
                path=mdir,
            )
            if info.name != entry:
                info.error = f"目录名 {entry} 与清单 name {info.name} 不一致"
            self._items[entry] = info
        return self.list()

    def list(self) -> list[ModuleInfo]:
        return [self._items[k] for k in sorted(self._items)]

    def get(self, name: str) -> ModuleInfo | None:
        return self._items.get(name)

    def enabled(self, name: str) -> bool:
        info = self._items.get(name)
        return bool(info and info.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": [m.to_dict() for m in self.list()],
            "enabled": [m.name for m in self.list() if m.ok],
        }

    def asset_paths(self, name: str) -> list[str]:
        info = self._items.get(name)
        if not info or not info.ok:
            return []
        out = []
        for a in info.assets:
            p = a.get("path") if isinstance(a, dict) else None
            if p:
                out.append(os.path.join(info.path, p))
        return out
