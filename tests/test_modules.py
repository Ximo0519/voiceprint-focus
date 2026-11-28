import json
import os

from modules.registry import ModuleRegistry


def _write(d, name, payload):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        json.dump(payload, f)


def test_discover_valid_module(tmp_path):
    root = str(tmp_path)
    _write(os.path.join(root, "tse"), "module.json", {
        "name": "tse", "version": "0.1.0", "title": "提取",
        "core_api": ">=0.1,<1", "assets": [{"path": "w.onnx"}],
        "license": [], "ui": {"tab": "extract", "order": 2},
    })
    reg = ModuleRegistry(root)
    mods = reg.discover()
    assert len(mods) == 1 and mods[0].ok
    assert reg.enabled("tse")
    assert reg.asset_paths("tse") == [os.path.join(root, "tse", "w.onnx")]


def test_discover_reports_bad_manifest_without_throwing(tmp_path):
    root = str(tmp_path)
    _write(os.path.join(root, "broken"), "module.json", {"name": "broken"})
    os.makedirs(os.path.join(root, "no_manifest"))
    reg = ModuleRegistry(root)
    mods = reg.discover()
    assert len(mods) == 1
    assert mods[0].ok is False and "缺少字段" in mods[0].error
    assert reg.enabled("broken") is False


def test_name_mismatch_is_flagged(tmp_path):
    root = str(tmp_path)
    _write(os.path.join(root, "dir_a"), "module.json", {
        "name": "other", "version": "1", "title": "t",
        "core_api": "*", "assets": [], "license": [], "ui": {},
    })
    reg = ModuleRegistry(root)
    reg.discover()
    info = reg.get("dir_a")
    assert info is not None and info.ok is False and "不一致" in info.error


def test_missing_modules_dir_returns_empty(tmp_path):
    reg = ModuleRegistry(str(tmp_path / "nope"))
    assert reg.discover() == []
    assert reg.to_dict()["enabled"] == []
