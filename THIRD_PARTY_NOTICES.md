# THIRD_PARTY_NOTICES

本文件按 Apache License 2.0 §4 的要求，列出本仓库所衍生 / 调用的第三方项目、
其版权归属与许可。本项目是 **WeSep 的衍生作品**，不是独立复刻。

> 本仓库不复制、不分发上游源码；训练脚本通过 `import` 使用外部安装的
> WeSep / WeSpeaker。以下上游 commit hash **未锁定**，版权行以对应 commit 的
> `LICENSE` 原文为准，本文件不臆造版权人姓名。

---

## 1. wenet-e2e / WeSep（`wesep_2024` 分支）

- 仓库：https://github.com/wenet-e2e/wesep
- 分支：`wesep_2024`（根目录 `LICENSE` 此前核验为 404；`master` 为 200）
- 许可：Apache License 2.0（上游声明；分支整体意图 **[未锁定]**）
- 版权：归 wenet-e2e/WeSep 项目贡献者（以该 commit 的 `LICENSE` / 文件头为准）
- 上游 commit：**[未锁定]**

**修改声明**：本仓库在上游实现基础上做过修改。按 Apache-2.0 §4(b)，本文件与源码
保留“已修改”声明；修改的具体内容以仓库提交历史为准，本文件不再展开技术细节。

---

## 2. wenet-e2e / WeSpeaker

- 仓库：https://github.com/wenet-e2e/wespeaker
- 许可：Apache License 2.0
- 版权：归 wenet-e2e/WeSpeaker 项目贡献者（以该 commit 的 `LICENSE` 为准）
- 上游 commit：**[未锁定]**
- 用途：S5 使用其声纹编码头与 VoxCeleb 预训练权重
- 修改：仅做封装调用，编码头定义沿用上游

---

## 3. 数据集许可（摘要）

| 数据集 | 条款 | 对权重的影响 |
|---|---|---|
| ESC-50 | **CC BY-NC 3.0**（仓库 `LICENSE` 原文） | **非商业硬阻断**：训练数据包含 ESC-50 |
| VoxCeleb1 | CC BY 4.0 | 署名依赖：再分发须署名 VoxCeleb / WeSpeaker / WeSep |
| AISHELL-1 | Apache-2.0 | 音频不随仓库分发 |
| AISHELL-3 | [未锁定] | 音频不随仓库分发 |
| MUSAN | CC BY 4.0 | 本模型未启用 |

详细说明与未决事项见仓库根目录 `NOTICE`。

---

## 4. 运行时依赖

pip / npm 安装、不随仓库再分发的组件：ONNX Runtime（MIT）、FastAPI（MIT）、
Uvicorn（BSD-3-Clause）、NumPy / SciPy（BSD-3-Clause）、soundfile / sounddevice
（BSD-3-Clause）、React / Vite（MIT）。若将二进制打入 Release，须附各自许可全文。

---

## 5. 履行 Apache-2.0 义务的检查清单

- [x] 随仓库提供 Apache-2.0 全文（`LICENSE`）；
- [x] 保留上游版权 / 许可声明（本文件与 `NOTICE`）；
- [x] 保留“已修改”声明（修改内容见提交历史）；
- [ ] 补全上游 commit hash 与版权行 —— **[未锁定]**；
- [ ] 若未来把上游源码复制进仓库，需同时复制其 `LICENSE` 与 `NOTICE`。
