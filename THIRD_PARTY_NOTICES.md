# THIRD_PARTY_NOTICES

本文件按 Apache License 2.0 §4 的要求，列出本仓库所衍生 / 调用的第三方代码、
其版权归属、许可与修改点。本项目是 **WeSep 的衍生作品**，不是独立复刻。

> 说明：本仓库不复制、不分发上游源码；训练脚本通过 `import` 使用外部安装的
> WeSep / WeSpeaker。以下上游 commit hash **未锁定**，版权行以对应
> commit 的 `LICENSE` 原文为准，本文件不臆造版权人姓名。

---

## 1. wenet-e2e / WeSep（`wesep_2024` 分支）

- 仓库：https://github.com/wenet-e2e/wesep
- 分支：`wesep_2024`（根目录 `LICENSE` 此前核验为 404；`master` 为 200）
- 许可：Apache License 2.0（上游声明；分支整体意图 **[未锁定]**）
- 版权：归 wenet-e2e/WeSep 项目贡献者（以该 commit 的 `LICENSE` / 文件头为准）
- 上游 commit：**[未锁定]**
- 涉及内容：32 带频带划分（`[3]*15 + [6]*10 + [16]*5 + [64, 8]`）、BSRNN / ResRNN /
  BSNet 骨架、STFT / iSTFT 与复数掩码张量流

### 本仓库的修改点（Apache-2.0 §4(b)）

| # | 修改 | 位置（项目内首次落地） |
|---|---|---|
| 1 | 时间轴 BLSTM → 单向因果 LSTM，逐 chunk 缓存 `(h, c)` | `w14_causal_train.py` |
| 2 | 三处跨时间 GroupNorm → `PerFrameNorm`（逐帧、频率维统计） | `w14_causal_train.py` |
| 3 | `band_comm` 三段血缘：上游**双向** `ResRNN` → w14 改为**时间轴单向因果** `CausalResRNN` → S5 在**频带轴恢复双向** LSTM，时间轴仍单向 | `w14_causal_train.py` / `exp_models.py::BiCommCausalBSNet` |
| 4 | 移除 utterance 级 1×192 条件向量广播与原拼接通路 | `w16_tfmap_train.py` |
| 5 | 新增 `TFMapBranch`（谱模板门控 + 帧级因果交叉注意力） | `w16_tfmap_train.py` |
| 6 | 新增有界前瞻 `la_lstm`（S=8，块内 7 帧前瞻） | `exp_models.py::TFMapDualCondLookaheadLite` |
| 7 | 特征维 128 → 96；mask 3×；BN / Mask 分组化 | `exp_models.py` |
| 8 | 结构化剪枝热启 `init_s5_warm` | `exp_models.py` |

### 本仓库原创实现（不属上游）

`TFMapBranch`、`PerFrameNorm`、分组化 BN/Mask、`BiCommCausalBSNet`、
有界前瞻 `la_lstm`、`init_s5_warm`、蒸馏损失与 ONNX 导出链。

---

## 2. wenet-e2e / WeSpeaker

- 仓库：https://github.com/wenet-e2e/wespeaker
- 许可：Apache License 2.0
- 版权：归 wenet-e2e/WeSpeaker 项目贡献者（以该 commit 的 `LICENSE` 为准）
- 上游 commit：**[未锁定]**
- 涉及内容：`ECAPA_TDNN_GLOB_c512` 声纹编码头定义与 VoxCeleb 预训练权重调用
  （`wesep_pretrained/config.yaml` → `spk_model_init: ./wespeaker_models/voxceleb_ECAPA512/avg_model.pt`）
- 修改点：S5 侧仅做封装裁剪（TF-Map 双条件），ECAPA 定义与冻结状态沿用上游
- 参数量：文档口径约 **6.19M** / `enroll.onnx` 浮点初始化实测 **6.58M**；统计口径不同
  （实测含非声纹常量），差异原因**尚未核实**

---

## 3. 数据集许可（摘要）

| 数据集 | 条款 | 对权重的影响 |
|---|---|---|
| ESC-50 | **CC BY-NC 3.0**（仓库 `LICENSE` 原文） | **非商业硬阻断**：经 T2 教师与 S4→S5 加噪链路进入训练 |
| VoxCeleb1 | CC BY 4.0 | 署名依赖：商用需署名 VoxCeleb / WeSpeaker / WeSep |
| AISHELL-1 | Apache-2.0 | 音频不随仓库分发 |
| AISHELL-3 | [未锁定] | 音频不随仓库分发 |
| MUSAN | CC BY 4.0 | `noise_prob: 0`，未启用 |

详细出处、原文摘录与未决事项见仓库根目录 `NOTICE`。

---

## 4. 运行时依赖

pip / npm 安装、不随仓库再分发的组件：ONNX Runtime（MIT）、FastAPI（MIT）、
Uvicorn（BSD-3-Clause）、NumPy / SciPy（BSD-3-Clause）、soundfile / sounddevice
（BSD-3-Clause）、React / Vite（MIT）。若将二进制打入 Release，须附各自许可全文。

---

## 5. 履行 Apache-2.0 义务的检查清单

- [x] 随仓库提供 Apache-2.0 全文（`LICENSE`）；
- [x] 保留上游版权 / 许可声明（本文件与 `NOTICE`）；
- [x] 标注修改文件与修改点（上表）；
- [ ] 补全上游 commit hash 与版权行 —— **[未锁定]**；
- [ ] 若未来把上游源码复制进仓库，需同时复制其 `LICENSE` 与 `NOTICE`。
