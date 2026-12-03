# voiceprint-focus

实时流式**目标说话人提取**（Target Speaker Extraction, TSE）：给一段注册语音作为声纹提示，
从单通道 16 kHz 麦克风信号里持续分离出目标说话人，其余人声与环境噪声被抑制。端到端流式、
64 ms 分块推理（块内 7 帧前瞻，算法总延迟 88 ms），面向单核 CPU 实时场景。

本仓库是应用的代码侧，包含两个可独立使用的形态：

| 形态 | 入口 | 说明 |
|---|---|---|
| Web 应用 | `backend/server.py` + `frontend/` | FastAPI + WebSocket + ONNX Runtime（CPU），React 前端；支持录制注册、文件注册、实时开流与离线文件处理 |
| 虚拟麦克风 | `python -m vmic`（Windows） | 采集真实麦克风 → 流式聚焦 → 写入虚拟声卡，供 Discord / Zoom / OBS / 游戏语音选择为麦克风 |

模型为 `TFMapDualCondLookaheadLite`（S5，分块局部前瞻），导出为两个 ONNX：
`enroll.onnx`（声纹编码）与 `step.onnx`（64 ms 流式分离）。

训练与评测方法、推理链路、交付形态的全景图见
**[docs/methodology.svg](docs/methodology.svg)**。评测数据暂不对外披露。

## 仓库结构

```text
├── backend/            # FastAPI 服务、S5 流式引擎、STFT/iSTFT
│   ├── server.py       # HTTP / WebSocket 服务入口
│   ├── engine.py       # S5 流式会话、注册编码、旁路与后处理
│   ├── dsp.py          # STFT / iSTFT / overlap-add
│   └── tools/          # 演示素材生成、声纹档案迁移
├── frontend/           # React + Vite 前端
├── vmic/               # Windows 虚拟麦克风 CLI
├── tests/              # 单测（不依赖权重与演示素材）
└── models/             # 权重目录（不入库，见下）
```

## 环境要求

- Python 3.10+
- Node.js 18+（仅构建/开发前端时需要）
- Windows（仅 `vmic` 形态需要；Web 形态跨平台）

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 获取模型权重

**权重不在本仓库中。** 当前唯一模型为 **S5**（`s5-20261202-b`，
`TFMapDualCondLookaheadLite`），按 **Research Use Only** 单独分发，包含
`step.onnx`、`enroll.onnx`、`export_report.json` 与 `LICENSE-WEIGHTS`（权重许可全文）。

下载：[s5-weights-v1](https://github.com/Ximo0519/voiceprint-focus/releases/tag/s5-weights-v1)
（附 `SHA256SUMS.txt`，可用 `sha256sum -c` 校验）。

拿到权重后，放到以下位置：

```text
models/
├── s5_stream/
│   ├── step.onnx          # 流式分离模型（约 36.4 MiB）
│   ├── enroll.onnx        # 声纹编码模型（约 25.2 MiB）
│   └── export_report.json # 导出校验报告（服务启动时读取）
```

## 运行

### Web 应用

```powershell
# 1) 构建前端（生成 frontend/dist，由后端静态托管）
cd frontend
npm install
npm run build
cd ..

# 2) 启动服务
python backend/server.py
# 打开 http://127.0.0.1:8000
```

前端开发模式（Vite 代理到 `127.0.0.1:8000`）：

```powershell
cd frontend
npm run dev
```

主要接口：

- `POST /api/enroll/file`：上传音频注册声纹
- `GET  /api/enroll/list`：已注册声纹列表
- `POST /api/process/file`：离线文件处理（流式返回）
- `WS   /ws`：实时开流（协议见 `backend/server.py` 文件头）
- `GET  /api/health`：模型、线程、绑核与运行参数

### 虚拟麦克风（Windows）

```powershell
python -m vmic devices                 # 列出音频端点
python -m vmic enroll                  # 录制 3–6 秒注册声纹
python -m vmic run --output "CABLE Input"
```

输出端点选虚拟声卡（如 VB-CABLE 的 `CABLE Input`），再到 Discord / Zoom / OBS 里把麦克风
选成它的 `CABLE Output`。参数与默认值见 `python -m vmic run --help`。

## 没有权重时哪些功能跑不起来

- `python backend/server.py` **会启动失败**：启动阶段必须加载
  `models/s5_stream/enroll.onnx`、`step.onnx` 与 `export_report.json`，缺失会直接抛
  `FileNotFoundError`。
- 前端可以单独构建并在浏览器打开，但所有注册、开流、文件处理都依赖后端与权重，实际不可用。
- `python -m vmic run` 会提示“缺少模型文件”并退出；`devices` / `profiles` 仍可查看端点与档案。
- 演示素材（`backend/assets/demo/`）不随仓库分发，`/api/demo/list` 会返回空列表；可用
  `backend/tools/make_demo_assets.py` 基于自己的音频生成。

## 数据与隐私

- 注册音频默认落盘到 `backend/enrollments/`（WAV + JSON 元数据），声纹嵌入存于其
  `registrations/` 子目录。两者均已在 `.gitignore` 中排除，**不要提交**。
- 关闭留档：启动前设置 `VF_ENROLL_SAVE=0`；改目录：`VF_ENROLL_DIR=<path>`。
- 采集录音写入 `backend/captures/`，不入库。
- 声纹属敏感个人信息。部署或演示时必须取得说话人单独同意，并遵守所在司法辖区的
  个人信息保护与生物识别相关规定。

常用环境变量：

| 变量 | 默认 | 作用 |
|---|---|---|
| `VF_ENROLL_SAVE` | `1` | 是否落盘注册音频 |
| `VF_ENROLL_DIR` | `backend/enrollments` | 注册音频与声纹档案目录 |
| `VF_CPU_AFFINITY` | `off` | CPU 绑核策略，见 [`backend/CPU_AFFINITY.md`](backend/CPU_AFFINITY.md) |
| `VF_POST_DENOISE` | `0` | 后置降噪默认开关（S5 默认关，显式设 `1` 开启） |

## 许可 / License

代码与权重分属两套许可，请勿混用：

| 对象 | 许可 | 说明 |
|---|---|---|
| 本仓库源代码 | [Apache License 2.0](LICENSE) | 覆盖原创代码与 Apache-2.0 兼容的上游衍生部分；允许商用，须保留署名与修改声明 |
| 模型权重（S5 / `s5-20261202-b`） | [Research Use Only](LICENSE-WEIGHTS) | 不随仓库分发；**禁止商业使用**；不得标为 MIT / Apache-2.0 |

**本项目是 WeSep 的衍生作品，不是独立复刻或完全独立实现。** 32 带 BSRNN 骨架、
ResRNN/BSNet 与 STFT/iSTFT 复数掩码张量流衍生自
[wenet-e2e/WeSep](https://github.com/wenet-e2e/wesep)（`wesep_2024` 分支），
`ECAPA_TDNN_GLOB_c512` 声纹头衍生/调用
[wenet-e2e/WeSpeaker](https://github.com/wenet-e2e/wespeaker)（二者均为 Apache-2.0）；
具体修改点见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

权重不可商用：ESC-50（CC BY-NC 3.0）经 T2 教师蒸馏与 S4→S5 加噪分支进入训练，
构成非商业硬阻断；VoxCeleb1（CC BY 4.0）经预训练 ECAPA512 形成署名依赖。
上游署名、数据条款与未决事项见 [NOTICE](NOTICE)。

本仓库**不包含**任何模型权重、训练数据、用户录音或第三方音频。
