# jetson-edge-cooking-agent

[English](README.md) | [简体中文](README_zh.md)

一套完全离线运行在 **NVIDIA Jetson Orin Nano 8 GB**（JetPack 6.2、TensorRT 10.3）上的 **Fast-Slow（快-慢）双系统多模态烹饪引导智能体**。

* **快系统（System 1）**：运行端到端无 NMS 的 `YOLO26n-seg` TensorRT FP16 引擎（720p 视频单帧模型吞吐 **~26.2 ms / 38.2 FPS**，运行期 GPU 显存仅占 **25 MiB**；实时管线默认按 `stride=6` 抽帧以节省 Jetson CPU/GPU 预算），直接在 `160×160` 低分辨率二值掩码上计算像素级 **手-物交互（HOI）** 与时序防抖（`vision/visor_events.py`）。
* **慢系统（System 2）**：当检测到交互开始、交互结束或到达心跳检查间隔时，将 **`BEFORE / NOW` 双帧横向对比拼图**（默认最长边 384px）与结构化 HOI 提示发送至本地量化 `Qwen3.5-VL-4B`（`llama.cpp`），由 **3 节点 LangGraph `StateGraph`**（`analyze_event`、`silent_wait`、`print_message`）基于 **5 种确定性状态** 路由决策，实现静默等待、步骤推进、纠错警告与出锅收尾。同时保留 `--trigger jaccard` 基线模式用于消融对比。
* **产品级能力**：支持 **Jetson CSI 摄像头 / USB 摄像头 / 离线视频** 三输入源、**异步双线程不卡顿推理**、**零外部依赖局域网 Web 实时控制台**（MJPEG 分割流 + 进度条 + 浏览器中文语音播报 + 在线增删/切换菜谱 + 按时间段历史问答）。

---

## 板端实例分割实测预览

| 锅内翻炒食材（`food` 掩码） | 搅打蛋液（`hand:right` + `plate`） | 锅具操作交互（`hand:left`） |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*在 8 GB 统一内存的 Jetson Orin Nano 上，于 720p 域外真实做菜视频中与 `Qwen3.5-VL-4B` 并发运行 `YOLO26n-seg`（TensorRT FP16，25 MiB GPU）。*

---

## 系统架构

```mermaid
flowchart LR
    CAM["CSI / USB 摄像头 / 视频"] --> FAST["快系统 Fast Path<br/>YOLO26n-seg TensorRT FP16<br/>~26.2 ms/帧 · 25 MiB GPU"]
    FAST -- "160x160 掩码 HOI +<br/>时序防抖" --> GATE{"HOI 交互事件门控<br/>(或 Jaccard 基线)"}
    GATE -- "BEFORE / NOW 双帧拼图 +<br/>结构化 HOI 提示" --> AGENT["慢系统 Slow Path<br/>3 节点 LangGraph StateGraph<br/>(5 状态确定性推进 + 防复读)"]
    FAST -- "最新分割叠加 JPEG" --> WEB["局域网 Web 控制台<br/>MJPEG 视频流 + JSON API"]
    AGENT <--> VLM["本地 llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["结构化 JSON 指导 / 警告<br/>与 JSONL 观测日志"]
    OUT --> WEB
```

### 核心特性一览
1. **双系统异步并发**：摄像头和 `--web` 模式默认开启异步单线程推理（`AsyncVLMWorker`），主视觉线程保持流畅扫描与推流，VLM 繁忙时自动丢弃中间冗余帧绝不排队积压；切换菜谱时自动丢弃过期推理结果。
2. **BEFORE / NOW 前后双帧对比拼图**：自动从最近 10 帧参考缓存中选取距离当前约 2 秒（1~4 秒窗口内）的历史帧，与当前帧横向拼接并标注时间戳，帮助 VLM 看清动态动作变化、避免过早宣布步骤完成。
3. **零显存开销的可扩展菜谱库（`agent/recipes/`）**：纯 Python 标准库实现中英文分词（英文整词 + 中文双字 Bigram）与标题加权检索，新增菜谱只需放入 `.md` 文件或在 Web 界面提交，无需微调模型即可生效。
4. **按时间段历史问答（`agent/history_qa.py`）**：每轮成功 VLM 推理自动写入结构化 JSONL 日志，支持提问“55~63 秒发生了什么？”，自动召回区间内直接证据及前后各 1 条邻近上下文，缺失直接证据时诚实回答“无法确定”。
5. **零外部依赖的轻量 Web 控制台（`app/web_server.py`）**：基于标准库 `ThreadingHTTPServer` 与内嵌单页 HTML/CSS/JS（离线局域网可用），支持最多 4 路 MJPEG 并发观看（本地测试仅增约 `8.2 MiB` 内存），并利用浏览器原生 `window.speechSynthesis` 实现中文语音播报（Jetson 端 0 额外内存开销）。

---

## Jetson Orin Nano 8 GB 实测性能

| 模块 / 指标 | 实测结果 |
|---|---|
| 视觉分割模型 | `YOLO26n-seg`，基于 EPIC-KITCHENS VISOR 40,604 张多边形精标图（305 类）训练，FP16 权重仅 **6.7 MB** |
| TensorRT 引擎 | 固定尺寸 FP16 Engine（**9.1 MB**），720p 视频模型吞吐 **26.2 ms/帧（38.2 FPS）**，GPU 显存 **25 MiB**（`cooking_live.py` 默认 `stride=6`，约 5 FPS 扫描） |
| 8 GB 双模型并发内存 | `YOLO26n-seg` + `Qwen3.5-VL-4B`（`Q4_K_M` + `mmproj-F16`）保留 **4096 上下文** 在 8 GB 统一内存内稳定并发，零 OOM |
| 冗余帧过滤（`jaccard` 基线） | Jaccard 相似度（< 0.5）+ 时间间隔门控过滤掉 **97.4% 的采样帧（`stride=6`）** |
| 域外视频端到端（`jaccard` 基线） | 96 秒真实做菜视频：唤醒 **11 次（均值 5.21 s/次）**，自动忽略片头、推进步骤并精准捕获“误加牛奶”纠错 |
| 域外视频端到端（`hoi` + 双帧模式） | *待在 Jetson 上复测补全（支持用 `--trigger hoi` 与 `--trigger jaccard` 同视频严格消融对比）* |
| 结构化 JSON 推理延迟 | 关闭 Qwen3.5 思考模式后，单次纯文本 JSON 延迟从 **8.6 s 降至 0.35 s（-95.9%）** |
| 单元测试覆盖 | **32 / 32 项全部通过**（Jetson Orin Nano Python 3.10.12 实测 1.04 s 全绿，无需 GPU 与实机 VLM） |

---

## Jetson 8 GB 实战避坑与内存调优指南

在 8 GB 统一内存的 Jetson 上同时跑视觉分割引擎与 4B 多模态大模型，以下 3 项优化决定了系统是反复 OOM 还是稳定运行：

1. **关闭 Ubuntu 图形桌面（强烈推荐）**
   默认 GNOME 桌面会占用约 600–800 MB 统一内存，演示或实机部署时切换至无头模式（通过局域网 Web 控制台观看画面）：
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   # 或仅在当前会话临时关闭桌面：
   # sudo systemctl stop gdm3
   ```
2. **关闭 `llama-server` 内存 Prompt 缓存（`--cache-ram 0`）**
   `llama-server` 默认开启高达 8192 MiB 的 Prompt 内存缓存，多轮看图会迅速吃满物理内存与 Swap 触发 OOM Killer。在 `app/start_qwen.py` 中组合使用 `--cache-ram 0`、`--cache-type-k q8_0`、`--cache-type-v q8_0` 与 `--flash-attn on`，可在保留 `4096` 上下文的前提下彻底稳住内存。
3. **强制关闭思考模式以稳定输出 JSON**
   通过抓取原始 HTTP 响应发现，Qwen3.5 默认的推理思考 Token（`reasoning_content`）会耗尽输出预算，导致 `content` 为空并抛出 `JSONDecodeError`。在请求中传入 `"chat_template_kwargs": {"enable_thinking": False}` 后，JSON 解析稳定且延迟降低 95.9%。

---

## 仓库目录结构

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast-Slow 主入口（HOI / Jaccard、双帧拼图、CSI/USB/视频、异步推理）
│   ├── web_server.py            # 纯标准库 HTTP 服务与内嵌单页局域网实时控制台
│   └── start_qwen.py            # 面向 8 GB 内存调优的 llama-server 启动脚本
├── agent/
│   ├── cooking_graph.py         # 3 节点 LangGraph StateGraph（5 状态确定性推进与记忆管理）
│   ├── recipe_store.py          # Markdown 菜谱加载、轻量中英 RAG 检索与动态增菜
│   ├── history_qa.py            # 基于 JSONL 观测日志的时间段检索与历史问答
│   └── recipes/                 # 内置与用户扩展菜谱（scrambled_eggs / tomato_egg / egg_fried_rice）
├── vision/
│   ├── visor_events.py          # 160x160 掩码 HOI 提取与跨帧时序防抖（供 cooking_live.py 调用）
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          # 本地 VLM 服务的 systemd 用户单元配置
├── docs/assets/                 # 板端分割实测截图
├── tests/                       # 32 项离线单元测试（覆盖 Milestone 1–3 全部核心逻辑）
├── README.md                    # 英文文档
├── README_zh.md                 # 简体中文文档（本文件）
├── requirements.txt
└── LICENSE
```

> 大体积二进制文件（`.pt`、`.onnx`、设备专属 `.engine` 与原始测试视频）未纳入 Git。请从 [GitHub Releases (`v0.1.0`)](https://github.com/mfnnny/jetson-edge-cooking-agent/releases/tag/v0.1.0) 下载预训练的 `yolo26n_visor_seg.pt` 权重，并在目标 Jetson 设备上本地导出 TensorRT `.engine`。

---

## 快速开始

> **Jetson OpenCV 注意事项**：JetPack 自带带 CUDA/GStreamer 支持的 OpenCV，请勿在 Jetson 上运行 `pip install opencv-python` 覆盖系统版本；升级 `ultralytics` 时建议加 `--no-deps` 以保护 NVIDIA 官方 CUDA 版 PyTorch。

### 1. 编译带 CUDA 支持的 `llama.cpp`（在仓库外执行）
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

### 2. 下载权重、导出 TensorRT 引擎并启动服务（在仓库根目录执行）
```bash
# 从 Release v0.1.0 下载预训练 YOLO26n-seg 权重
wget -O vision/yolo26n_visor_seg.pt \
  https://github.com/mfnnny/jetson-edge-cooking-agent/releases/download/v0.1.0/yolo26n_visor_seg.pt

# 在 Jetson 上导出固定尺寸 FP16 TensorRT 引擎
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# 终端 1：启动本地量化 Qwen3.5-VL 服务（可按需通过环境变量覆盖路径）
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py
```

### 3. 运行方式（命令行消融测试 / CSI 摄像头 + Web 控制台）
```bash
# 方式 1：离线视频 + 默认 HOI 掩码触发 + 双帧对比拼图
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe "蘑菇芝士炒蛋" \
  --trigger hoi \
  --model vision/yolo26n_visor_seg.engine

# 方式 2：同视频跑 Jaccard 基线做消融对比（分开保存日志）
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --trigger jaccard \
  --log-jsonl vision/runs/jaccard_vlm_log.jsonl \
  --model vision/yolo26n_visor_seg.engine

# 方式 3：Jetson CSI 摄像头 + 局域网 Web 实时控制台（关闭 gdm3 桌面也可流畅使用）
python3 -m app.cooking_live --csi 0 --recipe "番茄炒蛋" --web --host 0.0.0.0 --port 8000

# 方式 4：USB 摄像头 + 局域网 Web 控制台
python3 -m app.cooking_live --camera 0 --web

# 方式 5：离线视频 + Web 控制台演示
python3 -m app.cooking_live --video path/to/video.mp4 --web --log-jsonl vision/runs/demo_vlm_log.jsonl
```

启动 `--web` 后，在同一局域网内的电脑或手机浏览器访问 `http://<Jetson_IP>:8000`：
* 左侧查看实时分割画面流（MJPEG）；
* 右侧查看菜谱步骤进度条、Qwen 指导/警告，并可勾选 **中文语音播报** 开启浏览器端语音提醒；
* 底部支持 **切换/新增菜谱**（写入 `agent/recipes/*.md` 即刻生效）及 **历史时间段追问**。

### 4. 命令行历史时间问答
```bash
python3 -m agent.history_qa \
  --log vision/runs/demo_vlm_log.jsonl \
  --question "55~63秒发生了什么？"
```

### 5. 运行离线单元测试（无需 GPU 与 VLM 服务）
```bash
python3 -m unittest discover -s tests -v
```

### 6. 可选：使用 `systemd` 后台托管本地 VLM 服务
创建 `~/.config/ag-qwen.env`：
```ini
LLAMA_SERVER=/home/nvidia/llama.cpp/build/bin/llama-server
QWEN_GGUF=/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf
QWEN_MMPROJ=/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf
```
将 `services/ag-qwen.service` 安装并启用至 `~/.config/systemd/user/` 即可。

---

## 已知局限与后续规划

* **空间启发式与防抖窗口**：已在 `vision/visor_events.py` 中排除大型固定背景物（`drawer`、`fridge`、`counter` 等）的双向容器误报，同时在弱光环境下由慢系统 VLM 看图兜底易混淆类别（如 `bowl`/`plate`）。HOI 防抖窗口 `max_gap=1.5s` 在动作切换瞬间可能短暂保留上一条持续关系提示，但 VLM 始终结合最新双帧图像判断。
* **上下文上限**：在 8 GB 统一内存下，`--ctx-size 4096` 是实用上限，更高上下文会压入 Swap 拖慢推理。
* **C++ 快路径重写（规划中）**：目前 `app/cooking_live.py` 通过 `ultralytics` 封装 TensorRT 引擎，后续计划使用 C++（CMake + TensorRT C++ API + CUDA Stream）重写前/后处理与推理循环，进一步压缩 CPU 与内存开销。

---

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
