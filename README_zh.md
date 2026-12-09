# jetson-edge-cooking-agent

[English](README.md) | 简体中文

面向 **8 GB Jetson Orin Nano**（JetPack 6.2 / TensorRT 10.3）的本地端侧 **Fast-Slow 快慢双系统**多模态烹饪引导管线。

快系统运行端到端无 NMS 的 `YOLO26n-seg` TensorRT FP16 引擎（模型吞吐上限约 26.2 ms/帧、38.2 FPS；主程序默认按 `stride=6` 抽帧以约 5 FPS 扫描，节省 Jetson 算力），并直接在 `160x160` 低分辨率二值 Mask 上计算像素级**手-物交互（HOI）**与时序防抖事件（`vision/visor_events.py`）。当确认新交互或达到定时心跳时，慢系统将 512px JPEG 关键帧与结构化交互提示发送给本地量化的 `Qwen3.5-VL-4B`（`llama.cpp`），由 **3 节点 LangGraph `StateGraph`**（`analyze_event`、`silent_wait`、`print_message`）基于 **5 种模型分类状态**完成路由与防复读播报。主程序同时保留了 `--trigger jaccard` 基线模式，方便在同一段视频上做消融对比。

## 端侧实例分割实机预览

| 锅中翻炒食材（`food` 掩码） | 碗中打蛋（`hand:right` + `plate`） | 锅具交互（`hand:left`） |
| :---: | :---: | :---: |
| ![锅中食材分割](docs/assets/demo_pan_food_seg.jpg) | ![手与容器分割](docs/assets/demo_hand_bowl_seg.jpg) | ![翻炒交互分割](docs/assets/demo_cooking_hand_seg.jpg) |

*720p 域外真实做菜视频实测：`YOLO26n-seg`（TensorRT FP16，仅占 25 MiB 显存）与 `Qwen3.5-VL-4B` 在 8 GB 统一内存中并发运行。*

## 系统架构

```mermaid
flowchart LR
    CAM["摄像头 / 720p 视频流"] --> FAST["快系统<br/>YOLO26n-seg TensorRT FP16<br/>~26 ms/帧 · 25 MiB 显存"]
    FAST -- "160x160 Mask HOI +<br/>时序防抖 (0.8s / 1.5s)" --> GATE{"HOI 事件门控<br/>（或 Jaccard 基线）"}
    GATE -- "512px 关键帧 +<br/>结构化交互提示" --> AGENT["慢系统<br/>3 节点 LangGraph StateGraph<br/>（5 种分类状态 + 防复读）"]
    AGENT <--> VLM["本地 llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["结构化 JSON 指导<br/>与异常纠错提醒"]
```

## 实测性能（Jetson Orin Nano 8 GB）

| 模块 / 指标 | 实测结果 |
|---|---|
| 视觉分割模型 | 基于 40,604 张 EPIC-KITCHENS VISOR 多边形标注（305 类）训练的无 NMS `YOLO26n-seg`，半精度 `.pt` 权重 6.7 MB |
| TensorRT 引擎 | 固定输入 FP16 引擎（`9.1 MB`），720p 视频单帧吞吐 **26.2 ms（38.2 FPS）**，GPU 显存仅占 **25 MiB**（`cooking_live.py` 默认 `stride=6` 约 5 FPS 扫描） |
| 双模型并发内存 | YOLO + 4B VLM（`Q4_K_M` + `mmproj-F16`）在 **8 GB 统一内存**中稳定并发、保留 `4096` 上下文，零 OOM |
| 冗余帧过滤（`jaccard` 基线） | 物体集合 Jaccard（< 0.5）+ 时间间隔门控，调用 VLM 前过滤 **97.4% 的采样帧（`stride=6`）** |
| 域外端到端实测（`jaccard` 基线） | 96 s 真实做菜视频：**精准唤醒 11 次（均值 5.21 s/次）**，稳定跳过片头、推进步骤并拦截“误加牛奶”异常操作 |
| 域外端到端实测（`hoi` 模式） | *合并 HOI 触发后待在 Jetson 上重跑实测（同视频对比 `--trigger hoi` 与 `--trigger jaccard`）* |
| 结构化 JSON 响应耗时 | 关闭 Qwen3.5 思考模式后，响应耗时从 **8.6 s 降至 0.35 s（-95.9%）** |

## Jetson 8 GB 实战内存优化与排障笔记

在 8 GB 统一内存的 Jetson 上同时跑视觉分割和 4B 多模态大模型，内存余量非常紧张。以下是让系统从频繁 OOM 到稳定运行的关键实践：

1. **强烈建议关闭 Ubuntu 图形桌面（GUI）**
   默认的 GNOME 桌面会占用约 600–800 MB 统一内存。切换到纯命令行多用户模式可直接把这部分内存让给 VLM 和 KV Cache：
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   # 或仅在当前会话临时关闭桌面：
   # sudo systemctl stop gdm3
   ```
2. **关闭 `llama-server` 的 Prompt 内存缓存（`--cache-ram 0`）**
   默认情况下 `llama-server` 会在内存中持续囤积多轮图文 Prompt 缓存。通过 `tegrastats` 观测发现跑几轮看图后 Swap 就会被打满并触发 Linux OOM Killer。组合使用 `--cache-ram 0`、`--cache-type-k q8_0`、`--cache-type-v q8_0` 与 `--flash-attn on` 后内存曲线趋于稳定。
3. **要求严格 JSON 输出时关闭思考模式**
   抓取 HTTP 原始响应定位到 Qwen3.5 的思考 token 耗尽了输出长度上限，导致正文为空并触发 `JSONDecodeError`。关闭 thinking 模板后解析彻底恢复正常，单次耗时也从 8.6 s 降到 0.35 s。

## 已知局限与后续计划

- **空间包含规则与示例日志说明**：早期版本仅用“重叠 ≥ 15 像素”判定空间包含，未排除大型家具/台面且未校验面积占比，导致示例日志 `vision/runs/test_scrambled_eggs_events.jsonl`（修复前录制）中出现过 `drawer 位于 bowl` 的方向颠倒误检。现已将 `drawer`、`counter` 等加入 `SURFACE_CLASSES`，并要求同时满足 `overlap >= 15 px`、`overlap / obj_area >= 0.20` 及 `obj_area <= surf_area`。此外，暗光厨房环境下 `YOLO26n-seg` 仍偶发混淆外观接近的类别（如 `bowl`/`plate`），这也是慢系统坚持把 512px 关键帧交给 VLM 结合画面兜底的原因。
- **时序防抖残留窗口**：在 `--trigger hoi` 模式下，`TemporalEventAggregator` 在交互消失后最多保留 `max_gap`（1.5 s）以防止检测抖动。因此刚切换动作时（如手从 `bowl` 转向 `pan`），“持续中的交互”提示中可能短暂保留上一个动作，不过 VLM 同时能看到实时 512px 关键帧。
- **语言说明**：`agent/cooking_graph.py` 中的菜谱模板与系统 Prompt 目前使用中文（便于本地中文实测），JSON 字段名与代码接口均为英文。
- **上下文长度上限**：在 8 GB 统一内存上，`--ctx-size 4096` 基本是实用上限，继续调大会再次压入 Swap。
- **快系统 Python 封装**：目前 `app/cooking_live.py` 仍通过 `ultralytics` 调用 TensorRT 引擎；下一步计划用 C++（CMake + TensorRT C++ API + CUDA Stream）重写前/后处理与推理循环，进一步压低 CPU 占用与内存开销。

## 目录结构

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast-Slow 主入口（支持 HOI 掩码触发与 Jaccard 基线）
│   └── start_qwen.py            # 面向 8 GB Jetson 优化的 llama-server 启动脚本
├── agent/
│   └── cooking_graph.py         # 3 节点 LangGraph 状态机（5 种分类状态）与记忆管理
├── vision/
│   ├── visor_events.py          # 160x160 Mask HOI 交互提取与时序防抖（供 cooking_live.py 调用）
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          # 本地 VLM 推理服务的 systemd 用户单元
├── docs/assets/                 # 端侧实机分割预览图
├── requirements.txt
└── LICENSE
```

> 大体积二进制文件（`.pt`、`.onnx`、绑定特定设备的 `.engine` 以及原始视频）不纳入 Git。请从 [GitHub Releases (`v0.1.0`)](https://github.com/mfnnny/jetson-edge-cooking-agent/releases/tag/v0.1.0) 下载预训练权重 `yolo26n_visor_seg.pt`，并在目标 Jetson 设备上本地导出 TensorRT `.engine`。

## 快速开始

> **Jetson OpenCV 提示**：JetPack 自带支持 CUDA 的 OpenCV，请避免在 Jetson 上用 `pip install opencv-python` 覆盖系统版本；如果系统已有 OpenCV，仅安装 `ultralytics`、`numpy` 和 `langgraph` 即可。

### 1. 编译带 CUDA 支持的 `llama.cpp`（在仓库外目录执行）
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

### 2. 下载权重、导出引擎并运行管线（在仓库根目录执行）
```bash
# 从 Release v0.1.0 下载预训练 YOLO26n-seg 权重
wget -O vision/yolo26n_visor_seg.pt \
  https://github.com/mfnnny/jetson-edge-cooking-agent/releases/download/v0.1.0/yolo26n_visor_seg.pt

# 在 Jetson 上导出 TensorRT FP16 引擎
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# 启动本地量化 VLM 服务（可通过环境变量覆盖默认路径）
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py

# 使用默认 Mask HOI 交互事件触发运行 Fast-Slow 管线
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --trigger hoi \
  --model vision/yolo26n_visor_seg.engine

# 或在同一视频上运行 Jaccard 基线模式做消融对比
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --trigger jaccard \
  --model vision/yolo26n_visor_seg.engine
```

### 可选：使用 `systemd` 托管 VLM 服务
新建 `~/.config/ag-qwen.env`：
```ini
LLAMA_SERVER=/home/nvidia/llama.cpp/build/bin/llama-server
QWEN_GGUF=/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf
QWEN_MMPROJ=/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf
```
然后将 `services/ag-qwen.service` 放入 `~/.config/systemd/user/` 并启用即可。

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
