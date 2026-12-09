# jetson-edge-cooking-agent

[English](README.md) | [简体中文](README_zh.md)

一套完全离线运行在 **NVIDIA Jetson Orin Nano 8 GB**多模态烹饪引导智能体**。

* **快系统（System 1）**：运行`YOLO26n-seg` TensorRT FP16 引擎，直接在 `160×160` 低分辨率二值掩码上计算像素级 **手-物交互（HOI）** 。
* **慢系统（System 2）**：当检测到交互开始、交互结束或到达心跳检查间隔时，将 **`BEFORE / NOW` 双帧横向对比拼图**与结构化 HOI 提示发送至本地模型`Qwen3.5-VL-4B`，由 **3 节点 LangGraph `StateGraph`**（`analyze_event`、`silent_wait`、`print_message`）基于 **5 种确定性状态** 路由决策，实现静默等待、步骤推进、纠错警告与出锅收尾。
* **能力**：支持 **Jetson 摄像头/ 离线视频** 输入源、**异步双线程不卡顿推理**、**局域网 Web 实时控制台**。

---

## 板端实例分割实测预览

| 锅内翻炒食材（`food` 掩码） | 搅打蛋液（`hand:right` + `plate`） | 锅具操作交互（`hand:left`） |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*在 8 GB 统一内存的 Jetson Orin Nano 上，于 720p 域外真实做菜视频中与 `Qwen3.5-VL-4B` 并运行 `YOLO26n-seg`。*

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
1. **双系统异步并发**：摄像头和 `--web` 模式默认开启异步单线程推理，主视觉线程保持流畅扫描与推流，VLM 繁忙时自动丢弃中间冗余帧绝不排队积压；切换菜谱时自动丢弃过期推理结果。
2. **可扩展菜谱库**：纯 Python 标准库实现中英文分词（英文整词 + 中文双字 Bigram）与标题加权检索，新增菜谱只需放入 `.md` 文件或在 Web 界面提交，无需微调模型即可生效。
3. **按时间段历史问答**：每轮成功 VLM 推理自动写入结构化 JSONL 日志，支持提问“55~63 秒发生了什么？”，自动召回区间内直接证据及前后各 1 条邻近上下文，缺失直接证据时诚实回答“无法确定”。


## 仓库目录结构

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          
│   ├── web_server.py            
│   └── start_qwen.py            
├── agent/
│   ├── cooking_graph.py         
│   ├── recipe_store.py          
│   ├── history_qa.py            
│   └── recipes/                 
├── vision/
│   ├── visor_events.py         
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          
├── docs/assets/                 
├── README.md                    
├── README_zh.md                 
├── requirements.txt
└── LICENSE
```

---

## 快速开始


### 1. 编译带 CUDA 支持的 `llama.cpp`
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

### 2. 下载权重、导出 TensorRT 引擎并启动服务
```bash
# 从 Release v0.1.0 下载预训练 YOLO26n-seg 权重
wget -O vision/yolo26n_visor_seg.pt \
  https://github.com/mfnnny/jetson-edge-cooking-agent/releases/download/v0.1.0/yolo26n_visor_seg.pt

# 在 Jetson 上导出固定尺寸 FP16 TensorRT 引擎
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# 终端 1：启动本地量化 Qwen3.5-VL 服务
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py
```

### 3. 运行方式
```bash

# 方式 1：Jetson CSI 摄像头 + 局域网 Web 实时控制台
python3 -m app.cooking_live --csi 0 --recipe "番茄炒蛋" --web --host 0.0.0.0 --port 8000

# 方式 2：USB 摄像头 + 局域网 Web 控制台
python3 -m app.cooking_live --camera 0 --web

# 方式 3：离线视频 + Web 控制台演示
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

### 5. 可选：使用 `systemd` 后台托管本地 VLM 服务
创建 `~/.config/ag-qwen.env`：
```ini
LLAMA_SERVER=/home/nvidia/llama.cpp/build/bin/llama-server
QWEN_GGUF=/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf
QWEN_MMPROJ=/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf
```
将 `services/ag-qwen.service` 安装并启用至 `~/.config/systemd/user/` 即可。

---

## 已知局限与后续规划

* **上下文上限**：在 8 GB 统一内存下，`--ctx-size 4096` 是实用上限，更高上下文会压入 Swap 拖慢推理。
* **C++ 快路径重写（规划中）**：目前 `app/cooking_live.py` 通过 `ultralytics` 封装 TensorRT 引擎，后续计划使用 C++（CMake + TensorRT C++ API + CUDA Stream）重写前/后处理与推理循环，进一步压缩 CPU 与内存开销。

---

## 开源协议

MIT — 详见 [LICENSE](LICENSE)。
