# jetson-edge-cooking-agent

[English](README.md) | [简体中文](README_zh.md)

A fully offline multimodal cooking guidance agent running locally on **NVIDIA Jetson Orin Nano 8 GB**.

* **Fast Path (System 1)**: Runs a `YOLO26n-seg` TensorRT FP16 engine and computes pixel-level **hand-object interaction (HOI)** directly on `160×160` low-resolution binary masks.
* **Slow Path (System 2)**: When an interaction starts, ends, or reaches a periodic heartbeat interval, sends a **`BEFORE / NOW` side-by-side frame collage** along with structured HOI hints to a local `Qwen3.5-VL-4B` model. A **3-node LangGraph `StateGraph`** (`analyze_event`, `silent_wait`, `print_message`) routes across **5 deterministic statuses** for silent monitoring, step progression, error warnings, and dish completion.
* **Capabilities**: Supports **Jetson cameras / offline video** inputs, **non-blocking asynchronous dual-thread inference**, and a **LAN Web live dashboard**.

---

## Architecture

```mermaid
flowchart LR
    CAM["CSI / USB Camera / Video"] --> FAST["Fast Path<br/>YOLO26n-seg TensorRT FP16<br/>~26.2 ms/frame · 25 MiB GPU"]
    FAST -- "160x160 Mask HOI +<br/>Temporal Debounce" --> GATE{"HOI Event Gate<br/>(or Jaccard Baseline)"}
    GATE -- "BEFORE / NOW Collage +<br/>Structured HOI Hints" --> AGENT["Slow Path<br/>3-Node LangGraph StateGraph<br/>(5 Deterministic Statuses + Anti-Repetition)"]
    FAST -- "Latest Mask Overlay JPEG" --> WEB["LAN Web Dashboard<br/>MJPEG Stream + JSON API"]
    AGENT <--> VLM["Local llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["Structured JSON Guidance / Warnings<br/>& JSONL Observation Logs"]
    OUT --> WEB
```

### Core Features
1. **Asynchronous Dual-System Concurrency**: Camera and `--web` modes enable single-thread asynchronous VLM inference by default. The main vision thread keeps scanning and streaming smoothly, drops redundant frames while the VLM is busy to avoid backlog, and discards stale inference results upon recipe switches.
2. **Extensible Recipe Library**: Implements bilingual tokenization (English full tokens + Chinese character bigrams) and title-weighted retrieval using only the Python standard library. Add new recipes simply by placing `.md` files in `agent/recipes/` or submitting them via the Web UI—no fine-tuning required.
3. **Time-Range History QA**: Every successful VLM turn appends a structured JSONL record tagged with `session_id` and `recipe_id`. Ask questions like *"What happened between 55 and 63 seconds?"* to retrieve direct in-range evidence plus up to one neighboring observation on each side, honestly reporting uncertainty when direct evidence is missing.

---

## Repository Structure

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
├── README.md
├── README_zh.md
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Build `llama.cpp` with CUDA Support
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

### 2. Download Weights, Export TensorRT Engine & Start Local VLM Server
```bash
# Download pre-trained YOLO26n-seg weights from Release v0.1.0
wget -O vision/yolo26n_visor_seg.pt \
  https://github.com/mfnnny/jetson-edge-cooking-agent/releases/download/v0.1.0/yolo26n_visor_seg.pt

# Export fixed-shape FP16 TensorRT engine on Jetson
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# Terminal 1: Launch local quantized Qwen3.5-VL server
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py
```

### 3. Run Modes
```bash
# Mode 1: Jetson CSI camera + LAN Web live dashboard
python3 -m app.cooking_live --csi 0 --recipe "番茄炒蛋" --web --host 0.0.0.0 --port 8000

# Mode 2: USB camera + LAN Web dashboard
python3 -m app.cooking_live --camera 0 --web

# Mode 3: Offline video + Web dashboard demo
python3 -m app.cooking_live --video path/to/video.mp4 --web --log-jsonl vision/runs/demo_vlm_log.jsonl
```

After starting with `--web`, open `http://<Jetson_IP>:8000` in a browser on any computer or phone on the same LAN:
* **Left panel**: Live segmentation MJPEG stream;
* **Right panel**: Recipe step progress bar, Qwen guidance/warnings, and a browser-side **Chinese voice readout** toggle (`window.speechSynthesis`, zero Jetson memory overhead);
* **Bottom panel**: Switch or add new recipes (saved immediately to `agent/recipes/*.md`) and ask time-range history questions.

### 4. CLI Time-Range History QA
```bash
python3 -m agent.history_qa \
  --log vision/runs/demo_vlm_log.jsonl \
  --question "55~63秒发生了什么？"
```

### 5. Optional: Run VLM Server via `systemd`
Create `~/.config/ag-qwen.env`:
```ini
LLAMA_SERVER=/home/nvidia/llama.cpp/build/bin/llama-server
QWEN_GGUF=/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf
QWEN_MMPROJ=/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf
```
Install and enable `services/ag-qwen.service` under `~/.config/systemd/user/`.

---

## Known Limitations & Roadmap

* **Context ceiling**: On 8 GB unified memory, `--ctx-size 4096` is the practical ceiling; higher context sizes spill into Swap and slow down inference.
* **C++ fast-path rewrite (planned)**: `app/cooking_live.py` currently wraps the TensorRT engine via `ultralytics`. A planned next step is rewriting pre/post-processing and the TensorRT inference loop in C++ (CMake + TensorRT C++ API + CUDA streams) to further reduce CPU and memory overhead.

---

## License

MIT — see [LICENSE](LICENSE).
