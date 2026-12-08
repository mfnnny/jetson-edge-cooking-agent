# Jetson Edge Multimodal Vision & LangGraph Cooking Guidance System

A **Fast–Slow dual-system edge AI agent** running **100% locally on an 8 GB Jetson Orin Nano** (JetPack 6.2 / TensorRT 10.3).  
It combines a real-time **38.2 FPS TensorRT FP16 YOLO26n-seg** visual monitor with a **quantized 4B Vision-Language Model (`Qwen3.5-VL` via `llama.cpp`)** orchestrated by a **5-state LangGraph `StateGraph`**—achieving **zero OOM** under strict 8 GB unified memory constraints.

---

## On-Device Visual Segmentation Preview (Jetson Orin Nano)

| Sautéing Ingredients (`food` mask) | Whisking Eggs (`hand:right` + `plate`) | Pan Cooking (`hand:left` interaction) |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*Real-time 720p out-of-domain inference running `YOLO26n-seg` (TensorRT 10.3 FP16, 38.2 FPS, 25 MiB GPU) concurrently with `Qwen3.5-VL-4B` in 8 GB unified memory.*

---

## Architecture

```mermaid
flowchart LR
    CAM["Camera / 720p Video"] --> FAST["Fast System<br/>YOLO26n-seg TensorRT FP16<br/>38.2 FPS / 25 MiB GPU"]
    FAST -- "Filters 97.4% redundant frames" --> GATE{"Interaction / State<br/>Change Gate"}
    GATE -- "384-512px Keyframe +<br/>Detection Hints" --> AGENT["Slow System<br/>LangGraph StateGraph<br/>(5 States + Anti-Repetition)"]
    AGENT <--> VLM["Local llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["Structured JSON Guidance<br/>& Anomaly Warnings"]
```

---

## Key Engineering Highlights & Benchmarks

| Metric | Result (Jetson Orin Nano 8 GB) |
|---|---|
| **Vision Model** | End-to-end NMS-free `YOLO26n-seg` trained on 40,604 EPIC-KITCHENS VISOR polygon images (305 classes), 6.7 MB FP16 `.pt` |
| **TensorRT Engine** | Static-shape TensorRT 10.3 FP16 Engine (`9.1 MB`), **26.2 ms/frame (38.2 FPS)** at 720p, **25 MiB** GPU memory |
| **Dual-Model Concurrency** | YOLO + 4B VLM (`Q4_K_M + mmproj-F16`) concurrent in **8 GB unified memory with zero OOM** (`4096` context preserved) |
| **Memory Optimization** | Diagnosed swap saturation via `tegrastats`; resolved with `--cache-ram 0`, `q8_0` KV cache quantization, and `--flash-attn on` |
| **Frame Filtering** | Fast system tracks hand–utensil sets with **Jaccard similarity (< 0.5) + min/max interval gating**, **filtering out 97.4% of redundant frames** |
| **JSON Latency Fix** | Disabled Qwen3.5 reasoning template after raw HTTP debugging (`JSONDecodeError`), cutting latency **8.6 s → 0.35 s (-95.9%)** |
| **Out-of-Domain E2E Test** | 96 s real cooking video: **11 accurate triggers (5.21 s avg)**, intro filtering, step progression & anomalous ingredient warning |

---

## Repository Structure

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast–Slow dual-system entrypoint (YOLO + LangGraph)
│   └── start_qwen.py            # Memory-tuned llama-server launcher (8 GB Jetson)
├── agent/
│   └── cooking_graph.py         # 5-state LangGraph StateGraph & ephemeral-image memory policy
├── vision/
│   ├── visor_events.py          # TensorRT instance segmentation -> hand-object interaction events
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl   # Sample real-world event log
├── services/
│   └── ag-qwen.service          # systemd user service for local VLM inference
├── requirements.txt
└── LICENSE
```

> **Note on Large Binaries**: Pre-trained weights (`yolo26n_visor_seg.pt` / `.onnx`), TensorRT `.engine` files (hardware-specific), and demo videos are excluded from Git history. Upload weights to **GitHub Releases** and build the `.engine` locally on your target Jetson device.

---

## Quick Start (Jetson Orin Nano / JetPack 6.2)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Build TensorRT FP16 Engine (on target Jetson)
```bash
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640
```

### 3. Start Local Quantized VLM Server (`llama.cpp`)
Configure model paths via environment variables (or place them under `/home/nvidia/`):
```bash
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf

python3 app/start_qwen.py
```

### 4. Run the Fast–Slow Cooking Guidance Pipeline
```bash
python3 app/cooking_live.py \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --model vision/yolo26n_visor_seg.engine
```

---

## License

MIT License — see [LICENSE](LICENSE).
