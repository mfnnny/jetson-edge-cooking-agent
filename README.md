# jetson-edge-cooking-agent

English | [简体中文](README_zh.md)

A Fast-Slow dual-system cooking guidance pipeline running locally on an **8 GB Jetson Orin Nano** (JetPack 6.2, TensorRT 10.3).

The fast path runs an end-to-end NMS-free `YOLO26n-seg` TensorRT FP16 engine (model throughput: ~26.2 ms/frame, 38.2 FPS; live pipeline samples every 6th frame at ~5 FPS to save Jetson CPU/GPU budget) and computes pixel-level **hand-object interaction (HOI)** events directly on `160x160` binary masks (`vision/visor_events.py`). When a new interaction is confirmed (or during periodic heartbeat checks), the slow path forwards a 512px JPEG keyframe and structured HOI hints to a local quantized `Qwen3.5-VL-4B` (`llama.cpp`) orchestrated by a **3-node LangGraph `StateGraph`** (`analyze_event`, `silent_wait`, `print_message`) routing on **5 LLM-classified statuses**. A `--trigger jaccard` baseline mode is also retained for ablation comparison.

## On-Device Visual Segmentation Preview

| Sautéing Ingredients (`food` mask) | Whisking Eggs (`hand:right` + `plate`) | Pan Cooking (`hand:left` interaction) |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*720p out-of-domain test video running `YOLO26n-seg` (TensorRT FP16, 25 MiB GPU) concurrently with `Qwen3.5-VL-4B` in 8 GB unified memory.*

## Architecture

```mermaid
flowchart LR
    CAM["Camera / 720p Video"] --> FAST["Fast Path<br/>YOLO26n-seg TensorRT FP16<br/>~26 ms/frame · 25 MiB GPU"]
    FAST -- "160x160 Mask HOI +<br/>Temporal Debounce" --> GATE{"HOI Event Gate<br/>(or Jaccard Baseline)"}
    GATE -- "512px Keyframe +<br/>Structured HOI Hints" --> AGENT["Slow Path<br/>3-Node LangGraph StateGraph<br/>(5 Statuses + Anti-Repetition)"]
    AGENT <--> VLM["Local llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["Structured JSON Guidance<br/>& Warnings"]
```

## Measured Performance (Jetson Orin Nano 8 GB)

| Component / Metric | Measured Result |
|---|---|
| Vision model | `YOLO26n-seg` trained on 40,604 EPIC-KITCHENS VISOR polygon images (305 classes), 6.7 MB FP16 `.pt` |
| TensorRT engine | Static-shape FP16 engine (`9.1 MB`), **26.2 ms/frame (38.2 FPS)** model throughput on 720p video, **25 MiB** GPU RAM (`cooking_live.py` scans at `stride=6`, ~5 FPS) |
| Dual-model memory | YOLO + 4B VLM (`Q4_K_M` + `mmproj-F16`) running concurrently in **8 GB unified RAM** with `4096` context, zero OOM |
| Frame filtering (`jaccard` baseline) | Jaccard similarity (< 0.5) + min/max interval gating filters **97.4% of sampled frames (`stride=6`)** before calling VLM |
| Out-of-domain E2E (`jaccard` baseline) | 96 s real cooking video: **11 triggers (5.21 s avg)**, skips intros, tracks step progress, catches anomalous ingredient error |
| Out-of-domain E2E (`hoi` mode) | *To be re-measured on Jetson after HOI merge (compare `--trigger hoi` vs `--trigger jaccard`)* |
| Structured JSON latency | Dropped from **8.6 s to 0.35 s (-95.9%)** after disabling Qwen3.5 thinking mode |

## Jetson 8 GB Practical Tips & Debugging Notes

Running a vision model and a 4B VLM concurrently on an 8 GB unified-memory Jetson leaves very little headroom. A few practical things that made the difference between constant OOM crashes and stable runs:

1. **Disable the Ubuntu desktop GUI (strongly recommended)**
   The default GNOME desktop takes ~600–800 MB of unified RAM. Booting into headless multi-user mode frees that memory for the VLM and KV cache:
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   # Or stop temporarily for the current session:
   # sudo systemctl stop gdm3
   ```
2. **Turn off `llama-server` prompt RAM cache (`--cache-ram 0`)**
   By default, `llama-server` caches multi-turn image prompts in RAM. Checking `tegrastats` showed Swap filling up within a few visual turns before the Linux OOM killer terminated the process. Combining `--cache-ram 0`, `--cache-type-k q8_0`, `--cache-type-v q8_0`, and `--flash-attn on` stabilized memory usage.
3. **Disable thinking mode when expecting strict JSON**
   Inspecting raw HTTP responses revealed that Qwen3.5 reasoning tokens were consuming the output token budget, leaving an empty message body and causing `JSONDecodeError`. Disabling the thinking template fixed parsing failures and reduced latency from 8.6 s to 0.35 s.

## Known Limitations & Roadmap

- **Spatial relation heuristics & sample log**: Earlier heuristic rules triggered inverted container relations (e.g., `drawer` inside `bowl` in the sample log `vision/runs/test_scrambled_eggs_events.jsonl`, which was recorded before this fix) because any 15-pixel overlap matched regardless of area ratio. This has been fixed by adding large fixtures (`drawer`, `counter`, etc.) to `SURFACE_CLASSES` and requiring both `overlap >= 15 px`, `overlap / obj_area >= 0.20`, and `obj_area <= surf_area`. Under dim kitchen lighting, `YOLO26n-seg` can still confuse visually similar classes (`bowl`/`plate`), which is why the slow VLM path inspects the 512px keyframe rather than relying purely on detection labels.
- **Debounce persistence window**: In `--trigger hoi` mode, `TemporalEventAggregator` retains an active relation for up to `max_gap` (1.5 s) after disappearance to prevent flicker. Immediately after switching actions (e.g., moving from `bowl` to `pan`), the previous relation may briefly remain in the "ongoing interactions" hint, though the VLM still sees the live 512px keyframe.
- **Language note**: Recipe templates and VLM system prompts in `agent/cooking_graph.py` are currently written in Chinese for local testing; JSON schema keys and pipeline interfaces are in English.
- **Context ceiling**: On 8 GB unified memory, keeping `--ctx-size` at `4096` is the practical ceiling; higher context sizes still push into Swap.
- **Python fast-path wrapper**: `app/cooking_live.py` currently wraps the TensorRT engine via `ultralytics`. Planned next step is rewriting the pre/post-processing and TensorRT inference loop in C++ (CMake + TensorRT C++ API + CUDA streams) to further cut CPU overhead and memory footprint.

## Repository Structure

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast-Slow entrypoint (HOI mask trigger & Jaccard baseline)
│   └── start_qwen.py            # Memory-tuned llama-server launcher
├── agent/
│   └── cooking_graph.py         # 3-node LangGraph StateGraph (5 statuses) & memory policy
├── vision/
│   ├── visor_events.py          # 160x160 Mask HOI extraction & temporal debounce (used by cooking_live.py)
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          # systemd user unit for local VLM server
├── docs/assets/                 # On-device segmentation screenshots
├── requirements.txt
└── LICENSE
```

> Large binaries (`.pt`, `.onnx`, hardware-specific `.engine`, and raw videos) are excluded from Git. Download the pre-trained `yolo26n_visor_seg.pt` weights from [GitHub Releases (`v0.1.0`)](https://github.com/mfnnny/jetson-edge-cooking-agent/releases/tag/v0.1.0) and export the TensorRT `.engine` directly on your target Jetson device.

## Quick Start

> **Jetson OpenCV note**: JetPack ships with a CUDA-enabled OpenCV build. Avoid overwriting it with `pip install opencv-python` on Jetson; install only `ultralytics`, `numpy`, and `langgraph` if OpenCV is already present.

### 1. Build `llama.cpp` with CUDA support (outside this repo)
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

### 2. Download weights, export engine & run pipeline (from this repo root)
```bash
# Download pre-trained YOLO26n-seg weights from Release v0.1.0
wget -O vision/yolo26n_visor_seg.pt \
  https://github.com/mfnnny/jetson-edge-cooking-agent/releases/download/v0.1.0/yolo26n_visor_seg.pt

# Export TensorRT FP16 engine on Jetson
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# Launch local quantized VLM server (override paths via env vars if needed)
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py

# Run the Fast-Slow pipeline with Mask HOI trigger (default)
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --trigger hoi \
  --model vision/yolo26n_visor_seg.engine

# Or run the Jaccard baseline on the same video for ablation comparison
python3 -m app.cooking_live \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --trigger jaccard \
  --model vision/yolo26n_visor_seg.engine
```

### Optional: Run VLM server via `systemd`
Create `~/.config/ag-qwen.env`:
```ini
LLAMA_SERVER=/home/nvidia/llama.cpp/build/bin/llama-server
QWEN_GGUF=/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf
QWEN_MMPROJ=/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf
```
Then install and enable `services/ag-qwen.service` under `~/.config/systemd/user/`.

## License

MIT — see [LICENSE](LICENSE).
