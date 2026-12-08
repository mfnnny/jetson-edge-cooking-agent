# jetson-edge-cooking-agent

A Fast-Slow dual-system cooking guidance pipeline running locally on an **8 GB Jetson Orin Nano** (JetPack 6.2, TensorRT 10.3).

The fast path runs an end-to-end NMS-free `YOLO26n-seg` TensorRT FP16 engine (~26 ms/frame, 38 FPS) to track hand-utensil interactions and filter out redundant video frames. When a meaningful scene change occurs, the slow path forwards a resized keyframe and detection hints to a local quantized `Qwen3.5-VL-4B` (`llama.cpp`) orchestrated by a 5-state LangGraph `StateGraph`.

## On-Device Visual Segmentation Preview

| Sautéing Ingredients (`food` mask) | Whisking Eggs (`hand:right` + `plate`) | Pan Cooking (`hand:left` interaction) |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*720p out-of-domain test video running `YOLO26n-seg` (TensorRT FP16, 25 MiB GPU) concurrently with `Qwen3.5-VL-4B` in 8 GB unified memory.*

## Architecture

```mermaid
flowchart LR
    CAM["Camera / 720p Video"] --> FAST["Fast Path<br/>YOLO26n-seg TensorRT FP16<br/>~26 ms/frame · 25 MiB GPU"]
    FAST -- "Filters 97.4% redundant frames" --> GATE{"Jaccard (< 0.5) &<br/>Interval Gate"}
    GATE -- "Keyframe +<br/>Detection Hints" --> AGENT["Slow Path<br/>LangGraph StateGraph<br/>(5 States + Anti-Repetition)"]
    AGENT <--> VLM["Local llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["Structured JSON Guidance<br/>& Warnings"]
```

## Measured Performance (Jetson Orin Nano 8 GB)

| Component / Metric | Measured Result |
|---|---|
| Vision model | `YOLO26n-seg` trained on 40,604 EPIC-KITCHENS VISOR polygon images (305 classes), 6.7 MB FP16 `.pt` |
| TensorRT engine | Static-shape FP16 engine (`9.1 MB`), **26.2 ms/frame (38.2 FPS)** on 720p video, **25 MiB** GPU RAM |
| Dual-model memory | YOLO + 4B VLM (`Q4_K_M` + `mmproj-F16`) running concurrently in **8 GB unified RAM** with `4096` context, zero OOM |
| Frame filtering | Jaccard similarity (< 0.5) + min/max interval gating filters **97.4%** of redundant frames |
| Structured JSON latency | Dropped from **8.6 s to 0.35 s (-95.9%)** after disabling Qwen3.5 thinking mode |
| Out-of-domain E2E test | 96 s real cooking video: **11 triggers (5.21 s avg)**, skips intros, tracks step progress, catches anomalous ingredient error |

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

- **Lighting sensitivity**: Under dim kitchen lighting, `YOLO26n-seg` occasionally confuses `bowl` and `plate` classes, which is why the slow VLM path receives the keyframe rather than relying purely on detection labels.
- **Context ceiling**: On 8 GB unified memory, keeping `--ctx-size` at `4096` is the practical ceiling; higher context sizes still push into Swap.
- **Python fast-path wrapper**: `app/cooking_live.py` currently wraps the TensorRT engine via `ultralytics`. Planned next step is rewriting the pre/post-processing and TensorRT inference loop in C++ (CMake + TensorRT C++ API + CUDA streams) to further cut CPU overhead and memory footprint.

## Repository Structure

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast-Slow dual-system entrypoint
│   └── start_qwen.py            # Memory-tuned llama-server launcher
├── agent/
│   └── cooking_graph.py         # 5-state LangGraph StateGraph & memory policy
├── vision/
│   ├── visor_events.py          # TensorRT instance segmentation -> interaction events
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          # systemd user unit for local VLM server
├── docs/assets/                 # On-device segmentation screenshots
├── requirements.txt
└── LICENSE
```

> Weights (`.pt` / `.onnx`), device-specific TensorRT `.engine` files, and raw videos are excluded from Git. Export the `.engine` directly on your target Jetson device.

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Export TensorRT FP16 engine on Jetson
yolo export model=vision/yolo26n_visor_seg.pt format=engine half=True imgsz=640

# 3. Launch local quantized VLM server (override paths via env vars if needed)
export LLAMA_SERVER=/path/to/llama-server
export QWEN_GGUF=/path/to/Qwen3.5-4B-Q4_K_M.gguf
export QWEN_MMPROJ=/path/to/mmproj-F16.gguf
python3 app/start_qwen.py

# 4. Run the Fast-Slow pipeline
python3 app/cooking_live.py \
  --video path/to/video.mp4 \
  --recipe scrambled_eggs \
  --model vision/yolo26n_visor_seg.engine
```

## License

MIT — see [LICENSE](LICENSE).
