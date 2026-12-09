# jetson-edge-cooking-agent

[English](README.md) | [简体中文](README_zh.md)

A Fast-Slow dual-system cooking guidance pipeline running locally on an **8 GB Jetson Orin Nano** (JetPack 6.2, TensorRT 10.3).

The fast path runs an end-to-end NMS-free `YOLO26n-seg` TensorRT FP16 engine (model throughput: ~26.2 ms/frame, 38.2 FPS; live pipeline samples every 6th frame at ~5 FPS to save Jetson CPU/GPU budget) and computes pixel-level **hand-object interaction (HOI)** events directly on `160x160` binary masks (`vision/visor_events.py`). When an interaction begins or ends, or a heartbeat is due for an active relation or detected object, the slow path sends structured HOI hints and a JPEG showing **BEFORE / NOW** frames (384px maximum side by default) to a local quantized `Qwen3.5-VL-4B` (`llama.cpp`). A **3-node LangGraph `StateGraph`** (`analyze_event`, `silent_wait`, `print_message`) routes on **5 LLM-classified statuses**. The `--trigger jaccard` baseline remains available for ablation comparison.

## On-Device Visual Segmentation Preview

| Sautéing Ingredients (`food` mask) | Whisking Eggs (`hand:right` + `plate`) | Pan Cooking (`hand:left` interaction) |
| :---: | :---: | :---: |
| ![Pan Food Segmentation](docs/assets/demo_pan_food_seg.jpg) | ![Hand Bowl Segmentation](docs/assets/demo_hand_bowl_seg.jpg) | ![Cooking Hand Segmentation](docs/assets/demo_cooking_hand_seg.jpg) |

*720p out-of-domain test video running `YOLO26n-seg` (TensorRT FP16, 25 MiB GPU) concurrently with `Qwen3.5-VL-4B` in 8 GB unified memory.*

## Architecture

```mermaid
flowchart LR
    CAM["CSI / USB / Video"] --> FAST["Fast Path<br/>YOLO26n-seg TensorRT FP16<br/>~26 ms/frame · 25 MiB GPU"]
    FAST -- "160x160 Mask HOI +<br/>Temporal Debounce" --> GATE{"HOI Event Gate<br/>(or Jaccard Baseline)"}
    GATE -- "BEFORE / NOW JPEG +<br/>Structured HOI Hints" --> AGENT["Slow Path<br/>3-Node LangGraph StateGraph<br/>(5 Statuses + Anti-Repetition)"]
    FAST -- "Latest Mask JPEG" --> WEB["LAN Dashboard<br/>MJPEG + JSON"]
    AGENT <--> VLM["Local llama-server<br/>Qwen3.5-VL-4B Q4_K_M<br/>q8_0 KV Cache + FlashAttn"]
    AGENT --> OUT["Structured JSON Guidance<br/>& Warnings"]
    OUT --> WEB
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

- **Spatial relation heuristics & sample log**: Earlier heuristic rules triggered inverted container relations (e.g., `drawer` inside `bowl` in the sample log `vision/runs/test_scrambled_eggs_events.jsonl`, which was recorded before this fix) because any 15-pixel overlap matched regardless of area ratio. The containment rule excludes large fixtures (`drawer`, `counter`, etc.) on either side and requires `overlap >= 15 px`, `overlap / obj_area >= 0.20`, and `obj_area <= surf_area`. Under dim kitchen lighting, `YOLO26n-seg` can still confuse visually similar classes (`bowl`/`plate`), so the VLM also inspects the keyframe.
- **Debounce persistence window**: In `--trigger hoi` mode, `TemporalEventAggregator` retains an active relation for up to `max_gap` (1.5 s) after disappearance to prevent flicker. Immediately after switching actions (e.g., moving from `bowl` to `pan`), the previous relation may briefly remain in the "ongoing interactions" hint, though the VLM still sees the current keyframe.
- **Language note**: Recipe templates and VLM system prompts in `agent/cooking_graph.py` are currently written in Chinese for local testing; JSON schema keys and pipeline interfaces are in English.
- **Context ceiling**: On 8 GB unified memory, keeping `--ctx-size` at `4096` is the practical ceiling; higher context sizes still push into Swap.
- **Python fast-path wrapper**: `app/cooking_live.py` currently wraps the TensorRT engine via `ultralytics`. Planned next step is rewriting the pre/post-processing and TensorRT inference loop in C++ (CMake + TensorRT C++ API + CUDA streams) to further cut CPU overhead and memory footprint.

## Repository Structure

```text
jetson-edge-cooking-agent/
├── app/
│   ├── cooking_live.py          # Fast-Slow entrypoint (HOI mask trigger & Jaccard baseline)
│   ├── web_server.py            # Standard-library HTTP server and embedded dashboard
│   └── start_qwen.py            # Memory-tuned llama-server launcher
├── agent/
│   ├── cooking_graph.py         # 3-node LangGraph StateGraph (5 statuses) & memory policy
│   ├── history_qa.py            # Time-range question answering over JSONL logs
│   ├── recipe_store.py          # Markdown recipe loading, retrieval and creation
│   └── recipes/                # Built-in and user-added recipes
├── vision/
│   ├── visor_events.py          # 160x160 Mask HOI extraction & temporal debounce (used by cooking_live.py)
│   └── runs/
│       └── test_scrambled_eggs_events.jsonl
├── services/
│   └── ag-qwen.service          # systemd user unit for local VLM server
├── docs/assets/                 # On-device segmentation screenshots
├── tests/                       # 32 offline unit tests (Milestone 1–3)
├── README.md                    # English documentation
├── README_zh.md                 # Chinese documentation (简体中文文档)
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

Set `--keyframe-size` to adjust the maximum image side in pixels. The pipeline samples up to 10 small reference frames and picks the one closest to 2 seconds before the current frame, within a 1–4 second window. It sends a single frame when that window has no reference. Add `--no-pair-collage` for single-frame comparisons. Each successful VLM call appends one UTF-8 JSON record to `vision/runs/<video_stem>_vlm_log.jsonl`. Use `--log-jsonl PATH` to keep logs from separate runs or trigger modes apart.

### CSI, USB and the headless LAN dashboard

Choose exactly one input. `--csi` uses the Jetson Argus GStreamer pipeline at 1280 × 720 and 30 FPS. It requires an Argus-compatible CSI sensor and OpenCV built with GStreamer. `--camera` opens a USB camera by OpenCV index. Both options default to index `0` when supplied without a value. [NVIDIA Jetson camera documentation](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/CameraDevelopment/CameraSoftwareDevelopmentSolution.html)

```bash
# Jetson CSI camera and LAN dashboard (works with gdm3 stopped)
python3 -m app.cooking_live --csi 0 --web --host 0.0.0.0 --port 8000

# USB camera and dashboard
python3 -m app.cooking_live --camera 0 --web

# Pace a recorded clip for a dashboard demo
python3 -m app.cooking_live --video path/to/video.mp4 --web --log-jsonl vision/runs/demo_vlm_log.jsonl
```

Open `http://<jetson-lan-ip>:8000` from a computer or phone on the same LAN. Use a trusted LAN for the dashboard, which allows connected browsers to add or select recipes. For local access, bind `--host 127.0.0.1`. The page uses embedded HTML, CSS and JS and serves the latest mask-overlay JPEG at up to 10 FPS. It supports up to four simultaneous MJPEG viewers and shows the visual scan rate, recipe progress, Qwen guidance, warnings and recent observations. Enable **中文语音播报** to speak new guidance and warnings on the viewing device. Offline speech depends on the device having a local Chinese voice. Use `--show` for an OpenCV preview when a desktop session is available.

Camera timestamps use elapsed wall-clock time. Video timestamps use frame index divided by video FPS. Cameras and `--web` default to asynchronous inference. The vision loop keeps processing while one VLM request is in flight, and new requests that arrive during that inference are dropped. Video-only CLI runs synchronously by default. Use `--async-vlm` or `--no-async-vlm` to override the default. When a Web demo reaches the end of its input, the latest frame and history remain available until Ctrl+C.

### Extend recipes and ask about the recording

Use the dashboard’s **新增菜谱** form to enter an ID, dish name, comma-separated visual keywords and one step per line. It saves Markdown in `agent/recipes/` and adds the recipe to the picker immediately. IDs accept English letters, digits, underscores and hyphens. Select a recipe and press **开始烹饪** to reset progress for that recipe. For CLI use, pass an ID or a Chinese recipe name to `--recipe`. You can also add a Markdown recipe using the existing files as templates, with sections for `视觉关键词`, `制作步骤` and `注意事项`.

Enter a question such as **55~63秒发生了什么？** under **历史追问**. The backend looks up observations around the requested time span in the active JSONL file. The default camera logs are `vision/runs/csi0_vlm_log.jsonl` and `vision/runs/camera0_vlm_log.jsonl` for index 0. Set `--log-jsonl` to a different path for each demo so time ranges refer to that session. When Qwen is busy, the dashboard asks you to retry after the current request.

```bash
python3 -m agent.history_qa --log vision/runs/demo_vlm_log.jsonl --question '55~63秒发生了什么？'
```

### Optional: Run Unit Tests (No GPU / VLM Server Required)
```bash
python3 -m unittest discover -s tests -v
```
All 32 unit tests run offline with mocked VLM/YOLO backends and pass on Jetson Orin Nano (Python 3.10).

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
