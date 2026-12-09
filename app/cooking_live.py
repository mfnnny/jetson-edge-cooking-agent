from __future__ import annotations

import argparse
import base64
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.cooking_graph import build_graph, resolve_recipe
from app.web_server import SharedDashboardState, start_web_server
from vision.visor_events import (
    DEFAULT_OUTPUT_DIR,
    HAND_CLASSES,
    TemporalEventAggregator,
    extract_frame_relations,
    parse_seg_objects,
)

DEFAULT_MODEL = PROJECT_ROOT / "vision" / "yolo26n_visor_seg.engine"
MAX_PROMPT_RELATIONS = 8
REFERENCE_INTERVAL = 0.4
PREVIEW_COLORS = ((105, 210, 166), (72, 174, 244), (225, 166, 94), (198, 123, 224))


def resize_frame(frame, max_side: int):
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return frame
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def encode_keyframe(frame, max_side: int = 512, quality: int = 80) -> str:
    frame = resize_frame(frame, max_side)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def fmt_time(sec: float) -> str:
    minutes, tenths = divmod(round(sec * 10), 600)
    return f"{minutes:02d}:{tenths // 10:02d}.{tenths % 10}"


def build_pair_collage(prev_frame, prev_ts, cur_frame, cur_ts, max_width=448):
    if prev_frame is None or prev_ts is None or max_width < 2:
        return resize_frame(cur_frame, max_width)

    def panel(frame):
        height, width = frame.shape[:2]
        limit = max_width // 2
        if width <= limit:
            return frame
        return cv2.resize(frame, (limit, max(1, height * limit // width)), interpolation=cv2.INTER_AREA)

    before, now = panel(prev_frame), panel(cur_frame)
    height = max(before.shape[0], now.shape[0])
    left_width = before.shape[1]
    collage = np.zeros((height, left_width + now.shape[1], 3), dtype=cur_frame.dtype)
    for image, timestamp, label, x in ((before, prev_ts, "BEFORE", 0), (now, cur_ts, "NOW", left_width)):
        collage[:image.shape[0], x:x + image.shape[1]] = image
        pane = collage[:, x:x + image.shape[1]]
        caption = f"{label} [{fmt_time(timestamp)}]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, _), _ = cv2.getTextSize(caption, font, 1, 1)
        scale = min(0.48, max(0.01, (image.shape[1] - 8) / text_width))
        (text_width, text_height), baseline = cv2.getTextSize(caption, font, scale, 1)
        cv2.rectangle(pane, (0, 0), (text_width + 8, text_height + baseline + 6), (14, 17, 14), -1)
        cv2.putText(pane, caption, (4, text_height + 3), font, scale, (245, 250, 240), 1, cv2.LINE_AA)
    return collage


def build_csi_pipeline(sensor_id: int, width: int = 1280, height: int = 720, fps: int = 30) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"format=(string)NV12, framerate=(fraction){fps}/1 ! "
        "nvvidconv ! video/x-raw, format=(string)BGRx ! videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink drop=1 max-buffers=1 sync=false"
    )


def render_preview(frame, objects):
    preview = resize_frame(frame, 640)
    if not objects:
        return preview
    mask_h, mask_w = objects[0].mask.shape
    palette = np.zeros((mask_h, mask_w, 3), dtype=np.uint8)
    coverage = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for obj in objects:
        pixels = obj.mask != 0
        color_index = sum(map(ord, obj.cls_name)) % len(PREVIEW_COLORS)
        palette[pixels] = PREVIEW_COLORS[color_index]
        coverage[pixels] = 255

    height, width = preview.shape[:2]
    scale = min(mask_w / width, mask_h / height)
    inner_w, inner_h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (mask_w - inner_w) // 2, (mask_h - inner_h) // 2
    area = np.s_[y:y + inner_h, x:x + inner_w]
    paint = cv2.resize(palette[area], (width, height), interpolation=cv2.INTER_NEAREST)
    cover = cv2.resize(coverage[area], (width, height), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(preview, 0.64, paint, 0.36, 0)
    return cv2.copyTo(blended, cover, preview.copy())


@dataclass(frozen=True)
class VLMRequest:
    generation: int
    timestamp_sec: float
    reason: str
    hint: str
    image_b64: str
    session_id: str = ""
    recipe_id: str = ""
    retry_count: int = 0


MAX_RETRY_AGE_SEC = 15.0
MAX_VLM_RETRIES = 1


def run_vlm_request(graph, shared: SharedDashboardState, state: dict, request: VLMRequest) -> None:
    timestamp = fmt_time(request.timestamp_sec)
    result = record = None
    try:
        prefix = "重试看图" if request.retry_count > 0 else "触发看图"
        print(f"[{timestamp}] {prefix} ({request.reason}) | {request.hint}", flush=True)
        state.update(timestamp_str=timestamp, latest_event=request.hint, image_b64=request.image_b64)
        started = time.perf_counter()
        result = graph.invoke(state)
        if result.get("last_call_ok", True):
            record = {
                "session_id": request.session_id,
                "recipe_id": request.recipe_id,
                "timestamp_sec": request.timestamp_sec,
                "timestamp_str": timestamp,
                "trigger_reason": request.reason,
                "hoi_hint": request.hint,
                "observation": result["observation"],
                "status": result["status"],
                "current_step": result["current_step"],
                "message": result["message"],
                "latency_sec": time.perf_counter() - started,
            }
    except Exception as exc:
        result = None
        print(f"  [WARN] VLM 推理失败: {exc}", flush=True)
    finally:
        accepted = shared.finish_vlm(
            request.generation,
            result,
            record,
            failed_request=None if record is not None else request,
            max_retries=MAX_VLM_RETRIES,
        )
    if record is not None and accepted:
        print(f"  [Qwen-VL {record['latency_sec']:.2f}s | {record['status']}] 观察: {record['observation']}", flush=True)


class AsyncVLMWorker:

    def __init__(self, graph, shared: SharedDashboardState):
        self.graph = graph
        self.shared = shared
        self._ready = threading.Condition()
        self._job = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="cooking-vlm", daemon=True)
        self._thread.start()

    def submit(self, request: VLMRequest) -> bool:
        with self._ready:
            if self._closed:
                return False
            state = self.shared.begin_vlm(request.generation)
            if state is None:
                return False
            self._job = (state, request)
            self._ready.notify()
            return True

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._job is not None or self._closed)
                if self._job is None:
                    return
                state, request = self._job
                self._job = None
            run_vlm_request(self.graph, self.shared, state, request)
            del state, request

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._thread.join()


def format_relation(rel: tuple[str, str, str]) -> str:
    subj, verb, obj = rel
    return f"{subj}{verb}{obj}"


def should_trigger_jaccard(
    t_sec: float,
    last_trigger_t: float,
    cur_objs: set[str],
    last_objs: set[str],
    min_interval: float,
    max_interval: float,
) -> str:
    if not cur_objs:
        return ""
    dt = t_sec - last_trigger_t
    if dt < min_interval:
        return ""

    union = cur_objs | last_objs
    jaccard = len(cur_objs & last_objs) / len(union) if union else 1.0
    has_hand = bool(cur_objs & HAND_CLASSES)

    if last_trigger_t < 0:
        return "首次检测到厨房目标"
    if jaccard < 0.5 and (has_hand or len(cur_objs) >= 2):
        return "场景目标组合变化"
    if dt >= max_interval and (has_hand or len(cur_objs) >= 1):
        return "定时进度检查"
    return ""


def should_trigger_hoi(
    t_sec: float,
    last_trigger_t: float,
    new_starts: list[dict] | deque[dict],
    ongoing_rels: list[tuple[str, str, str]],
    cur_objs: set[str],
    min_interval: float,
    max_interval: float,
    *,
    pending_ends: list[dict] | deque[dict] | None = None,
) -> str:
    dt = t_sec - last_trigger_t
    if dt < min_interval:
        return ""

    if pending_ends:
        return "交互动作结束"
    if new_starts:
        return "新确认手-物交互"
    if dt >= max_interval and (ongoing_rels or cur_objs):
        return "持续操作定时检查"
    return ""


def build_hoi_hint(
    cur_objs: set[str],
    new_starts: list[dict] | deque[dict],
    ongoing_rels: list[tuple[str, str, str]],
    max_rels: int = MAX_PROMPT_RELATIONS,
    *,
    pending_ends: list[dict] | deque[dict] | None = None,
) -> str:
    parts = [f"检测到物体: {', '.join(sorted(cur_objs)) or '无'}"]
    if new_starts:
        started_strs = [
            f"{ev['subject']}{ev['relation']}{ev['object']}"
            for ev in islice(new_starts, max_rels)
        ]
        parts.append(f"新开始的交互: {'; '.join(started_strs)}")
    if ongoing_rels:
        ongoing_strs = [format_relation(r) for r in ongoing_rels[:max_rels]]
        parts.append(f"持续中的交互: {'; '.join(ongoing_strs)}")
    if pending_ends:
        ended_strs = [
            f"{ev['subject']}{ev['relation']}{ev['object']} (持续{ev['duration_sec']:.1f}秒)"
            for ev in islice(pending_ends, max_rels)
        ]
        parts.append(f"刚结束的交互: {'; '.join(ended_strs)}")
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast-Slow 双系统多模态烹饪引导")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="离线视频路径")
    source.add_argument("--csi", type=int, nargs="?", const=0, metavar="SENSOR_ID", help="Jetson CSI 摄像头（默认 ID 0）")
    source.add_argument("--camera", type=int, nargs="?", const=0, metavar="INDEX", help="USB 摄像头（默认索引 0）")
    parser.add_argument("--recipe", default="scrambled_eggs", help="菜谱 ID 或中文菜名查询")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="YOLO TensorRT 引擎路径")
    parser.add_argument(
        "--trigger",
        choices=("hoi", "jaccard"),
        default="hoi",
        help="快系统触发方式: hoi(分割Mask交互事件,默认) 或 jaccard(类别集合基线)",
    )
    parser.add_argument("--stride", type=int, default=6, help="快系统抽帧步长（30fps/6=5fps扫描）")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO 检测阈值")
    parser.add_argument("--min-interval", type=float, default=4.0, help="两次唤醒 Qwen-VL 的最小间隔(秒)")
    parser.add_argument("--max-interval", type=float, default=10.0, help="持续操作或活跃目标的最大心跳间隔(秒)")
    parser.add_argument("--min-confirm", type=float, default=0.8, help="HOI 模式确认交互的最小持续秒数")
    parser.add_argument("--max-gap", type=float, default=1.5, help="HOI 模式允许短暂漏检的最大秒数")
    parser.add_argument("--keyframe-size", type=int, default=384, help="VLM 关键帧最长边（像素，默认 384）")
    parser.add_argument("--log-jsonl", type=Path, help="观测日志路径（默认 vision/runs/<输入源>_vlm_log.jsonl）")
    parser.add_argument("--pair-collage", action=argparse.BooleanOptionalAction, default=True, help="使用前后双帧对比图")
    parser.add_argument("--async-vlm", action=argparse.BooleanOptionalAction, default=None, help="启用异步 VLM，实时摄像头/Web 默认开启")
    parser.add_argument("--show", action="store_true", help="显示本机 OpenCV 预览，按 Q 或 Esc 停止采集")
    parser.add_argument("--web", action="store_true", help="启动局域网 Web 控制台")
    parser.add_argument("--host", default="0.0.0.0", help="Web 绑定地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="Web 端口（默认 8000，0 为自动分配）")
    args = parser.parse_args()
    if args.keyframe_size < 1:
        parser.error("--keyframe-size 必须为正整数")
    if args.stride < 1:
        parser.error("--stride 必须为正整数")
    if any(index is not None and index < 0 for index in (args.csi, args.camera)):
        parser.error("摄像头索引必须为非负整数")
    if not 0 <= args.port <= 65535:
        parser.error("--port 必须在 0 至 65535 之间")
    if args.async_vlm is None:
        args.async_vlm = args.video is None or args.web
    if args.log_jsonl is None:
        if args.video is not None:
            source_name = args.video.stem
        elif args.csi is not None:
            source_name = f"csi{args.csi}"
        else:
            source_name = f"camera{args.camera}"
        args.log_jsonl = DEFAULT_OUTPUT_DIR / f"{source_name}_vlm_log.jsonl"
    return args


def open_capture(args):
    if args.video is not None:
        name = args.video.name
        capture = cv2.VideoCapture(str(args.video))
    elif args.csi is not None:
        name = f"CSI {args.csi}"
        capture = cv2.VideoCapture(build_csi_pipeline(args.csi), cv2.CAP_GSTREAMER)
    else:
        name = f"USB {args.camera}"
        capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        hint = "，请检查 Argus 摄像头和 OpenCV 的 GStreamer 支持" if args.csi is not None else ""
        raise SystemExit(f"无法打开输入源 {name}{hint}")
    if args.camera is not None:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture, name


def closest_reference(history, t_sec: float):
    eligible = ((ts, frame) for ts, frame in history if 1.0 <= t_sec - ts <= 4.0)
    return min(eligible, key=lambda item: abs((t_sec - item[0]) - 2.0), default=(None, None))


def run_capture(args, cap, name, yolo, graph, shared, worker) -> tuple[int, float, float, int]:
    names = yolo.names
    live_input = args.video is None
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    if live_input:
        print(f"开始处理摄像头: {name}\n", flush=True)
    else:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"开始处理视频: {name} | {fps:.1f} FPS | 共 {total_frames} 帧\n", flush=True)

    aggregator = (
        TemporalEventAggregator(min_confirm_sec=args.min_confirm, max_gap_sec=args.max_gap)
        if args.trigger == "hoi"
        else None
    )

    frame_idx = 0
    yolo_frames = 0
    yolo_time = 0.0
    hoi_time = 0.0
    confirmed_events = 0
    generation = shared.progress()[0]
    last_trigger_t = -999.0
    last_objs: set[str] = set()
    event_limit = 16 if worker is not None else None
    pending_starts = deque(maxlen=event_limit)
    pending_ends = deque(maxlen=event_limit)
    references = deque(maxlen=10)
    start_wall = time.monotonic()
    last_preview = float("-inf")
    last_scan = None
    scan_fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            if live_input:
                print(f"摄像头 {name} 已停止提供画面。", flush=True)
            break
        now = time.monotonic()
        t_sec = now - start_wall if live_input else frame_idx / fps
        if not live_input and (args.web or args.show):
            delay = start_wall + t_sec - now
            if delay > 0:
                time.sleep(delay)

        current_generation, status, busy = shared.progress()
        if current_generation != generation:
            generation = current_generation
            last_trigger_t = -999.0
            last_objs.clear()
            pending_starts.clear()
            pending_ends.clear()
            references.clear()
            if aggregator is not None:
                aggregator.active.clear()
        if status == "all_done" and not (args.web or live_input):
            print("\n菜品已完成，提前结束引导！", flush=True)
            break

        if args.pair_collage and (not references or t_sec - references[-1][0] >= REFERENCE_INTERVAL):
            reference = resize_frame(frame, max(1, args.keyframe_size // 2))
            references.append((t_sec, reference.copy() if reference is frame else reference))

        if frame_idx % args.stride == 0:
            scan_start = time.monotonic()
            if last_scan is not None and scan_start > last_scan:
                measured_fps = 1 / (scan_start - last_scan)
                scan_fps = scan_fps * 0.8 + measured_fps * 0.2 if scan_fps else measured_fps
            last_scan = scan_start
            t0 = time.perf_counter()
            res = yolo.predict(frame, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
            yolo_time += time.perf_counter() - t0
            yolo_frames += 1

            cur_objs: set[str] = set()
            if res.boxes is not None and len(res.boxes) > 0:
                for cid in res.boxes.cls.int().cpu().tolist():
                    cur_objs.add(names[int(cid)])

            web_frame_due = args.web and scan_start - last_preview >= 0.1
            seg_objs = []
            if aggregator is not None:
                th0 = time.perf_counter()
                seg_objs = parse_seg_objects(res, names)
                frame_rels = extract_frame_relations(seg_objs)
                emitted = aggregator.update(t_sec, frame_rels)
                ongoing_rels = aggregator.confirmed_relations()
                hoi_time += time.perf_counter() - th0

                new_starts = [ev for ev in emitted if ev["type"] == "start"]
                if new_starts:
                    confirmed_events += len(new_starts)
                    pending_starts.extend(new_starts)
                pending_ends.extend(ev for ev in emitted if ev["type"] == "end")

                reason = should_trigger_hoi(
                    t_sec, last_trigger_t, pending_starts, ongoing_rels, cur_objs,
                    args.min_interval, args.max_interval, pending_ends=pending_ends,
                )
                hint = build_hoi_hint(
                    cur_objs, pending_starts, ongoing_rels, pending_ends=pending_ends,
                ) if reason else ""
            else:
                reason = should_trigger_jaccard(
                    t_sec, last_trigger_t, cur_objs, last_objs,
                    args.min_interval, args.max_interval,
                )
                hint = f"YOLO检测到物体: {', '.join(sorted(cur_objs))}" if reason else ""
                if web_frame_due or args.show:
                    seg_objs = parse_seg_objects(res, names)

            if web_frame_due or args.show:
                preview = render_preview(frame, seg_objs)
                if web_frame_due:
                    encoded, buffer = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if encoded:
                        shared.update_frame(buffer.tobytes(), scan_fps)
                        last_preview = scan_start
                if args.show:
                    cv2.imshow("Cooking live", preview)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            if not busy and status != "all_done":
                retry_req = shared.pop_retry_request(generation, t_sec, MAX_RETRY_AGE_SEC)
                if retry_req is not None:
                    if worker is not None:
                        worker.submit(retry_req)
                    else:
                        state = shared.begin_vlm(generation)
                        if state is not None:
                            run_vlm_request(graph, shared, state, retry_req)
                        del state
                    del retry_req
                    if worker is None and not (args.web or live_input) and shared.progress()[1] == "all_done":
                        print("\n菜品已完成，提前结束引导！", flush=True)
                        break
                elif reason:
                    prev_ts, prev_frame = closest_reference(references, t_sec)
                    image = frame
                    if prev_frame is not None:
                        current = resize_frame(frame, max(1, args.keyframe_size // 2))
                        image = build_pair_collage(prev_frame, prev_ts, current, t_sec, args.keyframe_size)
                    session_id, recipe_id = shared.session_info()
                    request = VLMRequest(
                        generation,
                        t_sec,
                        reason,
                        hint,
                        encode_keyframe(image, args.keyframe_size),
                        session_id=session_id,
                        recipe_id=recipe_id,
                    )
                    if worker is not None:
                        submitted = worker.submit(request)
                    else:
                        state = shared.begin_vlm(generation)
                        submitted = state is not None
                        if submitted:
                            run_vlm_request(graph, shared, state, request)
                        del state
                    del request
                    if submitted:
                        last_trigger_t = t_sec
                        last_objs = cur_objs
                        pending_starts.clear()
                        pending_ends.clear()
                    if worker is None and not (args.web or live_input) and shared.progress()[1] == "all_done":
                        print("\n菜品已完成，提前结束引导！", flush=True)
                        break

        frame_idx += 1

    return yolo_frames, yolo_time, hoi_time, confirmed_events


def print_stats(args, metrics, shared) -> None:
    yolo_frames, yolo_time, hoi_time, confirmed_events = metrics
    vlm_calls, vlm_failures, vlm_time = shared.vlm_stats()
    avg_yolo_ms = (yolo_time / yolo_frames * 1000.0) if yolo_frames else 0.0
    avg_hoi_ms = (hoi_time / yolo_frames * 1000.0) if yolo_frames else 0.0
    avg_vlm_s = (vlm_time / vlm_calls) if vlm_calls else 0.0
    total_vlm_attempts = vlm_calls + vlm_failures
    print(f"\n===== Fast-Slow 双系统实测统计 (trigger={args.trigger}) =====", flush=True)
    print(f"快系统 YOLO 扫描帧数: {yolo_frames} | 平均单帧: {avg_yolo_ms:.1f} ms", flush=True)
    if args.trigger == "hoi":
        print(f"Mask HOI 交互计算均值: {avg_hoi_ms:.2f} ms/帧 | 确认交互事件: {confirmed_events} 次", flush=True)
    print(
        f"慢系统 Qwen-VL 成功唤醒: {vlm_calls} 次 | 失败降级: {vlm_failures} 次 "
        f"(过滤掉 {(1 - total_vlm_attempts / max(yolo_frames, 1)) * 100:.1f}% 采样帧) | 成功均值: {avg_vlm_s:.2f} s/次",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    try:
        recipe = resolve_recipe(args.recipe)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"命中菜谱: {recipe['title']}（共 {recipe['steps_count']} 步）", flush=True)

    from ultralytics import YOLO

    args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(f"加载快系统视觉引擎: {args.model} | 触发模式: {args.trigger}", flush=True)
    yolo = YOLO(str(args.model), task="segment")
    print("初始化慢系统 LangGraph 状态机", flush=True)
    graph = build_graph()
    shared = SharedDashboardState(recipe, args.log_jsonl)
    cap, name = open_capture(args)
    server = worker = None
    try:
        if args.web:
            server = start_web_server(shared, args.host, args.port)
            print(f"Web 控制台: http://{args.host}:{server.server_port}", flush=True)
        if args.async_vlm:
            worker = AsyncVLMWorker(graph, shared)
        try:
            metrics = run_capture(args, cap, name, yolo, graph, shared, worker)
        finally:
            shared.mark_source_finished()
            cap.release()
            cap = None
            if args.show:
                cv2.destroyAllWindows()
        if worker is not None:
            worker.close()
        print_stats(args, metrics, shared)
        if server is not None:
            print("输入已结束，控制台仍可查询历史记录。按 Ctrl+C 退出。", flush=True)
            while not server.stopping.wait(0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if server is not None:
            server.close()
        if worker is not None:
            worker.close()


if __name__ == "__main__":
    main()
