"""Fast-Slow 双系统主程序：YOLO26-seg 分割交互事件驱动 -> LangGraph + Qwen3.5-VL 慢系统看图指导。

支持两种快系统触发模式以便消融对比：
- hoi（默认）：基于 160x160 实例分割 Mask 计算手-物交互（HOI）+ 时序防抖触发；
- jaccard（基线）：仅基于检出类别集合的 Jaccard 相似度变化触发。
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.cooking_graph import RECIPES, build_graph, make_initial_state
from vision.visor_events import (
    HAND_CLASSES,
    TemporalEventAggregator,
    extract_frame_relations,
    parse_seg_objects,
)

DEFAULT_MODEL = PROJECT_ROOT / "vision" / "yolo26n_visor_seg.engine"
MAX_PROMPT_RELATIONS = 8


def encode_keyframe(frame, max_side: int = 512, quality: int = 80) -> str:
    """将关键帧等比缩放到 512px 并编码为 JPEG base64，兼顾清晰度与 Jetson 速度。"""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def fmt_time(sec: float) -> str:
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:04.1f}"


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
    """基线触发器：基于物体类别集合 Jaccard 变化 + 时间间隔门控。"""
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
    new_starts: list[dict],
    ongoing_rels: list[tuple[str, str, str]],
    cur_objs: set[str],
    min_interval: float,
    max_interval: float,
) -> str:
    """HOI 触发器：新确认的像素级交互立即触发；持续操作按 max_interval 定时检查。"""
    dt = t_sec - last_trigger_t
    if dt < min_interval:
        return ""

    if new_starts:
        return "新确认手-物交互"
    if dt >= max_interval and (ongoing_rels or (last_trigger_t >= 0 and bool(cur_objs & HAND_CLASSES))):
        return "持续操作定时检查"
    return ""


def build_hoi_hint(
    cur_objs: set[str],
    new_starts: list[dict],
    ongoing_rels: list[tuple[str, str, str]],
    max_rels: int = MAX_PROMPT_RELATIONS,
) -> str:
    """构造紧凑的 HOI 结构化提示，限制关系条数以保护 4096 上下文预算。"""
    parts = [f"检测到物体: {', '.join(sorted(cur_objs)) or '无'}"]
    if new_starts:
        started_strs = [
            f"{ev['subject']}{ev['relation']}{ev['object']}"
            for ev in new_starts[:max_rels]
        ]
        parts.append(f"新开始的交互: {'; '.join(started_strs)}")
    if ongoing_rels:
        ongoing_strs = [format_relation(r) for r in ongoing_rels[:max_rels]]
        parts.append(f"持续中的交互: {'; '.join(ongoing_strs)}")
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast-Slow 双系统多模态烹饪引导")
    parser.add_argument("--video", type=Path, required=True, help="测试视频路径")
    parser.add_argument("--recipe", choices=list(RECIPES.keys()), default="scrambled_eggs", help="选择测试菜谱")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"加载快系统视觉引擎: {args.model} | 触发模式: {args.trigger}", flush=True)
    yolo = YOLO(str(args.model), task="segment")
    names = yolo.names

    print(f"初始化慢系统 LangGraph 状态机（菜谱: {args.recipe}）", flush=True)
    graph = build_graph()
    state = make_initial_state(args.recipe)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"开始处理视频: {args.video.name} | {fps:.1f} FPS | 共 {total_frames} 帧\n", flush=True)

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
    vlm_calls = 0
    vlm_failures = 0
    vlm_time = 0.0

    last_trigger_t = -999.0
    last_objs: set[str] = set()
    # 缓存尚未触发 VLM 的新确认 HOI 事件（受 min_interval 节流时不丢失，触发后清空）
    pending_starts: list[dict] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % args.stride == 0:
            t_sec = frame_idx / fps
            t0 = time.perf_counter()
            res = yolo.predict(frame, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
            yolo_time += time.perf_counter() - t0
            yolo_frames += 1

            cur_objs: set[str] = set()
            if res.boxes is not None and len(res.boxes) > 0:
                for cid in res.boxes.cls.int().cpu().tolist():
                    cur_objs.add(names[int(cid)])

            if args.trigger == "hoi" and aggregator is not None:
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

                reason = should_trigger_hoi(
                    t_sec, last_trigger_t, pending_starts, ongoing_rels, cur_objs,
                    args.min_interval, args.max_interval,
                )
                hint = build_hoi_hint(cur_objs, pending_starts, ongoing_rels) if reason else ""
            else:
                reason = should_trigger_jaccard(
                    t_sec, last_trigger_t, cur_objs, last_objs,
                    args.min_interval, args.max_interval,
                )
                hint = f"YOLO检测到物体: {', '.join(sorted(cur_objs))}" if reason else ""

            if reason:
                ts = fmt_time(t_sec)
                print(f"[{ts}] 触发看图 ({reason}) | {hint}", flush=True)

                state["timestamp_str"] = ts
                state["latest_event"] = hint
                state["image_b64"] = encode_keyframe(frame)

                tv0 = time.perf_counter()
                state = graph.invoke(state)
                dt_vlm = time.perf_counter() - tv0
                if state.get("last_call_ok", True):
                    vlm_time += dt_vlm
                    vlm_calls += 1
                    print(f"  [Qwen-VL {dt_vlm:.2f}s | {state['status']}] 观察: {state['observation']}", flush=True)
                else:
                    vlm_failures += 1

                last_trigger_t = t_sec
                last_objs = cur_objs
                pending_starts.clear()

                if state["status"] == "all_done":
                    print("\n菜品已完成，提前结束引导！", flush=True)
                    break

        frame_idx += 1

    cap.release()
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


if __name__ == "__main__":
    main()
