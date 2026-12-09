"""VISOR TensorRT 实例分割 -> 通用手-物交互事件流 -> 可选接入 LangGraph + Qwen 指导。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VISION_DIR.parent
DEFAULT_MODEL = VISION_DIR / "yolo26n_visor_seg.engine"
DEFAULT_OUTPUT_DIR = VISION_DIR / "runs"

# 通用物理交互类别定义（完全不绑定任何具体菜谱，与后续 RAG 彻底解耦）
HAND_CLASSES = {"hand", "hand:left", "hand:right"}
SURFACE_CLASSES = {"board:chopping", "pan", "pot", "plate", "bowl", "sink"}
IGNORED_FIXTURE_CLASSES = {
    "drawer", "cupboard", "fridge", "oven", "hob", "counter", "wall", "floor",
}


@dataclass
class SegObject:
    """单帧检测到的一个实例分割目标。"""
    cls_name: str
    conf: float
    mask: np.ndarray  # 低分辨率二值掩码 uint8 (0 或 1)，如 160x160


@dataclass
class ActiveRelation:
    """正在持续追踪中的跨帧交互关系。"""
    key: tuple[str, str, str]  # (主体, 关系, 客体)
    start_t: float
    last_seen_t: float
    hit_frames: int = 1
    confirmed: bool = False


def extract_frame_relations(
    objects: list[SegObject],
    dilate_px: int = 5,
    min_overlap_px: int = 15,
) -> list[tuple[str, str, str]]:
    """第 2 步：基于像素级 Mask 提取单帧中的通用活跃交互关系。"""
    hands = [o for o in objects if o.cls_name in HAND_CLASSES]
    items = [o for o in objects if o.cls_name not in HAND_CLASSES]

    # 构造椭圆膨胀核：把手的 Mask 稍微往外扩一圈，用来捕捉“紧邻/握持”接触
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)
    )
    relations: set[tuple[str, str, str]] = set()

    # A) 手-物接触（HOI）：只要手没碰到的背景杂物，天然不会产生事件
    for hand in hands:
        hand_dilated = cv2.dilate(hand.mask, kernel, iterations=1)
        for item in items:
            overlap = int(np.count_nonzero(hand_dilated & item.mask))
            if overlap >= min_overlap_px:
                relations.add((hand.cls_name, "接触/操作", item.cls_name))

    # B) 食材/厨具 与 容器/砧板 的空间包含关系（如 tomato 位于 board:chopping）
    surfaces = [o for o in items if o.cls_name in SURFACE_CLASSES]
    others = [
        o for o in items
        if o.cls_name not in SURFACE_CLASSES and o.cls_name not in IGNORED_FIXTURE_CLASSES
    ]
    for obj in others:
        obj_area = int(np.count_nonzero(obj.mask))
        if obj_area == 0:
            continue
        for surf in surfaces:
            surf_area = int(np.count_nonzero(surf.mask))
            # 面积更大的物体不能“位于”面积更小的容器中，且需同时满足像素数与面积占比阈值
            if obj_area > surf_area:
                continue
            overlap = int(np.count_nonzero(obj.mask & surf.mask))
            if overlap >= min_overlap_px and (overlap / obj_area) >= 0.20:
                relations.add((obj.cls_name, "位于/进入", surf.cls_name))

    return sorted(relations)


class TemporalEventAggregator:
    """第 3 步：跨帧时序防抖与事件合并器。"""

    def __init__(self, min_confirm_sec: float = 0.8, max_gap_sec: float = 1.5):
        self.min_confirm_sec = min_confirm_sec  # 至少持续 0.8s 才确认“开始”（防瞬时误检）
        self.max_gap_sec = max_gap_sec          # 允许短暂漏检 1.5s 不断开（防动作碎片化）
        self.active: dict[tuple[str, str, str], ActiveRelation] = {}

    def update(self, t_sec: float, frame_relations: list[tuple[str, str, str]]) -> list[dict]:
        """输入当前帧时间与单帧关系，返回本帧触发的结构化事件列表。"""
        emitted: list[dict] = []
        seen_now = set(frame_relations)

        # 1) 更新本帧出现的关系
        for key in seen_now:
            if key not in self.active:
                self.active[key] = ActiveRelation(key=key, start_t=t_sec, last_seen_t=t_sec)
            else:
                rec = self.active[key]
                rec.last_seen_t = t_sec
                rec.hit_frames += 1
                if not rec.confirmed and (t_sec - rec.start_t) >= self.min_confirm_sec:
                    rec.confirmed = True
                    subj, rel, obj = key
                    text = f"[{self._fmt(rec.start_t)}] 开始: {subj} {rel} {obj}"
                    emitted.append({
                        "type": "start",
                        "start_sec": round(rec.start_t, 2),
                        "end_sec": round(t_sec, 2),
                        "subject": subj,
                        "relation": rel,
                        "object": obj,
                        "text": text,
                    })

        # 2) 检查超时消失的关系，输出“完成持续动作”
        for key in list(self.active.keys()):
            if key in seen_now:
                continue
            rec = self.active[key]
            if (t_sec - rec.last_seen_t) > self.max_gap_sec:
                if rec.confirmed:
                    emitted.append(self._make_end_event(rec))
                del self.active[key]

        return emitted

    def confirmed_relations(self) -> list[tuple[str, str, str]]:
        """返回当前仍在持续且已通过时序确认的活跃交互关系列表。"""
        return sorted(
            rec.key for rec in self.active.values() if rec.confirmed
        )

    def flush(self) -> list[dict]:
        """视频结束时，把尚未收尾的已确认持续动作统一结算输出。"""
        emitted = [self._make_end_event(rec) for rec in self.active.values() if rec.confirmed]
        self.active.clear()
        return emitted

    def _make_end_event(self, rec: ActiveRelation) -> dict:
        subj, rel, obj = rec.key
        duration = max(rec.last_seen_t - rec.start_t, 0.0)
        text = (
            f"[{self._fmt(rec.start_t)} - {self._fmt(rec.last_seen_t)}] "
            f"完成持续动作: {subj} {rel} {obj} (持续{duration:.1f}秒)"
        )
        return {
            "type": "end",
            "start_sec": round(rec.start_t, 2),
            "end_sec": round(rec.last_seen_t, 2),
            "duration_sec": round(duration, 2),
            "subject": subj,
            "relation": rel,
            "object": obj,
            "text": text,
        }

    @staticmethod
    def _fmt(sec: float) -> str:
        m, s = divmod(sec, 60)
        return f"{int(m):02d}:{s:04.1f}"


def parse_seg_objects(result, names: dict[int, str]) -> list[SegObject]:
    """从 Ultralytics 单帧推理结果中取出类别和低分辨率二值 Mask。"""
    if result.boxes is None or result.masks is None or len(result.boxes) == 0:
        return []

    cls_ids = result.boxes.cls.int().cpu().tolist()
    confs = result.boxes.conf.float().cpu().tolist()
    # 直接在模型原生低分辨率 (如 160x160) 上做二值化，避免还原到 1080p 拖慢 Jetson CPU
    masks_np = (result.masks.data.cpu().numpy() > 0.5).astype(np.uint8)

    objects: list[SegObject] = []
    for cls_id, conf, mask in zip(cls_ids, confs, masks_np):
        objects.append(SegObject(cls_name=names[int(cls_id)], conf=float(conf), mask=mask))
    return objects


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VISOR TensorRT 视频 Mask 交互事件提取")
    parser.add_argument("--video", type=Path, required=True, help="输入测试视频路径 (.mp4)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="模型路径 (.engine 或 .pt)")
    parser.add_argument("--conf", type=float, default=0.30, help="检测置信度阈值")
    parser.add_argument("--stride", type=int, default=3, help="每隔 N 帧推理一次（30fps 视频用 3 即 10fps）")
    parser.add_argument("--min-confirm", type=float, default=0.8, help="确认动作开始的最小持续秒数")
    parser.add_argument("--max-gap", type=float, default=1.5, help="允许中间漏检的最大秒数")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理多少帧（0 表示完整视频）")
    parser.add_argument("--save-video", action="store_true", help="保存带 Mask 可视化标注的视频")
    parser.add_argument("--with-qwen", action="store_true", help="实时将事件送入 agent/cooking_graph.py")
    parser.add_argument("--recipe", default="scrambled_eggs", help="传给 cooking_graph.py 的菜谱键名")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    if not args.video.is_file():
        raise FileNotFoundError(f"找不到视频文件: {args.video}")
    if not args.model.is_file():
        raise FileNotFoundError(f"找不到模型文件: {args.model}")

    # 可选加载 LangGraph + Qwen 烹饪状态机
    qwen_app = None
    qwen_state = None
    if args.with_qwen:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from agent.cooking_graph import build_graph, make_initial_state

        qwen_app = build_graph()
        try:
            qwen_state = make_initial_state(args.recipe)
        except ValueError as exc:
            raise SystemExit(f"[ERROR] {exc}") from exc
        print(f"已接入 LangGraph + 本地 Qwen 状态机（菜谱: {args.recipe}）", flush=True)

    print(f"加载模型: {args.model}", flush=True)
    model = YOLO(str(args.model), task="segment")
    names = model.names

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息: {args.video.name} | {width}x{height} | {fps:.1f} FPS | 共 {total_frames} 帧", flush=True)

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = DEFAULT_OUTPUT_DIR / f"{args.video.stem}_events.jsonl"

    writer = None
    vis_path = DEFAULT_OUTPUT_DIR / f"{args.video.stem}_vis.mp4"
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vis_path), fourcc, fps / max(args.stride, 1), (width, height))

    aggregator = TemporalEventAggregator(
        min_confirm_sec=args.min_confirm,
        max_gap_sec=args.max_gap,
    )

    frame_idx = 0
    infer_count = 0
    infer_time_total = 0.0
    event_count = 0

    with jsonl_path.open("w", encoding="utf-8") as log_file:
        def handle_events(events: list[dict]) -> None:
            nonlocal event_count, qwen_state
            for ev in events:
                event_count += 1
                print(f"[EVENT] {ev['text']}", flush=True)
                log_file.write(json.dumps(ev, ensure_ascii=False) + "\n")
                log_file.flush()
                if qwen_app is not None and qwen_state is not None:
                    ts_sec = float(ev.get("end_sec", ev.get("start_sec", 0.0)))
                    qwen_state["timestamp_str"] = TemporalEventAggregator._fmt(ts_sec)
                    qwen_state["latest_event"] = ev["text"]
                    qwen_state = qwen_app.invoke(qwen_state)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            if frame_idx % args.stride == 0:
                t_sec = frame_idx / fps
                t0 = time.perf_counter()
                results = model.predict(
                    frame, imgsz=640, conf=args.conf, device=0, verbose=False
                )
                infer_time_total += time.perf_counter() - t0
                infer_count += 1

                r = results[0]
                objects = parse_seg_objects(r, names)
                relations = extract_frame_relations(objects)
                handle_events(aggregator.update(t_sec, relations))

                if writer is not None:
                    writer.write(r.plot())

            frame_idx += 1

        # 视频结束，结算尚未关闭的持续事件
        handle_events(aggregator.flush())

    cap.release()
    if writer is not None:
        writer.release()

    avg_ms = (infer_time_total / infer_count * 1000.0) if infer_count else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    print("\n===== 处理完成 =====", flush=True)
    print(f"推理帧数: {infer_count} | 平均单帧推理: {avg_ms:.1f} ms ({avg_fps:.1f} FPS)", flush=True)
    print(f"共生成事件: {event_count} 条 | 日志保存至: {jsonl_path}", flush=True)
    if args.save_video:
        print(f"可视化视频保存至: {vis_path}", flush=True)


if __name__ == "__main__":
    main()
