import base64
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from agent import cooking_graph as graph
from app import cooking_live as live
from vision.visor_events import SegObject, extract_frame_relations


class Milestone1Tests(unittest.TestCase):
    def test_fixtures_excluded_only_from_containment(self):
        mask = np.ones((8, 8), dtype=np.uint8)
        for fixture in ("drawer", "cupboard", "fridge", "oven", "hob", "counter", "wall", "floor"):
            with self.subTest(fixture=fixture):
                objects = [SegObject(name, 1.0, mask) for name in ("hand:left", fixture, "bowl", "egg")]
                relations = extract_frame_relations(objects)
                self.assertEqual([r for r in relations if r[1] == "位于/进入"], [("egg", "位于/进入", "bowl")])
                self.assertIn(("hand:left", "接触/操作", fixture), relations)

    def test_hoi_cold_start_heartbeat(self):
        for objects in ({"hand:left"}, {"egg"}):
            self.assertEqual(live.should_trigger_hoi(0, -999, [], [], objects, 4, 10), "持续操作定时检查")
        self.assertEqual(live.should_trigger_hoi(0, -999, [], [], set(), 4, 10), "")
        self.assertEqual(live.should_trigger_hoi(9, 0, [], [], {"hand:left"}, 4, 10), "")
        self.assertEqual(live.should_trigger_hoi(10, 0, [], [("egg", "位于/进入", "bowl")], set(), 4, 10),
                         "持续操作定时检查")

    def test_deterministic_step_transitions(self):
        cases = [
            (1, "step_completed", 2, "step_completed"),
            (1, "all_done", 2, "step_completed"),
            (4, "step_completed", 4, "all_done"),
            (4, "all_done", 4, "all_done"),
            (2, "in_progress", 2, "in_progress"),
            (2, "warning", 2, "warning"),
            (2, "unknown", 2, "ignore"),
        ]
        for current, status, expected_step, expected_status in cases:
            with self.subTest(current=current, status=status):
                state = graph.make_initial_state()
                state["current_step"] = current
                with patch.object(graph, "call_local_qwen", return_value={"status": status, "next_step": 99}):
                    result = graph.analyze_event(state)
                self.assertEqual((result["current_step"], result["status"]), (expected_step, expected_status))

    def run_video(self, classes_by_frame, replies, cli_args):
        # 每帧一秒，用真实二值掩码走 HOI 提取与时序聚合，只替换视频、检测器和 VLM。
        capture = MagicMock()
        capture.get.side_effect = lambda prop: 1 if prop == cv2.CAP_PROP_FPS else len(classes_by_frame)
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        capture.read.side_effect = [(True, frame)] * len(classes_by_frame) + [(False, None)]
        names = ["hand:left", "bowl", "egg"]
        predictions = []
        for classes in classes_by_frame:
            result = MagicMock()
            result.boxes.__len__.return_value = len(classes)
            result.boxes.cls.int.return_value.cpu.return_value.tolist.return_value = [names.index(c) for c in classes]
            result.boxes.conf.float.return_value.cpu.return_value.tolist.return_value = [1.0] * len(classes)
            result.masks.data.cpu.return_value.numpy.return_value = np.ones((len(classes), 8, 8), dtype=np.uint8)
            predictions.append([result])
        detector = MagicMock()
        detector.names = dict(enumerate(names))
        detector.predict.side_effect = predictions
        backend = MagicMock()
        backend.YOLO.return_value = detector
        received = []

        def invoke(state):
            received.append(state.copy())
            return {**state, **graph.analyze_event(state)}

        with (
            patch.dict(sys.modules, {"ultralytics": backend}),
            patch.object(live.cv2, "VideoCapture", return_value=capture),
            patch.object(live, "build_graph") as build_graph,
            patch.object(graph, "call_local_qwen", side_effect=replies),
            patch.object(sys, "argv", ["live", "--video", "clip.mp4", "--stride", "1", "--min-interval", "3",
                                       *cli_args]),
            redirect_stdout(io.StringIO()),
        ):
            build_graph.return_value.invoke.side_effect = invoke
            live.main()
        capture.release.assert_called_once()
        return received

    def test_hoi_end_survives_throttle_and_is_consumed_once(self):
        frames = [["hand:left"]] + [["hand:left", "bowl"]] * 3 + [[]] * 6
        reply = {"status": "in_progress", "observation": "手拿着碗", "message": ""}
        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "DEFAULT_OUTPUT_DIR", Path(tmp)):
            received = self.run_video(frames, [reply, reply, reply], [])
            lines = (Path(tmp) / "clip_vlm_log.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual([r["timestamp_sec"] for r in records], [0, 3, 6])
        self.assertEqual([r["trigger_reason"] for r in records], ["持续操作定时检查", "新确认手-物交互", "交互动作结束"])
        end = records[-1]
        self.assertEqual(set(end), {"timestamp_sec", "timestamp_str", "trigger_reason", "hoi_hint",
                                    "observation", "status", "current_step", "message", "latency_sec"})
        self.assertIn("刚结束的交互: hand:left接触/操作bowl (持续2.0秒)", end["hoi_hint"])
        self.assertEqual(end["hoi_hint"], received[-1]["latest_event"])
        self.assertEqual((end["timestamp_str"], end["observation"], end["current_step"]), ("00:06.0", "手拿着碗", 1))
        self.assertGreaterEqual(end["latency_sec"], 0)
        data = np.frombuffer(base64.b64decode(received[0]["image_b64"]), dtype=np.uint8)
        self.assertEqual(cv2.imdecode(data, cv2.IMREAD_COLOR).shape[:2], (192, 384))

    def test_jaccard_baseline_and_success_only_logging(self):
        frames = [["hand:left"]] * 3 + [["egg", "bowl"]] * 11
        replies = [{"status": "in_progress"}, {"_error": True, "status": "ignore"},
                   {"status": "step_completed", "message": "打散鸡蛋"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "custom.jsonl"
            received = self.run_video(frames, replies, ["--trigger", "jaccard", "--log-jsonl", str(path),
                                                         "--keyframe-size", "128"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([s["timestamp_str"] for s in received], ["00:00.0", "00:03.0", "00:13.0"])
        self.assertEqual([r["trigger_reason"] for r in records], ["首次检测到厨房目标", "定时进度检查"])
        self.assertEqual([r["timestamp_sec"] for r in records], [0, 13])
        self.assertEqual((records[-1]["current_step"], records[-1]["message"]), (2, "打散鸡蛋"))
        data = np.frombuffer(base64.b64decode(received[0]["image_b64"]), dtype=np.uint8)
        self.assertEqual(cv2.imdecode(data, cv2.IMREAD_COLOR).shape[:2], (64, 128))
