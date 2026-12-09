import base64
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from agent.cooking_graph import make_initial_state, resolve_recipe
from app import cooking_live as live
from app import web_server as web
from vision.visor_events import SegObject


class FrameAndSourceTests(unittest.TestCase):
    def test_pair_collage_dimensions_order_labels_and_fallback(self):
        before = np.full((270, 480, 3), 50, dtype=np.uint8)
        now = np.full_like(before, 170)
        with patch.object(live.cv2, "putText", wraps=cv2.putText) as labels:
            collage = live.build_pair_collage(before, 59.4, now, 61.4)
        self.assertEqual(collage.shape, (126, 448, 3))
        self.assertEqual([call.args[1] for call in labels.call_args_list], ["BEFORE [00:59.4]", "NOW [01:01.4]"])
        np.testing.assert_array_equal(collage[-1, :224], 50)
        np.testing.assert_array_equal(collage[-1, 224:], 170)
        np.testing.assert_array_equal(before, 50)
        np.testing.assert_array_equal(now, 170)
        single = live.build_pair_collage(None, None, now, 61.4)
        self.assertEqual(single.shape, (252, 448, 3))
        np.testing.assert_array_equal(single, 170)

    def test_reference_prefers_nearest_two_seconds_and_excludes_outliers(self):
        history = [(5.9, "old"), (7.8, "farther"), (8.1, "closest"), (9.1, "recent")]
        self.assertEqual(live.closest_reference(history, 10), (8.1, "closest"))
        self.assertEqual(live.closest_reference([history[0], history[-1]], 10), (None, None))
        self.assertEqual(live.closest_reference([(6, "boundary")], 10), (6, "boundary"))
        self.assertEqual(live.closest_reference([(9, "boundary")], 10), (9, "boundary"))

    def test_csi_pipeline_and_backend(self):
        pipeline = live.build_csi_pipeline(1, 1920, 1080, 25)
        for field in ("nvarguscamerasrc sensor-id=1", "video/x-raw(memory:NVMM)", "width=(int)1920",
                      "height=(int)1080", "framerate=(fraction)25/1", "nvvidconv", "format=(string)BGR",
                      "appsink drop=1 max-buffers=1 sync=false"):
            self.assertIn(field, pipeline)
        with patch.object(live.cv2, "VideoCapture") as capture:
            live.open_capture(self.parse("--csi", "1"))
        capture.assert_called_once_with(live.build_csi_pipeline(1), cv2.CAP_GSTREAMER)

    def test_cli_source_and_scheduling_defaults(self):
        video = self.parse("--video", "test.mp4")
        self.assertFalse(video.async_vlm)
        self.assertTrue(video.pair_collage)
        self.assertTrue(self.parse("--video", "test.mp4", "--web").async_vlm)
        self.assertEqual(self.parse("--camera").camera, 0)
        self.assertTrue(self.parse("--camera", "1").async_vlm)
        self.assertTrue(self.parse("--csi").async_vlm)
        self.assertFalse(self.parse("--csi", "--no-async-vlm").async_vlm)
        self.assertFalse(self.parse("--video", "test.mp4", "--no-pair-collage").pair_collage)
        with patch("sys.stderr", new=io.StringIO()):
            for options in ((), ("--video", "test.mp4", "--camera")):
                with self.subTest(options=options), self.assertRaises(SystemExit) as error:
                    self.parse(*options)
                self.assertEqual(error.exception.code, 2)

    def test_segmentation_preview_crops_letterbox_without_mutating_frame(self):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        mask = np.zeros((160, 160), dtype=np.uint8)
        mask[35:80, :80] = 1
        preview = live.render_preview(frame, [SegObject("egg", 0.9, mask)])
        self.assertTrue(np.all(preview[:90, :160] > 0))
        self.assertFalse(np.any(preview[90:]))
        self.assertFalse(np.any(preview[:, 160:]))
        self.assertFalse(np.any(frame))

    def test_capture_uses_wall_time_for_camera_and_media_time_for_video(self):
        recipe = resolve_recipe()
        for source in (("--camera",), ("--video", "clip.mp4")):
            with self.subTest(source=source):
                args = self.parse(*source, "--no-async-vlm", "--stride", "1", "--trigger", "jaccard",
                                  "--min-interval", "0", "--max-interval", "2")
                frame = np.zeros((120, 240, 3), dtype=np.uint8)
                capture = Mock()
                capture.get.return_value = 0.5  # 视频每帧 2 秒
                capture.read.side_effect = [(True, frame), (True, frame), (False, None)]
                result = Mock(boxes=MagicMock())
                result.boxes.__len__.return_value = 1
                result.boxes.cls.int.return_value.cpu.return_value.tolist.return_value = [0]
                yolo = Mock(names={0: "egg"})
                yolo.predict.return_value = [result]
                graph = Mock()
                requests = []

                def invoke(state):
                    requests.append(state.copy())
                    return state.copy()

                graph.invoke.side_effect = invoke
                shared = web.SharedDashboardState(recipe)
                # 每次 read 后及视觉扫描开始时各读一次时钟。
                with patch.object(live.time, "monotonic", side_effect=[100, 100.25, 100.25, 102.5, 102.5]), redirect_stdout(io.StringIO()):
                    live.run_capture(args, capture, "mock", yolo, graph, shared, None)
                expected = ["00:00.2", "00:02.5"] if args.video is None else ["00:00.0", "00:02.0"]
                self.assertEqual([state["timestamp_str"] for state in requests], expected)
                images = [cv2.imdecode(np.frombuffer(base64.b64decode(state["image_b64"]), np.uint8), cv2.IMREAD_COLOR)
                          for state in requests]
                self.assertEqual([image.shape for image in images], [(120, 240, 3), (96, 384, 3)])

    @staticmethod
    def parse(*options):
        with patch.object(sys, "argv", ["cooking_live", *options]):
            return live.parse_args()


class AsyncWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "session.jsonl"
        self.state = web.SharedDashboardState(resolve_recipe(), self.path)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.graph = Mock()
        self.graph.invoke.side_effect = self.invoke
        self.worker = live.AsyncVLMWorker(self.graph, self.state)
        self.addCleanup(self.worker.close)
        self.addCleanup(self.release.set)

    def invoke(self, state):
        self.entered.set()
        if not self.release.wait(3):
            raise RuntimeError("未收到测试放行信号")
        return {**state, "observation": "正在打蛋", "current_step": 2, "completed_steps": ["第1步已完成"],
                "event_history": ["[00:02.0] 正在打蛋"], "last_guidance": "打散鸡蛋", "status": "step_completed",
                "message": "打散鸡蛋"}

    def request(self, timestamp):
        return live.VLMRequest(self.state.progress()[0], timestamp, "持续操作定时检查", "egg, bowl", "mock image")

    def wait_idle(self):
        deadline = time.monotonic() + 3
        while self.state.snapshot()["vlm_busy"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.state.snapshot()["vlm_busy"])

    def test_accepts_when_idle_drops_when_busy_and_logs_results(self):
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.worker.submit(self.request(2)))
            self.assertTrue(self.entered.wait(3))
            self.assertTrue(self.state.snapshot()["vlm_busy"])
            self.assertFalse(self.worker.submit(self.request(3)))
            self.release.set()
            self.wait_idle()
            self.assertTrue(self.worker.submit(self.request(4)))
            self.worker.close()
        self.assertFalse(self.worker.submit(self.request(5)))
        self.assertEqual(self.graph.invoke.call_count, 2)
        records = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([record["timestamp_sec"] for record in records], [2, 4])
        state = self.state.snapshot()
        self.assertEqual((state["vlm_calls"], state["current_step"], state["history"]), (2, 2, ["[00:02.0] 正在打蛋"]))
        self.assertEqual(state["last_guidance"], "打散鸡蛋")

    def test_switch_recipe_while_busy_discards_stale_result(self):
        old = self.request(2)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.worker.submit(old))
            self.assertTrue(self.entered.wait(3))
            self.state.select_recipe(resolve_recipe("tomato_egg"))
            self.assertFalse(self.worker.submit(self.request(3)))
            self.release.set()
            self.wait_idle()
            self.assertFalse(self.worker.submit(old))
        state = self.state.snapshot()
        self.assertEqual((state["recipe_id"], state["current_step"], state["history"]), ("tomato_egg", 1, []))
        self.assertEqual(state["vlm_calls"], 0)
        self.assertFalse(self.path.exists())

    def test_invoke_exception_releases_worker_for_next_request(self):
        self.graph.invoke.side_effect = [RuntimeError("mock failure"), make_initial_state()]
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.worker.submit(self.request(2)))
            self.wait_idle()
            self.assertEqual(self.state.vlm_stats()[:2], (0, 1))
            self.assertTrue(self.worker.submit(self.request(4)))
            self.worker.close()
        self.assertEqual(self.state.vlm_stats()[:2], (1, 1))

    def test_video_scan_continues_while_graph_is_blocked(self):
        args = FrameAndSourceTests.parse("--video", "clip.mp4", "--async-vlm", "--stride", "1", "--trigger", "jaccard",
                                         "--min-interval", "0", "--max-interval", "0")
        frame = np.zeros((120, 240, 3), dtype=np.uint8)
        capture = Mock()
        capture.get.return_value = 1
        yolo = Mock(names={0: "egg"})
        boxes = MagicMock()
        boxes.__len__.return_value = 1
        boxes.cls.int.return_value.cpu.return_value.tolist.return_value = [0]
        yolo.predict.return_value = [Mock(boxes=boxes)]
        frames = iter([(True, frame)] * 3 + [(False, None)])

        def read():
            if capture.read.call_count == 2:
                self.assertTrue(self.entered.wait(3))
            return next(frames)

        capture.read.side_effect = read
        with redirect_stdout(io.StringIO()):
            live.run_capture(args, capture, "mock", yolo, self.graph, self.state, self.worker)
            self.assertTrue(self.state.snapshot()["vlm_busy"])
            self.assertEqual(yolo.predict.call_count, 3)
            self.release.set()
            self.worker.close()
        self.graph.invoke.assert_called_once()


class DashboardHTTPTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "recipes"
        self.log_path = Path(tmp.name) / "cooking.jsonl"
        web.recipe_store.add_recipe("first", "第一道菜", ["洗菜", "装盘"], recipes_dir=self.directory)
        recipe = web.recipe_store.load_recipes(self.directory)["first"]
        self.state = web.SharedDashboardState(recipe, self.log_path)
        self.selected = Mock()
        server = web.start_web_server(self.state, "127.0.0.1", 0, recipes_dir=self.directory, on_recipe_select=self.selected)
        self.addCleanup(server.close)
        self.base_url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, data=None):
        payload = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
        request = Request(self.base_url + path, data=payload, headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=4)
        except HTTPError as error:
            response = error
        with response:
            body = response.read().decode("utf-8")
            if response.headers.get_content_type() == "application/json":
                body = json.loads(body)
            return response.code, body

    def test_index_state_and_recipe_list(self):
        status, html = self.request("/")
        self.assertEqual(status, 200)
        for text in ("厨房实时控制台", "/stream.mjpg", "window.speechSynthesis", "观察时间轴", "历史追问"):
            self.assertIn(text, html)
        self.assertNotIn("<script src=", html)
        status, state = self.request("/api/state")
        self.assertEqual(status, 200)
        fields = {"recipe_id", "recipe_title", "steps", "current_step", "completed_steps", "status", "message",
                  "last_guidance", "observation", "history", "vlm_busy", "fps", "vlm_calls"}
        self.assertTrue(fields <= state.keys())
        self.assertEqual((state["recipe_title"], state["steps"], state["current_step"]), ("第一道菜", ["洗菜", "装盘"], 1))
        self.assertEqual(self.request("/api/recipes"), (200, [{"id": "first", "title": "第一道菜", "steps_count": 2}]))

    def test_add_recipe_valid_duplicate_and_malformed(self):
        valid = {"recipe_id": "second", "title": "第二道菜", "keywords": ["tomato", "pan"], "steps": ["切菜", "翻炒"]}
        self.assertEqual(self.request("/api/recipe/add", valid)[0], 201)
        self.assertIn("tomato, pan", (self.directory / "second.md").read_text(encoding="utf-8"))
        self.assertEqual(self.request("/api/recipe/add", valid)[0], 409)
        self.assertEqual(self.request("/api/recipe/add", {**valid, "recipe_id": "SECOND"})[0], 409)
        self.assertEqual([recipe["id"] for recipe in self.request("/api/recipes")[1]], ["first", "second"])
        for recipe in ([], {**valid, "recipe_id": "../escape"}, {**valid, "recipe_id": "bad", "steps": [1]},
                       {**valid, "recipe_id": "bad", "steps": []}, {**valid, "recipe_id": "bad", "title": ""}):
            with self.subTest(recipe=recipe):
                self.assertEqual(self.request("/api/recipe/add", recipe)[0], 400)

    def test_select_resets_progress_and_calls_callback(self):
        generation = self.state.progress()[0]
        result = self.state.begin_vlm(generation)
        result.update(current_step=2, completed_steps=["第1步已完成"], observation="洗菜", event_history=["洗菜"])
        self.state.finish_vlm(generation, result, None)
        web.recipe_store.add_recipe("second", "第二道菜", ["切菜"], recipes_dir=self.directory)
        status, state = self.request("/api/recipe/select", {"recipe_id": "second"})
        self.assertEqual(status, 200)
        self.assertEqual((state["recipe_id"], state["steps"], state["current_step"]), ("second", ["切菜"], 1))
        self.assertEqual((state["observation"], state["history"], state["completed_steps"]), ("", [], []))
        self.selected.assert_called_once_with("second")
        self.assertEqual(self.request("/api/recipe/select", {"recipe_id": "missing"})[0], 404)

    def test_qa_with_and_without_log(self):
        question = "55~63秒发生了什么？"
        with patch.object(web.history_qa, "answer_history_question") as answer:
            status, result = self.request("/api/qa", {"question": question})
            self.assertEqual(status, 200)
            self.assertIn("暂无观测日志", result["answer"])
            self.assertEqual(result["time_range"], [55, 63])
            answer.assert_not_called()
            self.log_path.write_text('{"timestamp_sec": 55}\n', encoding="utf-8")
            answer.return_value = {"answer": "55 秒开始翻炒。", "time_range": [55, 63], "evidence": []}
            self.assertEqual(self.request("/api/qa", {"question": question}), (200, answer.return_value))
            answer.assert_called_once_with(self.log_path, question)
        self.assertEqual(self.request("/api/qa", {"question": " "})[0], 400)

    def test_mjpeg_serves_latest_jpeg_as_multipart(self):
        _, encoded = cv2.imencode(".jpg", np.zeros((12, 16, 3), dtype=np.uint8))
        jpeg = encoded.tobytes()
        self.state.update_frame(b"old", 4)
        self.state.update_frame(jpeg, 5)
        with urlopen(self.base_url + "/stream.mjpg", timeout=4) as response:
            self.assertEqual(response.headers.get("Content-Type"), "multipart/x-mixed-replace; boundary=frame")
            self.assertEqual(response.readline(), b"--frame\r\n")
            self.assertEqual(response.readline(), b"Content-Type: image/jpeg\r\n")
            self.assertEqual(response.readline(), f"Content-Length: {len(jpeg)}\r\n".encode())
            self.assertEqual(response.readline(), b"\r\n")
            self.assertEqual(response.read(len(jpeg)), jpeg)
        self.assertEqual(self.request("/api/state")[1]["fps"], 5)


if __name__ == "__main__":
    unittest.main()
