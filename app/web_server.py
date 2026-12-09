from __future__ import annotations

import json
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from agent import history_qa, recipe_store
from agent.cooking_graph import initial_state_for_recipe


class SharedDashboardState:
    def __init__(self, recipe: dict | None = None, log_path: Path | None = None):
        self.log_path = log_path
        self._changed = threading.Condition()
        self._generation = 0
        self._session_id = uuid.uuid4().hex[:12]
        self._recipe_id = ""
        self._steps = []
        self._state = {}
        self._guidance_status = ""
        self._guidance_revision = 0
        self._busy = False
        self._retry_request = None
        self._fps = 0.0
        self._vlm_calls = self._vlm_failures = 0
        self._vlm_time = 0.0
        self._jpeg = None
        self._frame_number = 0
        self._frame_time = None
        self._source_finished = False
        if recipe is not None:
            self.select_recipe(recipe)

    def select_recipe(self, recipe: dict) -> None:
        with self._changed:
            self._generation += 1
            self._session_id = uuid.uuid4().hex[:12]
            self._recipe_id = recipe["id"]
            self._steps = recipe_store.recipe_steps(recipe["content"])
            self._state = initial_state_for_recipe(recipe)
            self._guidance_status = ""
            self._retry_request = None

    def session_info(self) -> tuple[str, str]:
        with self._changed:
            return self._session_id, self._recipe_id

    def pop_retry_request(self, generation: int, current_t_sec: float, max_age_sec: float = 15.0):
        with self._changed:
            req = self._retry_request
            if req is None:
                return None
            if req.generation != generation or (current_t_sec - req.timestamp_sec) > max_age_sec:
                self._retry_request = None
                return None
            self._retry_request = None
            return req

    def progress(self) -> tuple[int, str, bool]:
        with self._changed:
            return self._generation, self._state.get("status", "in_progress"), self._busy

    def begin_vlm(self, generation: int) -> dict | None:
        with self._changed:
            if self._busy or generation != self._generation or self._state.get("status") == "all_done":
                return None
            self._busy = True
            return deepcopy(self._state)

    def finish_vlm(
        self,
        generation: int,
        result: dict | None,
        record: dict | None,
        failed_request=None,
        max_retries: int = 1,
    ) -> bool:
        try:
            with self._changed:
                if generation != self._generation:
                    self._retry_request = None
                    return False
                if record is not None:
                    self._vlm_calls += 1
                    self._vlm_time += record["latency_sec"]
                    self._retry_request = None
                    record.setdefault("session_id", self._session_id)
                    record.setdefault("recipe_id", self._recipe_id)
                else:
                    self._vlm_failures += 1
                    if failed_request is not None and failed_request.retry_count < max_retries:
                        self._retry_request = replace(
                            failed_request,
                            retry_count=failed_request.retry_count + 1,
                        )
                    else:
                        self._retry_request = None
                if result is not None:
                    if result.get("last_guidance") != self._state.get("last_guidance"):
                        self._guidance_status = result["status"]
                        self._guidance_revision += 1
                    result["image_b64"] = ""
                    self._state = result
            if record is not None and self.log_path is not None:
                try:
                    with self.log_path.open("a", encoding="utf-8") as log_file:
                        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                except OSError as exc:
                    print(f"  [WARN] 写入观测日志失败: {exc}", flush=True)
            return True
        finally:
            with self._changed:
                self._busy = False

    def vlm_stats(self) -> tuple[int, int, float]:
        with self._changed:
            return self._vlm_calls, self._vlm_failures, self._vlm_time

    def answer_question(self, question: str) -> dict | None:
        log_path = self.log_path
        if log_path is None or not log_path.is_file():
            return self._no_history(question)
        with self._changed:
            if self._busy:
                return None
            self._busy = True
            session_id = self._session_id
        try:
            return history_qa.answer_history_question(log_path, question, session_id=session_id)
        except FileNotFoundError:
            return self._no_history(question)
        finally:
            with self._changed:
                self._busy = False

    @staticmethod
    def _no_history(question: str) -> dict:
        return {
            "answer": "暂无观测日志，收到第一条视觉观察后即可追问。",
            "time_range": list(history_qa.parse_time_range(question)),
            "evidence": [],
        }

    def update_frame(self, jpeg: bytes, fps: float) -> None:
        with self._changed:
            self._jpeg = jpeg
            self._fps = fps
            self._frame_number += 1
            self._frame_time = time.monotonic()
            self._changed.notify_all()

    def next_frame(self, after: int, stopping: threading.Event) -> tuple[int, bytes | None]:
        with self._changed:
            self._changed.wait_for(lambda: self._frame_number != after or stopping.is_set(), timeout=2)
            return self._frame_number, self._jpeg

    def mark_source_finished(self) -> None:
        with self._changed:
            self._source_finished = True
            self._fps = 0.0

    def wake_streams(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def snapshot(self) -> dict:
        with self._changed:
            return {
                "session_id": self._session_id,
                "recipe_id": self._recipe_id,
                "recipe_title": self._state.get("recipe_title", ""),
                "steps": self._steps.copy(),
                "current_step": self._state.get("current_step", 1),
                "completed_steps": self._state.get("completed_steps", []).copy(),
                "status": self._state.get("status", "in_progress"),
                "message": self._state.get("message", ""),
                "last_guidance": self._state.get("last_guidance", ""),
                "observation": self._state.get("observation", ""),
                "history": self._state.get("event_history", []).copy(),
                "vlm_busy": self._busy,
                "fps": self._fps,
                "vlm_calls": self._vlm_calls,
                "guidance_status": self._guidance_status,
                "guidance_revision": self._guidance_revision,
                "recipe_generation": self._generation,
                "frame_age_sec": None if self._frame_time is None else time.monotonic() - self._frame_time,
                "source_finished": self._source_finished,
            }


def _recipe_summary(recipe: dict) -> dict:
    return {"id": recipe["id"], "title": recipe["title"], "steps_count": recipe["steps_count"]}


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address, shared, recipes_dir, on_recipe_select):
        self.shared = shared
        self.recipes_dir = recipes_dir
        self.on_recipe_select = on_recipe_select
        self.recipes_lock = threading.Lock()
        self.request_slots = threading.BoundedSemaphore(12)
        self.stream_slots = threading.BoundedSemaphore(4)
        self.stopping = threading.Event()
        super().__init__(address, DashboardHandler)

    def process_request(self, request, client_address):
        if not self.request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.request_slots.release()

    def close(self) -> None:
        self.stopping.set()
        self.shared.wake_streams()
        self.shutdown()
        self.server_close()
        self.thread.join()


class DashboardHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, format, *args):
        pass

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("请提交 application/json。")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 16_384:
            raise ValueError("请求正文必须在 16 KB 以内。")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求正文必须为 JSON 对象。")
        return data

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send(200, "text/html; charset=utf-8", DASHBOARD_HTML)
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/api/state":
            self._json(200, self.server.shared.snapshot())
        elif path == "/api/recipes":
            with self.server.recipes_lock:
                recipes = recipe_store.load_recipes(self.server.recipes_dir)
            self._json(200, [_recipe_summary(recipe) for recipe in recipes.values()])
        else:
            self._json(404, {"error": "找不到此页面。"})

    def _stream(self):
        server = self.server
        if not server.stream_slots.acquire(blocking=False):
            self._json(503, {"error": "视频连接数已满。"})
            return
        try:
            number, jpeg = server.shared.next_frame(0, server.stopping)
            if jpeg is None or server.stopping.is_set():
                self._json(503, {"error": "正在等待画面。"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while not server.stopping.is_set():
                self.wfile.write(f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                number, jpeg = server.shared.next_frame(number, server.stopping)
        finally:
            server.stream_slots.release()

    def do_POST(self):
        path = urlsplit(self.path).path
        handlers = {
            "/api/recipe/add": self._add_recipe,
            "/api/recipe/select": self._select_recipe,
            "/api/qa": self._answer_question,
        }
        if path not in handlers:
            self._json(404, {"error": "找不到此接口。"})
            return
        try:
            status, data = handlers[path](self._read_json())
        except ValueError as exc:
            status, data = 400, {"error": str(exc)}
        except FileExistsError:
            status, data = 409, {"error": "此菜谱 ID 已存在。"}
        except OSError:
            status, data = 500, {"error": "暂时无法访问菜谱或日志文件。"}
        self._json(status, data)

    def _add_recipe(self, data: dict) -> tuple[int, dict]:
        recipe_id = self._text(data, "recipe_id", 64)
        title = self._text(data, "title", 100)
        steps = self._text_list(data, "steps", 32)
        keywords = self._text_list(data, "keywords", 64, optional=True)
        if not steps:
            raise ValueError("至少填写一个步骤。")
        with self.server.recipes_lock:
            recipes = recipe_store.load_recipes(self.server.recipes_dir)
            if any(recipe_id.casefold() == existing.casefold() for existing in recipes):
                raise FileExistsError(recipe_id)
            recipe_store.add_recipe(recipe_id, title, steps, keywords=keywords, recipes_dir=self.server.recipes_dir)
        return 201, {"id": recipe_id, "title": title, "steps_count": len(steps)}

    def _select_recipe(self, data: dict) -> tuple[int, dict]:
        recipe_id = self._text(data, "recipe_id", 64)
        with self.server.recipes_lock:
            recipe = recipe_store.load_recipes(self.server.recipes_dir).get(recipe_id)
            if recipe is None:
                return 404, {"error": "找不到该菜谱。"}
            self.server.shared.select_recipe(recipe)
            if self.server.on_recipe_select is not None:
                self.server.on_recipe_select(recipe_id)
        return 200, self.server.shared.snapshot()

    def _answer_question(self, data: dict) -> tuple[int, dict]:
        result = self.server.shared.answer_question(self._text(data, "question", 1000))
        if result is None:
            return 503, {"error": "Qwen 正在处理请求，请稍后重试。"}
        return 200, result

    @staticmethod
    def _text(data: dict, key: str, limit: int) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
            raise ValueError(f"{key} 必须为 1 至 {limit} 个字符。")
        value.encode("utf-8")
        return value.strip()

    @staticmethod
    def _text_list(data: dict, key: str, limit: int, *, optional: bool = False) -> list[str]:
        values = data.get(key, [] if optional else None)
        if not isinstance(values, list) or len(values) > limit:
            raise ValueError(f"{key} 必须为最多 {limit} 项的列表。")
        result = []
        for value in values:
            if not isinstance(value, str) or not 0 < len(value.strip()) <= 300 or len(value.strip().splitlines()) != 1:
                raise ValueError(f"{key} 的每一项须为 1 至 300 个字符的单行文字。")
            value.encode("utf-8")
            result.append(value.strip())
        return result


def start_web_server(
    shared: SharedDashboardState,
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    recipes_dir: Path | None = None,
    on_recipe_select=None,
) -> DashboardServer:
    server = DashboardServer((host, port), shared, recipes_dir, on_recipe_select)
    server.thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, name="kitchen-web", daemon=True)
    server.thread.start()
    return server


DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>厨房实时控制台</title>
<style>
  :root { color-scheme: dark; --bg: #131613; --panel: #1b201b; --line: #353d34; --text: #edf1e8;
          --muted: #afb9a9; --accent: #d8f49c; --warn: #ffcf86; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.65 system-ui, "PingFang SC", "Microsoft YaHei", sans-serif; }
  main { max-width: 1440px; margin: auto; padding: clamp(16px, 3.5vw, 48px); }
  header, .bar, .inline { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
  header { border-bottom: 1px solid var(--line); padding-bottom: 18px; margin-bottom: 22px; }
  h1, h2, p, figure { margin: 0; }
  h1 { font-size: clamp(1.5rem, 3vw, 2.1rem); letter-spacing: .04em; }
  h2 { font-size: 1rem; font-weight: 700; }
  .metrics, .muted, small { color: var(--muted); }
  .metrics { display: flex; gap: 1rem; font-variant-numeric: tabular-nums; }
  .metrics b { color: var(--text); }
  .layout, .controls { display: grid; gap: 16px; align-items: start; }
  aside { display: grid; gap: 16px; min-width: 0; }
  .card { min-width: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 16px; }
  .feed { padding: 0; overflow: hidden; }
  figcaption, .feed p { padding: 12px 16px; }
  .viewport { display: grid; place-items: center; aspect-ratio: 16/9; background: #0d100e; }
  .viewport img { width: 100%; height: 100%; object-fit: contain; }
  .signal { color: var(--muted); font-size: .85rem; }
  .signal::before { content: ''; display: inline-block; width: .5em; height: .5em; border-radius: 50%;
                    background: currentColor; margin-right: .55em; vertical-align: .12em; }
  .signal[data-live='true'] { color: var(--accent); }
  .recipe-title { font-size: 1.2rem; margin: 8px 0; }
  .progress { display: flex; gap: 4px; margin: 12px 0; }
  .progress span { height: 5px; flex: 1; border-radius: 3px; background: var(--line); }
  .progress .done, .progress .active { background: var(--accent); }
  .progress .active { opacity: .5; }
  ol { margin: 0; padding-left: 1.6rem; overflow-wrap: anywhere; }
  li { padding: .3rem .4rem; }
  #steps li { color: var(--muted); }
  #steps li.done::marker { content: '✓  '; color: var(--accent); }
  #steps li.active { color: var(--accent); background: #283124; border-radius: 5px; }
  .guidance { border-left: 3px solid var(--accent); }
  .guidance[data-warning='true'] { border-left-color: var(--warn); }
  .guidance[data-warning='true'] h2 { color: var(--warn); }
  .guidance p, output { display: block; margin-top: 8px; overflow-wrap: anywhere; white-space: pre-wrap; }
  .voice { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: .85rem; }
  input[type='checkbox'] { accent-color: var(--accent); }
  #history { margin-top: 8px; max-height: 12rem; overflow: auto; font-variant-numeric: tabular-nums; }
  .controls { margin-top: 16px; }
  form { display: grid; gap: 9px; margin-top: 10px; }
  label { display: grid; gap: 4px; }
  input, select, textarea, button { font: inherit; }
  input:not([type='checkbox']), select, textarea { width: 100%; min-width: 0; padding: 7px 9px; background: var(--bg);
    color: var(--text); border: 1px solid var(--line); border-radius: 6px; }
  textarea { resize: vertical; }
  button { justify-self: start; padding: 6px 14px; border: 0; border-radius: 6px; background: var(--accent);
           color: #172013; font-weight: 650; cursor: pointer; }
  button:disabled { opacity: .55; cursor: wait; }
  :focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
  output[data-error='true'] { color: var(--warn); }
  @media (min-width: 850px) {
    .layout { grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); }
    .controls { grid-template-columns: 1fr 1.35fr 1.25fr; }
  }
</style>
</head>
<body>
<main>
  <header>
    <h1>厨房实时控制台</h1>
    <div class="metrics"><span>视觉 <b id="fps">—</b> FPS</span><span>Qwen <b id="busy">等待连接</b></span><span>成功推理 <b id="calls">0</b></span></div>
  </header>
  <div class="layout">
    <figure class="card feed">
      <figcaption class="bar"><h2>实时分割画面</h2><span class="signal" id="connection" role="status">连接中</span></figcaption>
      <div class="viewport"><img id="stream" src="/stream.mjpg" alt="带分割掩码的厨房画面"></div>
      <p class="muted" id="observation">等待视觉观察</p>
    </figure>
    <aside aria-label="烹饪进度">
      <section class="card">
        <div class="bar"><h2>当前菜谱</h2><small id="step-count"></small></div>
        <p class="recipe-title" id="recipe-title">等待菜谱</p>
        <div id="progress" class="progress" aria-hidden="true"></div>
        <ol id="steps"></ol>
      </section>
      <section class="card guidance" id="guidance-card">
        <div class="bar"><h2 id="guidance-title">Qwen 指导</h2><label class="voice" for="voice"><input type="checkbox" id="voice">中文语音播报</label></div>
        <p id="guidance" role="status">等待指导</p>
      </section>
      <section class="card"><h2>观察时间轴</h2><ol id="history" reversed></ol><p id="no-history" class="muted">暂无观察</p></section>
    </aside>
  </div>
  <div class="controls">
    <section class="card">
      <h2>切换菜谱</h2>
      <form id="select-form">
        <label>已有菜谱<select id="recipe-list" name="recipe_id" required></select></label>
        <button>开始烹饪</button><output></output>
      </form>
    </section>
    <section class="card">
      <h2>新增菜谱</h2>
      <form id="add-form">
        <label>ID<input name="recipe_id" placeholder="tofu_salad" maxlength="64" pattern="[A-Za-z0-9_\\-]+" required></label>
        <label>菜名<input name="title" maxlength="100" required></label>
        <label>视觉关键词<input name="keywords" placeholder="tofu, bowl"></label>
        <label>制作步骤<textarea name="steps" rows="3" placeholder="每行一个步骤" required></textarea></label>
        <button>保存菜谱</button><output></output>
      </form>
    </section>
    <section class="card">
      <h2>历史追问</h2>
      <form id="qa-form">
        <label>问题<input name="question" placeholder="55~63秒发生了什么？" maxlength="1000" required></label>
        <button>询问 Qwen</button><output></output>
      </form>
    </section>
  </div>
</main>
<script>
  const byId = id => document.getElementById(id);
  function put(id, value) {
    const element = byId(id);
    if (element.textContent !== value) element.textContent = value;
  }
  const stream = byId('stream');
  const voice = byId('voice');
  const synthesis = window.speechSynthesis;
  voice.disabled = !synthesis;
  let streamError = false;
  stream.addEventListener('error', () => {
    streamError = true;
    setTimeout(() => { stream.src = '/stream.mjpg?t=' + Date.now(); }, 1600);
  });
  stream.addEventListener('load', () => { streamError = false; });

  let lastState;
  let activeRecipe = '';
  let progressKey = '';
  let historyKey = '';
  let spokenRevision = -1;
  function speakGuidance(state) {
    if (!voice.checked || !state?.last_guidance || spokenRevision === state.guidance_revision) return;
    spokenRevision = state.guidance_revision;
    synthesis.cancel();
    const speech = new SpeechSynthesisUtterance(state.last_guidance);
    speech.lang = 'zh-CN';
    const localVoice = synthesis.getVoices().find(candidate => candidate.localService && /^zh[-_]/i.test(candidate.lang));
    if (localVoice) speech.voice = localVoice;
    synthesis.speak(speech);
  }
  voice.addEventListener('change', () => {
    if (voice.checked) { spokenRevision = -1; speakGuidance(lastState); }
    else synthesis.cancel();
  });

  function render(state) {
    if (lastState && state.recipe_generation < lastState.recipe_generation) return;
    if (lastState && state.recipe_generation !== lastState.recipe_generation && synthesis) synthesis.cancel();
    lastState = state;
    if (activeRecipe !== state.recipe_id) {
      activeRecipe = state.recipe_id;
      byId('recipe-list').value = activeRecipe;
    }
    const live = !streamError && state.frame_age_sec !== null && state.frame_age_sec < 3 && !state.source_finished;
    byId('connection').dataset.live = String(live);
    put('connection', state.source_finished ? '输入已结束' : live ? '直播中' : '等待视频');
    put('fps', state.fps.toFixed(1));
    put('busy', state.vlm_busy ? '处理中' : '空闲');
    put('calls', String(state.vlm_calls));
    put('observation', state.observation || '等待视觉观察');
    put('recipe-title', state.recipe_title || '等待菜谱');
    const completed = state.completed_steps.length;
    put('step-count', state.steps.length ? `已完成 ${completed} / ${state.steps.length}` : '');
    const progress = JSON.stringify([state.recipe_generation, state.current_step, completed]);
    if (progressKey !== progress) {
      progressKey = progress;
      const segments = [];
      const items = state.steps.map((step, i) => {
        const item = document.createElement('li');
        const segment = document.createElement('span');
        item.textContent = step;
        if (i < completed) item.className = segment.className = 'done';
        else if (i + 1 === state.current_step) {
          item.className = segment.className = 'active';
          item.setAttribute('aria-current', 'step');
        }
        segments.push(segment);
        return item;
      });
      byId('steps').replaceChildren(...items);
      byId('progress').replaceChildren(...segments);
    }
    const warning = state.guidance_status === 'warning';
    byId('guidance-card').dataset.warning = String(warning);
    put('guidance-title', warning ? 'Qwen 警告' : 'Qwen 指导');
    put('guidance', state.last_guidance || state.message || '等待指导');
    speakGuidance(state);
    const history = JSON.stringify(state.history);
    if (historyKey !== history) {
      historyKey = history;
      byId('no-history').hidden = state.history.length !== 0;
      byId('history').replaceChildren(...state.history.slice().reverse().map(observation => {
        const item = document.createElement('li');
        item.textContent = observation;
        return item;
      }));
    }
  }

  async function request(path, data) {
    const options = data === undefined ? {} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    };
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `请求失败 (${response.status})`);
    return result;
  }
  async function refreshRecipes(selected) {
    const list = byId('recipe-list');
    const recipes = await request('/api/recipes');
    list.replaceChildren(...recipes.map(recipe => new Option(recipe.title, recipe.id)));
    if (selected || activeRecipe) list.value = selected || activeRecipe;
  }
  async function poll() {
    try { render(await request('/api/state')); }
    catch (_) {
      byId('connection').dataset.live = 'false';
      put('connection', '连接中断，正在重试');
    } finally { setTimeout(poll, 800); }
  }
  function bindForm(id, submit) {
    const form = byId(id);
    const button = form.querySelector('button');
    const output = form.querySelector('output');
    form.addEventListener('submit', async event => {
      event.preventDefault();
      button.disabled = true;
      output.dataset.error = 'false';
      output.textContent = '处理中…';
      try { output.textContent = await submit(new FormData(form)); }
      catch (error) { output.dataset.error = 'true'; output.textContent = error.message; }
      finally { button.disabled = false; }
    });
  }
  bindForm('select-form', async data => {
    render(await request('/api/recipe/select', Object.fromEntries(data)));
    return '已切换菜谱，进度已重置。';
  });
  bindForm('add-form', async data => {
    const recipe = Object.fromEntries(data);
    recipe.keywords = recipe.keywords.split(/[,，]/).map(value => value.trim()).filter(Boolean);
    recipe.steps = recipe.steps.split(/\\r?\\n/).map(value => value.trim()).filter(Boolean);
    const created = await request('/api/recipe/add', recipe);
    byId('add-form').reset();
    await refreshRecipes(created.id);
    return '菜谱已保存，可在下拉列表开始烹饪。';
  });
  bindForm('qa-form', async data => {
    const result = await request('/api/qa', Object.fromEntries(data));
    return result.answer;
  });
  refreshRecipes().catch(error => { byId('select-form').querySelector('output').textContent = error.message; });
  poll();
</script>
</body>
</html>
""".encode("utf-8")
