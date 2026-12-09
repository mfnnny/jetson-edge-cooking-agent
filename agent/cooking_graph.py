"""LangGraph 多模态烹饪状态机：支持纯文本事件，也支持 YOLO 关键帧 + Qwen-VL 看图。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal, TypedDict
from urllib.error import URLError
from urllib.request import Request, urlopen

from agent.recipe_store import load_recipes, retrieve_recipes

QWEN_URL = "http://127.0.0.1:8080/v1/chat/completions"
MAX_HISTORY = 12
VALID_STATUSES = {"in_progress", "step_completed", "warning", "all_done", "ignore"}

# 保留旧的 ID 到菜谱文本映射。初始化会重新扫描磁盘。
RECIPES = {recipe_id: recipe["content"] for recipe_id, recipe in load_recipes().items()}

SYSTEM_PROMPT = """你是部署在厨房里的多模态烹饪引导助手。
你会收到菜谱、当前步骤号、已完成步骤、历史观察记忆和当前时间戳。视觉提示包含 YOLO 分割检出的物体，可附带手-物交互（HOI）提示（含新开始、持续中、刚结束的交互）及当前厨房画面。
当输入为左右双帧对比图（BEFORE / NOW）时，请结合前后变化判断动作是进行中还是已完成，避免过早宣布完成。
请严格只输出一个 JSON 对象，不要输出任何多余文字，字段如下：
{
  "observation": "用25字以内的一句话客观描述画面中正在发生什么（若画面是片头文字/无关画面则写'无关画面'）",
  "status": "in_progress" | "step_completed" | "warning" | "all_done" | "ignore",
  "message": "如果要提醒用户，用30字以内的中文给出下一步指导、纠错或完成祝贺；否则留空字符串"
}
判断规则：
- 若画面是字幕、片头、黑屏或明显与做菜无关 -> status 填 "ignore"，message 填 ""。
- 若画面显示正在进行当前步骤，尚未结束 -> status 填 "in_progress"，message 填 ""。
- 若画面明确表明当前步骤已完成，或已开始下一步的操作 -> 若还有下一步，填 "step_completed" 并给出下一步指导；若已是最后一步完成装盘，填 "all_done" 并祝贺出锅。
- 若明显漏步或拿错工具 -> status 填 "warning"，保持原步骤号并简短纠错。
"""


class CookingState(TypedDict):
    recipe: str
    recipe_title: str
    recipe_steps_count: int
    current_step: int
    completed_steps: list[str]
    event_history: list[str]
    timestamp_str: str
    latest_event: str          # 纯文本事件或 YOLO 物体提示
    image_b64: str             # 可选：关键帧 JPEG base64（阅后即焚，不存历史）
    observation: str           # Qwen-VL 本轮压缩出的客观事实描述
    status: str
    message: str
    last_guidance: str
    last_call_ok: bool


def call_local_qwen(user_text: str, image_b64: str = "") -> dict:
    """调用本地 llama-server（自动兼容纯文本模式与多模态看图模式）。"""
    if image_b64:
        user_content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = user_text

    payload = {
        "model": "qwen-local",
        "max_tokens": 256,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    req = Request(
        QWEN_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError(f"expected JSON object, got {type(parsed).__name__}")
        return parsed
    except (URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        print(f"  [WARN] local VLM call failed ({exc}); degrading to ignore", flush=True)
        return {"_error": True, "status": "ignore", "observation": "", "message": ""}


def _count_recipe_steps(recipe_text: str) -> int:
    steps = re.findall(r"^\s*\d+\.", recipe_text, flags=re.MULTILINE)
    return max(len(steps), 1)


def analyze_event(state: CookingState) -> dict:
    """节点1（多模态大脑分析站）：看图 + 结合历史文本记忆推理当前进度。"""
    prompt = (
        f"{state['recipe']}\n"
        f"当前步骤号：第 {state['current_step']} 步\n"
        f"已完成步骤：{state['completed_steps']}\n"
        f"历史观察记忆：{state['event_history']}\n"
        f"当前时间：{state['timestamp_str']}\n"
        f"视觉快系统提示：{state['latest_event']}\n"
    )
    result = call_local_qwen(prompt, image_b64=state.get("image_b64", ""))
    call_ok = not bool(result.get("_error", False))

    cur_step = state["current_step"]
    max_steps = state.get("recipe_steps_count") or _count_recipe_steps(state["recipe"])

    raw_status = str(result.get("status", "in_progress")).strip()
    status = raw_status if raw_status in VALID_STATUSES else "ignore"

    # 步骤推进完全由确定性状态机依据 status 决定，不采信模型输出的 next_step
    if status == "step_completed":
        if cur_step >= max_steps:
            # 最后一步完成时自动升格为 all_done，避免永远卡在最后一步
            status = "all_done"
            next_step = max_steps
        else:
            next_step = cur_step + 1
    elif status == "all_done":
        if cur_step < max_steps:
            # 尚未到最后一步却提前判 all_done，降级为 step_completed 防止跳步收尾
            status = "step_completed"
            next_step = cur_step + 1
        else:
            next_step = max_steps
    else:
        next_step = cur_step

    observation = str(result.get("observation", "")).strip()
    message = str(result.get("message", "")).strip()

    # 关键记忆管理：图片阅后即焚，只把非 ignore 的一句话文本观察记入滑动窗口
    history = list(state["event_history"])
    if status != "ignore" and observation:
        history = (history + [f"[{state['timestamp_str']}] {observation}"])[-MAX_HISTORY:]

    completed = list(state["completed_steps"])
    if status in ("step_completed", "all_done"):
        tag = f"第{state['current_step']}步已完成"
        if tag not in completed:
            completed.append(tag)

    return {
        "event_history": history,
        "completed_steps": completed,
        "current_step": next_step,
        "observation": observation,
        "status": status,
        "message": message,
        "image_b64": "",  # 立刻释放本轮图片引用
        "last_call_ok": call_ok,
    }


def silent_wait(state: CookingState) -> dict:
    """节点2（静默站）：进行中或无关画面，不打扰用户。"""
    return {}


def print_message(state: CookingState) -> dict:
    """节点3（播报站）：打印指导/纠错，并记录防复读。"""
    print(
        f"  >>> [{state['status']}] 当前步骤: 第 {state['current_step']} 步 | "
        f"指导: {state['message']}",
        flush=True,
    )
    return {"last_guidance": state["message"]}


def route_action(state: CookingState) -> Literal["silent_wait", "print_message"]:
    """条件边：只有需要提醒且不是重复话术时才走向播报站。"""
    need_speak = state["status"] in ("step_completed", "warning", "all_done")
    not_repeat = bool(state["message"]) and state["message"] != state["last_guidance"]
    if need_speak and not_repeat:
        return "print_message"
    return "silent_wait"


def build_graph():
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(CookingState)
    builder.add_node("analyze_event", analyze_event)
    builder.add_node("silent_wait", silent_wait)
    builder.add_node("print_message", print_message)

    builder.add_edge(START, "analyze_event")
    builder.add_conditional_edges("analyze_event", route_action)
    builder.add_edge("silent_wait", END)
    builder.add_edge("print_message", END)
    return builder.compile()


def resolve_recipe(
    recipe_query: str = "scrambled_eggs", recipes_dir: Path | None = None
) -> dict:
    recipes = load_recipes(recipes_dir)
    recipe = recipes.get(recipe_query.strip())
    if recipe is None:
        matches = retrieve_recipes(recipe_query, recipes)
        if not matches:
            valid = ", ".join(recipes) or "无"
            raise ValueError(f"未找到匹配的菜谱 {recipe_query!r}。可用 ID：{valid}")
        recipe = matches[0]
    return recipe


def make_initial_state(
    recipe_query: str = "scrambled_eggs", recipes_dir: Path | None = None
) -> CookingState:
    return initial_state_for_recipe(resolve_recipe(recipe_query, recipes_dir))


def initial_state_for_recipe(recipe: dict) -> CookingState:
    return {
        "recipe": recipe["content"],
        "recipe_title": recipe["title"],
        "recipe_steps_count": recipe["steps_count"],
        "current_step": 1,
        "completed_steps": [],
        "event_history": [],
        "timestamp_str": "00:00.0",
        "latest_event": "",
        "image_b64": "",
        "observation": "",
        "status": "in_progress",
        "message": "",
        "last_guidance": "",
        "last_call_ok": True,
    }
