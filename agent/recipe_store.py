"""扫描 Markdown 菜谱，通过中英文词项重合检索。"""

from __future__ import annotations

import re
from pathlib import Path
from unicodedata import normalize

DEFAULT_RECIPES_DIR = Path(__file__).resolve().parent / "recipes"
_RECIPE_ID = re.compile(r"[A-Za-z0-9_-]+")
_ENGLISH_WORD = re.compile(r"[a-z][a-z0-9]*(?::[a-z][a-z0-9]*)*")
_HAN_TEXT = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]+")
_TITLE = re.compile(r"^#[ \t]+(.+)$", re.MULTILINE)
_SECTION_HEADING = re.compile(r"^#{1,6}[ \t]+.*$", re.MULTILINE)
_STEPS_SECTION = re.compile(r"^##[ \t]+制作步骤[ \t]*\n(.*?)(?=^#{1,2}[ \t]+|\Z)", re.MULTILINE | re.DOTALL)
_STEP = re.compile(r"^[ \t]*[0-9]+\.[ \t]+(\S[^\n]*)", re.MULTILINE)


def recipe_steps(content: str) -> list[str]:
    section = _STEPS_SECTION.search(content)
    return [step.strip() for step in _STEP.findall(section[1])] if section else []


def tokenize(text: str) -> set[str]:
    """提取英文词项（保留类别中的冒号）以及中文单字和相邻双字。"""
    text = normalize("NFKC", text).casefold()
    tokens = set(_ENGLISH_WORD.findall(text))
    for run in _HAN_TEXT.findall(text):
        tokens.update(run)
        tokens.update(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def load_recipes(recipes_dir: Path | None = None) -> dict[str, dict]:
    """每次从磁盘加载含菜名和编号步骤的菜谱。"""
    directory = DEFAULT_RECIPES_DIR if recipes_dir is None else recipes_dir
    recipes = {}
    for path in sorted(directory.glob("*.md")):
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8-sig")
        title_match = _TITLE.search(content)
        if not title_match:
            continue
        title = title_match[1].strip()
        steps_count = len(recipe_steps(content))
        if title and steps_count:
            recipes[path.stem] = {
                "id": path.stem,
                "title": title,
                "content": content,
                "steps_count": steps_count,
                "tokens": tokenize(_SECTION_HEADING.sub("", content)) | tokenize(title) | tokenize(path.stem),
                "path": path,
            }
    return recipes


def retrieve_recipes(query: str, recipes: dict | None = None, top_k: int = 1) -> list[dict]:
    """优先匹配完整 ID 和菜名，再按词项重合排序。"""
    if top_k <= 0:
        return []
    if recipes is None:
        recipes = load_recipes()

    query = query.strip().casefold()
    query_tokens = tokenize(query)
    has_han_bigram = any(len(token) == 2 and not token.isascii() for token in query_tokens)
    matches = []
    for recipe in recipes.values():
        recipe_id = recipe["id"].casefold()
        title = recipe["title"].casefold()
        exact = 2 if query == recipe_id else int(query == title)
        shared = query_tokens & recipe["tokens"]
        # 中文长句只碰巧共享单字时，重合不足以定位菜谱。
        lexical_match = shared and (
            not has_han_bigram or any(len(token) > 1 or token.isascii() for token in shared)
        )
        if exact or lexical_match:
            name_tokens = tokenize(title) | tokenize(recipe_id)
            score = len(shared) + 3 * len(shared & name_tokens)
            matches.append((exact, score, recipe))

    matches.sort(key=lambda match: (-match[0], -match[1], match[2]["id"]))
    return [recipe for _, _, recipe in matches[:top_k]]


def add_recipe(
    recipe_id: str,
    title: str,
    steps: list[str],
    keywords: list[str] | None = None,
    notes: list[str] | None = None,
    recipes_dir: Path | None = None,
) -> Path:
    """写入新菜谱。ID 已存在时抛出 FileExistsError。"""
    if not _RECIPE_ID.fullmatch(recipe_id):
        raise ValueError("recipe_id 仅允许英文字母、数字、下划线和连字符")
    title = title.strip()
    if not title or len(title.splitlines()) != 1:
        raise ValueError("菜名必须是非空的单行文字")
    steps = [" ".join(step.splitlines()).strip() for step in steps]
    if not steps or not all(steps):
        raise ValueError("菜谱必须包含至少一个非空步骤")

    lines = [f"# {title}", "", "## 视觉关键词", "", ", ".join(keywords or []), "", "## 制作步骤", ""]
    lines.extend(f"{i}. {step}" for i, step in enumerate(steps, 1))
    lines.extend(["", "## 注意事项", ""])
    lines.extend(f"- {note}" for note in notes or [])
    content = "\n".join(lines) + "\n"

    directory = DEFAULT_RECIPES_DIR if recipes_dir is None else recipes_dir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{recipe_id}.md"
    with path.open("x", encoding="utf-8") as recipe_file:
        recipe_file.write(content)
    return path
