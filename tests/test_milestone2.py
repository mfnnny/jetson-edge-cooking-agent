import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from agent import cooking_graph, history_qa, recipe_store


class RecipeStoreTests(unittest.TestCase):
    def test_load_recipes_and_tokenize(self):
        recipes = recipe_store.load_recipes()
        titles = {
            "scrambled_eggs": "蘑菇芝士炒蛋",
            "tomato_egg": "番茄炒蛋",
            "egg_fried_rice": "蛋炒饭",
        }
        for recipe_id, title in titles.items():
            with self.subTest(recipe_id=recipe_id):
                recipe = recipes[recipe_id]
                self.assertEqual((recipe["id"], recipe["title"], recipe["steps_count"]), (recipe_id, title, 4))
                self.assertEqual(recipe["path"].name, f"{recipe_id}.md")
                self.assertEqual(cooking_graph.RECIPES[recipe_id], recipe["content"])
                self.assertTrue({"egg", "pan", "spatula", "bowl"} <= recipe["tokens"])
                for heading in ("视觉关键词", "制作步骤", "注意事项"):
                    self.assertIn(f"## {heading}", recipe["content"])
        self.assertEqual(
            recipe_store.tokenize("番茄炒蛋, Board:Chopping, EGG"),
            {"番", "茄", "炒", "蛋", "番茄", "茄炒", "炒蛋", "board:chopping", "egg"},
        )

    def test_retrieve_recipes(self):
        recipes = recipe_store.load_recipes()
        cases = {
            "番茄炒蛋": "tomato_egg",
            "我想做蛋炒饭": "egg_fried_rice",
            "Scrambled Eggs": "scrambled_eggs",
            "tomato_egg": "tomato_egg",
            "board:chopping": "tomato_egg",
        }
        for query, expected_id in cases.items():
            with self.subTest(query=query):
                hits = recipe_store.retrieve_recipes(query, recipes)
                self.assertEqual([hit["id"] for hit in hits], [expected_id])
        self.assertEqual(len(recipe_store.retrieve_recipes("egg", recipes, top_k=2)), 2)
        self.assertEqual(recipe_store.retrieve_recipes("quantum", recipes), [])
        self.assertEqual(recipe_store.retrieve_recipes("我想做寿司", recipes), [])
        self.assertEqual(recipe_store.retrieve_recipes("egg", {}), [])

    def test_add_recipe_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "recipes"
            self.assertEqual(recipe_store.load_recipes(directory), {})
            path = recipe_store.add_recipe(
                "cucumber-salad_1", "凉拌黄瓜", ["切黄瓜", "拌入调味汁"],
                keywords=["cucumber", "bowl"], notes=["调味后即可盛盘"], recipes_dir=directory,
            )
            self.assertEqual(path, directory / "cucumber-salad_1.md")
            recipes = recipe_store.load_recipes(directory)
            self.assertEqual(recipes["cucumber-salad_1"]["steps_count"], 2)
            for query in ("今天做凉拌黄瓜", "Cucumber Salad"):
                with self.subTest(query=query):
                    hits = recipe_store.retrieve_recipes(query, recipes)
                    self.assertEqual([hit["path"] for hit in hits], [path])
            state = cooking_graph.make_initial_state("今天做凉拌黄瓜", directory)
            self.assertEqual((state["recipe_title"], state["recipe_steps_count"]), ("凉拌黄瓜", 2))
            state["current_step"] = 2
            with patch.object(cooking_graph, "call_local_qwen", return_value={"status": "step_completed"}):
                self.assertEqual(cooking_graph.analyze_event(state)["status"], "all_done")

    def test_add_recipe_rejects_invalid_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for recipe_id in ("../outside", r"..\outside", "dish.md", "dish:notes", "", "菜谱"):
                with self.subTest(recipe_id=recipe_id), self.assertRaisesRegex(ValueError, "recipe_id"):
                    recipe_store.add_recipe(recipe_id, "家常菜", ["装盘"], recipes_dir=directory)
            self.assertEqual(list(directory.iterdir()), [])

    def test_make_initial_state_by_id_or_query(self):
        cases = {
            "scrambled_eggs": "蘑菇芝士炒蛋",
            "番茄炒蛋": "番茄炒蛋",
            "我想做蛋炒饭": "蛋炒饭",
        }
        for query, title in cases.items():
            with self.subTest(query=query):
                state = cooking_graph.make_initial_state(recipe_query=query)
                self.assertEqual(state["recipe_title"], title)
                self.assertEqual(state["recipe_steps_count"], 4)
                self.assertEqual(state["current_step"], 1)
        with self.assertRaisesRegex(ValueError, "quantum.*egg_fried_rice"):
            cooking_graph.make_initial_state("quantum")


class HistoryQATests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log_path = Path(directory.name) / "clip_vlm_log.jsonl"
        self.records = [
            {"timestamp_sec": 48, "observation": "手拿着碗"},
            {"timestamp_sec": 53, "observation": "正在打散鸡蛋"},
            {"timestamp_sec": 55, "observation": "把蛋液倒入锅中", "hoi_hint": "egg位于/进入pan"},
            {"timestamp_sec": 63, "observation": "用锅铲翻炒"},
            {"timestamp_sec": 68, "observation": "出锅装盘"},
            {"timestamp_sec": 74, "observation": "盘中已有炒蛋"},
        ]
        lines = [json.dumps(record, ensure_ascii=False) for record in self.records]
        self.log_path.write_text("\n".join(lines) + "\n\n", encoding="utf-8")

    def test_load_vlm_log(self):
        self.assertEqual(history_qa.load_vlm_log(self.log_path), self.records)

    def test_parse_time_range(self):
        cases = {
            "55~63秒发生了什么": (55, 63),
            "55到63秒": (55, 63),
            "1分10秒到1分25秒": (70, 85),
            "第52秒在做什么": (49, 55),
            "第 2 秒": (0, 5),
            "５５.５～６３.２５秒": (55.5, 63.25),
            "前面发生了什么": (None, None),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(history_qa.parse_time_range(question), expected)

    def test_select_evidence_keeps_all_matches_and_nearest_neighbors(self):
        records = list(reversed(self.records))
        self.assertEqual(history_qa.select_evidence(records, 55, 63, max_items=1), self.records[1:5])
        self.assertEqual(history_qa.select_evidence(records, 56, 62), self.records[2:4])
        self.assertEqual(history_qa.select_evidence(records, 75, 80), self.records[-1:])
        self.assertEqual(history_qa.select_evidence(records, None, 53), self.records[:3])
        self.assertEqual(history_qa.select_evidence(records, 68, None), self.records[3:])
        self.assertEqual(history_qa.select_evidence(records, None, None, max_items=2), self.records[-2:])
        self.assertEqual(history_qa.select_evidence([], 55, 63), [])

    def test_answer_history_question_sends_evidence_and_disables_thinking(self):
        with patch.object(history_qa, "urlopen") as urlopen:
            response = urlopen.return_value.__enter__.return_value
            response.read.return_value = json.dumps({
                "choices": [{"message": {"content": "55 秒倒入蛋液，63 秒用锅铲翻炒。"}}]
            }).encode("utf-8")
            result = history_qa.answer_history_question(self.log_path, "55~63秒发生了什么")

        self.assertEqual(result, {
            "answer": "55 秒倒入蛋液，63 秒用锅铲翻炒。",
            "evidence": self.records[1:5],
            "time_range": [55, 63],
        })
        urlopen.assert_called_once()
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, history_qa.QWEN_URL)
        self.assertGreater(urlopen.call_args.kwargs["timeout"], 0)
        payload = json.loads(request.data)
        self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], False)
        system_prompt, user_prompt = (message["content"] for message in payload["messages"])
        for phrase in ("只依据", "无法确定", "引用时间点"):
            self.assertIn(phrase, system_prompt)
        for phrase in ("55~63秒发生了什么", "[53,\"区间前\"", "[68,\"区间后\"", "egg位于/进入pan"):
            self.assertIn(phrase, user_prompt)
        self.assertNotIn("手拿着碗", user_prompt)

    def test_gap_reports_uncertainty_and_boundary_times(self):
        with patch.object(history_qa, "urlopen") as urlopen:
            result = history_qa.answer_history_question(self.log_path, "56到62秒有什么动作？")
        urlopen.assert_not_called()
        self.assertEqual(result["evidence"], self.records[2:4])
        for phrase in ("无法确定", "55 秒", "63 秒"):
            self.assertIn(phrase, result["answer"])

    def test_http_failure_preserves_explicit_range_and_evidence(self):
        for error in (TimeoutError(), URLError("connection refused")):
            with self.subTest(error=error), patch.object(history_qa, "urlopen", side_effect=error):
                result = history_qa.answer_history_question(self.log_path, "10到20秒发生了什么", 55, 63)
                self.assertEqual(result["time_range"], [55, 63])
                self.assertEqual(result["evidence"], self.records[1:5])
                self.assertIn("无法确定", result["answer"])

    def test_cli_outputs_json(self):
        argv = ["history_qa", "--log", str(self.log_path), "--question", "56到62秒发生了什么"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as stdout:
            history_qa.main()
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["time_range"], [56, 62])
        self.assertEqual(result["evidence"], self.records[2:4])


if __name__ == "__main__":
    unittest.main()
