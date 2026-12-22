"""Regression checks for real photos, altered geometry/light, and grading rules."""
import copy
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from omr import (ROOT, OMRError, decide_question, grade, load_templates,
                 read_image, recognize, save_image)


class OMRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = load_templates()
        cls.results = {}
        for name, template in cls.templates.items():
            layout_only = {k: v for k, v in template.items() if k != "answer_key"}
            result, _ = recognize(read_image(ROOT / "data" / f"{name}.png"), layout_only)
            cls.results[name] = result

    def test_three_photos_and_scores(self):
        expected = {"card1": ("ABDABCAD", 6, 75),
                    "card2": ("BCADBACBDCBACDBACDBA", 15, 75),
                    "card3": ("B?CDA?C-BCA?B?C?B??C", 8, 40)}
        for name, (answers, count, score) in expected.items():
            with self.subTest(template=name):
                result = grade(copy.deepcopy(self.results[name]), self.templates[name]["answer_key"])
                self.assertEqual(result["recognized"], answers)
                self.assertEqual(result["correct_count"], count)
                self.assertEqual(result["score"], score)
                self.assertEqual(len(result["questions"]), len(answers))
                if name != "card3":
                    self.assertFalse(result["provisional"])

    def test_ambiguous_marks_retained(self):
        questions = self.results["card3"]["questions"]
        self.assertEqual(questions[7]["status"], "blank")
        for number, candidate in [(2, "A"), (6, "B"), (12, "D"), (14, "A"),
                                   (16, "C"), (18, "A"), (19, "D")]:
            with self.subTest(question=number):
                q = questions[number - 1]
                self.assertIsNone(q["answer"])
                self.assertEqual(q["weak"], [candidate])
        self.assertEqual(questions[9]["weak"], ["B"])
        self.assertEqual(questions[12]["weak"], ["C"])

    def test_answer_key_only_affects_grading(self):
        original = self.results["card2"]
        first = grade(copy.deepcopy(original), "A" * 20)
        second = grade(copy.deepcopy(original), "D" * 20)
        self.assertEqual(first["recognized"], second["recognized"])
        self.assertNotEqual(first["correct_count"], second["correct_count"])
        with self.assertRaises(OMRError):
            grade(copy.deepcopy(original), "ABC")
        with self.assertRaises(OMRError):
            grade(copy.deepcopy(original), "A" * 20, float("nan"))

    def test_blank_and_multiple_are_not_forced_into_a_choice(self):
        template = self.templates["card2"]
        def options(inks):
            return [{"option": c, "ink_ratio": v, "stroke_ratio": 0,
                     "localized": True} for c, v in zip("ABCD", inks)]
        blank = decide_question(options([0, 0, 0, 0]), template, "strict")
        multi = decide_question(options([0.9, 0.9, 0, 0]), template, "strict")
        self.assertEqual(blank["status"], "blank")
        self.assertIsNone(blank["answer"])
        self.assertEqual(multi["status"], "multiple")
        self.assertIsNone(multi["answer"])

    def test_lenient_keeps_review_and_prefers_dark_marks(self):
        template = self.templates["card3"]
        questions = []
        for original in self.results["card3"]["questions"]:
            question = decide_question(copy.deepcopy(original["options"]), template, "lenient")
            question["number"] = original["number"]
            questions.append(question)
        result = grade({"question_count": 20, "questions": questions}, template["answer_key"])
        self.assertEqual(result["score"], 60)
        self.assertEqual(questions[9]["answer"], "C")
        self.assertEqual(questions[12]["answer"], "B")
        self.assertEqual(len(result["review_questions"]), 9)

    def test_changed_camera_perspective_and_brightness(self):
        image = read_image(ROOT / "data" / "card2.png")
        h, w = image.shape[:2]
        source = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        dest = np.float32([[35, 30], [w-70, 5], [w-10, h-30], [5, h-5]])
        matrix = cv2.getPerspectiveTransform(source, dest)
        altered = cv2.warpPerspective(image, matrix, (w, h), borderValue=(120, 120, 120))
        altered = cv2.convertScaleAbs(altered, alpha=0.8, beta=10)
        result, _ = recognize(altered, self.templates["card2"])
        self.assertEqual(result["recognized"], self.results["card2"]["recognized"])

    def test_geometry_failure_is_explicit(self):
        blank = np.full((1000, 1000, 3), 240, np.uint8)
        for name in ("card1", "card2"):
            with self.subTest(template=name), self.assertRaises(OMRError):
                recognize(blank, self.templates[name])

    def test_unicode_file_paths(self):
        with tempfile.TemporaryDirectory(prefix="答题卡测试_") as directory:
            path = Path(directory) / "中文路径.png"
            image = np.full((220, 300, 3), 123, np.uint8)
            save_image(path, image)
            np.testing.assert_array_equal(read_image(path), image)


if __name__ == "__main__":
    unittest.main(verbosity=2)
