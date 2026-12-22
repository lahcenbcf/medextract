"""Tests for app/exam_chunks.py — stdlib only (run: python -m unittest discover tests,
or pytest). No network, no extractor dependency."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.exam_chunks import (  # noqa: E402
    CONTINUATION_PREFIX,
    KEY_HEADER_LINE,
    build_exam_chunks,
    clean_extracted_text,
    count_pdf_pages,
    detect_question_starts,
    is_scanned_pdf,
    split_answer_key,
)


def _question(n: int, stem: str = "Concernant l'hypertension artérielle") -> str:
    return (
        f"{n}. {stem} (question {n}) :\n"
        "A. Proposition alpha\n"
        "B. Proposition beta\n"
        "C. Proposition gamma\n"
        "D. Proposition delta\n"
        "E. Aucune réponse juste\n"
    )


CASE_INTRO = (
    "Cas clinique n°1\n"
    "Mme B., 54 ans, diabétique de type 2 depuis 10 ans, consulte aux urgences pour "
    "une douleur thoracique rétrosternale constrictive évoluant depuis 2 heures, "
    "irradiant vers la mâchoire, associée à des sueurs. TA 160/95 mmHg, FC 105/min. "
    "L'ECG montre un sus-décalage du segment ST en DII, DIII et aVF. La troponine "
    "revient à 25 fois la normale."
)


class SimpleQuestionsTest(unittest.TestCase):
    def test_numbered_questions_are_chunked_whole(self):
        text = "Examen de cardiologie — EMD1\n\n" + "\n".join(_question(i) for i in range(1, 21))
        out = build_exam_chunks(text, max_questions=8)
        self.assertEqual(out["questions"], 20)
        self.assertEqual(len(out["chunks"]), 3)  # 8 + 8 + 4
        self.assertTrue(out["chunks"][0].startswith("Examen de cardiologie"))
        self.assertIn("1. Concernant", out["chunks"][0])
        self.assertIn("8. Concernant", out["chunks"][0])
        self.assertNotIn("9. Concernant", out["chunks"][0])
        self.assertTrue(out["chunks"][1].startswith("9. Concernant"))
        # every question ends with its own options in the same chunk
        for chunk in out["chunks"]:
            self.assertTrue(chunk.rstrip().endswith("E. Aucune réponse juste"))
        self.assertEqual(out["warnings"], [])

    def test_label_variants(self):
        variants = ["1)", "Q2", "QCM 3 :", "Question 4 :", "N° 5", "6-", "**7.**"]
        blocks = []
        for v in variants:
            blocks.append(
                f"{v} Quelle est la bonne réponse ?\nA) un\nB) deux\nC) trois\n"
            )
        lines = "\n".join(blocks).split("\n")
        nums = [n for _, n in detect_question_starts(lines)]
        self.assertEqual(nums, [1, 2, 3, 4, 5, 6, 7])

    def test_ktype_subpropositions_are_not_questions(self):
        ktype = (
            "1. Parmi les propositions suivantes, lesquelles sont justes ?\n"
            "1- Le captopril est un IEC\n"
            "2- Le losartan est un ARA2\n"
            "3- L'amlodipine est un bêtabloquant\n"
            "A. 1+2\nB. 1+3\nC. 2+3\nD. 1+2+3\nE. Aucune\n"
        )
        text = ktype + _question(2) + _question(3) + _question(4)
        lines = text.split("\n")
        nums = [n for _, n in detect_question_starts(lines)]
        self.assertEqual(nums, [1, 2, 3, 4])

    def test_decimal_numbers_are_not_questions(self):
        text = _question(1) + "1.5 mg/kg est la dose\n" + _question(2) + _question(3)
        nums = [n for _, n in detect_question_starts(text.split("\n"))]
        self.assertEqual(nums, [1, 2, 3])


class ClinicalCaseTest(unittest.TestCase):
    def test_case_kept_with_all_its_questions(self):
        standalone = "\n".join(_question(i) for i in range(1, 7))
        case_qs = "\n".join(_question(i, "Dans ce cas") for i in range(7, 12))
        after = "\n".join(_question(i) for i in range(12, 14))
        text = (
            f"{standalone}\n{CASE_INTRO}\n\n{case_qs}\n"
            "QCM indépendants\n\n"
            f"{after}"
        )
        out = build_exam_chunks(text, max_questions=8)
        self.assertEqual(out["questions"], 13)
        case_chunks = [c for c in out["chunks"] if "Cas clinique n°1" in c]
        self.assertEqual(len(case_chunks), 1)
        case_chunk = case_chunks[0]
        for i in range(7, 12):
            self.assertIn(f"{i}. Dans ce cas", case_chunk)
        # The 6 standalone questions + 5 case questions exceed 8 → the case moved
        # to its own chunk instead of being split.
        self.assertNotIn("6. Concernant", case_chunk)
        self.assertTrue(case_chunk.startswith("Cas clinique n°1"))

    def test_case_bigger_than_max_questions_stays_together(self):
        case_qs = "\n".join(_question(i, "Dans ce cas") for i in range(1, 13))
        text = f"{CASE_INTRO}\n\n{case_qs}"
        out = build_exam_chunks(text, max_questions=8)
        self.assertEqual(len(out["chunks"]), 1)
        self.assertIn("12. Dans ce cas", out["chunks"][0])

    def test_long_case_split_repeats_intro(self):
        long_stem = "Dans ce cas " + ("x" * 900)
        case_qs = "\n".join(_question(i, long_stem) for i in range(1, 25))
        text = f"{CASE_INTRO}\n\n{case_qs}"
        out = build_exam_chunks(text, max_questions=8, max_chars=14000)
        self.assertGreater(len(out["chunks"]), 1)
        for c in out["chunks"][1:]:
            self.assertTrue(c.startswith(CONTINUATION_PREFIX))
            self.assertIn("Mme B., 54 ans", c)
        joined = "\n".join(out["chunks"])
        for i in range(1, 25):
            self.assertEqual(joined.count(f"\n{i}. Dans ce cas") + joined.startswith(f"{i}. "), 1)

    def test_unnamed_case_paragraph(self):
        intro = CASE_INTRO.replace("Cas clinique n°1\n", "")
        text = (
            "\n".join(_question(i) for i in range(1, 4))
            + f"\n{intro}\n\n"
            + "\n".join(_question(i, "Dans ce cas") for i in range(4, 7))
        )
        out = build_exam_chunks(text, max_questions=4)
        case_chunk = next(c for c in out["chunks"] if "Mme B., 54 ans" in c)
        for i in range(4, 7):
            self.assertIn(f"{i}. Dans ce cas", case_chunk)


class AnswerKeyTest(unittest.TestCase):
    def test_key_mapped_per_chunk(self):
        qs = "\n".join(_question(i) for i in range(1, 11))
        key = "Réponses :\n1 A\n2 BD\n3 C\n4-E\n5 : A,C\n6 B\n7 D\n8 ABC\n9 E\n10 A"
        out = build_exam_chunks(f"{qs}\n\n{key}", max_questions=5)
        self.assertEqual(out["questions"], 10)
        self.assertEqual(len(out["chunks"]), 2)
        first, second = out["chunks"]
        self.assertIn(KEY_HEADER_LINE, first)
        self.assertIn("2 : BD", first)
        self.assertIn("5 : AC", first)
        self.assertNotIn("6 : B", first)
        self.assertIn("10 : A", second)
        self.assertNotIn("Réponses :", first)  # raw key removed from the body
        self.assertEqual(out["warnings"], [])

    def test_key_table_and_last_option_kept(self):
        qs = "\n".join(_question(i) for i in range(1, 5))
        key = "Corrigé type\n| N° | Réponse |\n| --- | --- |\n| 1 | A |\n| 2 | BD |\n| 3 | C |\n| 4 | E |"
        body, parsed, raw = split_answer_key(f"{qs}\n{key}")
        self.assertEqual(parsed, {1: "A", 2: "BD", 3: "C", 4: "E"})
        self.assertTrue(body.rstrip().endswith("E. Aucune réponse juste"))
        self.assertIn("Corrigé type", raw)

    def test_unmappable_key_appended_whole(self):
        # Numbering restarts in the second case → numbers repeat → whole key.
        case1 = "Cas clinique 1\n" + CASE_INTRO[17:] + "\n\n" + "\n".join(
            _question(i, "Dans ce cas") for i in range(1, 4)
        )
        case2 = "Cas clinique 2\n" + CASE_INTRO[17:] + "\n\n" + "\n".join(
            _question(i, "Dans ce cas") for i in range(1, 4)
        )
        key = "Réponses\n1 A\n2 B\n3 C\n4 D\n5 E\n6 A"
        out = build_exam_chunks(f"{case1}\n{case2}\n\n{key}", max_questions=3)
        self.assertEqual(out["questions"], 6)
        for c in out["chunks"]:
            self.assertIn(KEY_HEADER_LINE, c)
            self.assertIn("6 A", c)
        self.assertTrue(any("en entier" in w for w in out["warnings"]))


class FallbackTest(unittest.TestCase):
    def test_size_fallback_when_no_questions(self):
        para = ("Texte libre sans numérotation de questions. " * 30).strip()
        text = "\n\n".join(para for _ in range(20))
        out = build_exam_chunks(text)
        self.assertGreater(len(out["chunks"]), 1)
        for c in out["chunks"]:
            self.assertLessEqual(len(c), 6000 + 50)
        self.assertTrue(any("taille" in w for w in out["warnings"]))
        self.assertEqual("".join(out["chunks"]).count("Texte libre"), 600)


class HelpersTest(unittest.TestCase):
    def test_clean_markers_and_pages(self):
        raw = "<!--loc:page=1-->\n1. Q\n[[IMG_3]]\n<!--loc:page=2-->\nA. x"
        self.assertEqual(count_pdf_pages(raw), 2)
        cleaned = clean_extracted_text(raw)
        self.assertNotIn("loc:page", cleaned)
        self.assertIn("[image]", cleaned)

    def test_scanned_threshold(self):
        self.assertTrue(is_scanned_pdf(300, 10))
        self.assertFalse(is_scanned_pdf(5000, 10))
        self.assertTrue(is_scanned_pdf(0, 0))


if __name__ == "__main__":
    unittest.main()
