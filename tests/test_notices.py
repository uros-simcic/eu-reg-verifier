"""Notice scope and completeness against the shipped index, without API calls."""

import json
import unittest
from unittest.mock import patch

import requests

import rag


class NoticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(rag, "load_dotenv"), patch.dict("os.environ", MISTRAL_API_KEY="dummy"):
            cls.index, cls.meta, cls.cfg, _ = rag.load_resources()
        cls.articles = {item["article"]: item for item in cls.meta}

    def run_case(self, question, ids, notice, focus, text=""):
        hits = [self.articles[i] for i in ids]
        reply = json.dumps({"notice": notice, "focus": focus, "answer": text})
        with patch.object(rag, "retrieve", return_value=hits), \
                patch.object(rag, "judge", return_value=True), \
                patch.object(rag, "chat", return_value=reply) as chat:
            result = rag.answer(question, self.index, self.meta, self.cfg, "dummy")
            chat.assert_called_once()
            return result["text"], [c["article"] for c in result["citations"]]

    def test_indirect_notice_and_separate_access(self):
        text, cited = self.run_case(
            "Where did the shop get my data and when must it tell me?",
            [15, 14, 19, 13], "GDPR, Article 14", "timing",
        )
        self.assertEqual(cited, [15, 14])
        self.assertNotIn("Article 13", text)
        self.assertIn("Article 14(2)(f)", text)
        self.assertIn("publicly accessible sources", text)
        self.assertIn("Article 15(1)(g)", text)
        self.assertIn("available information as to their source", text)
        law = self.articles[14]["text"]
        self.assertIn(law.split("5. ", 1)[-1].splitlines()[0], text)
        for sentence in law.splitlines():
            if sentence.startswith("(") and any(x in sentence for x in (
                "within a reasonable period", "first communication", "first disclosed",
                "already has the information", "disproportionate effort",
                "obtaining or disclosure", "professional secrecy",
            )):
                self.assertIn(sentence, text)
        for term in ("one month", "earliest", "first communication", "first disclosed",
                     "Article 14(5)", "already has", "disproportionate", "publicly available",
                     "expressly laid down", "professional secrecy"):
            self.assertIn(term, text)

    def test_direct_notice_only(self):
        text, cited = self.run_case(
            "What must the business tell me at collection?",
            [14, 13, 15, 5], "GDPR, Article 13", "contents",
        )
        self.assertEqual(cited, [13])
        for term in ("Article 13(1)", "Article 13(2)", "Article 13(4)",
                     "already has the information", "time when personal data are obtained"):
            self.assertIn(term, text)
        for term in ("one month", "first communication", "Article 14", "disproportionate effort"):
            self.assertNotIn(term, text)
        for point in self.articles[13]["text"].splitlines():
            if point.startswith("("):
                self.assertIn(point, text)

    def test_evidence_controls_numbers_and_content(self):
        hit = dict(self.articles[14], article=111)
        hit["text"] = hit["text"].replace("one month", "six weeks").replace(
            "professional secrecy", "a synthetic confidentiality rule"
        ) + "\n(e) an extra test ground."
        names = {"gdpr": "Example"}
        notices = rag.notice_sections([hit], names)
        output = rag.render_notice("Example, Article 111", "timing", notices, [hit], names)
        self.assertIn("Article 111(5)", output)
        self.assertIn("six weeks", output)
        self.assertIn("a synthetic confidentiality rule", output)
        self.assertIn("(e) an extra test ground.", output)
        self.assertNotIn("one month", output)

    def test_no_invented_access_and_no_unretrieved_route(self):
        text, cited = self.run_case("When must they tell me the source?", [14],
                                    "GDPR, Article 14", "timing")
        self.assertEqual(cited, [14])
        self.assertNotIn("Article 15", text)
        with self.assertRaises(requests.RequestException):
            self.run_case("Question?", [13], "GDPR, Article 14", "timing")

    def test_reject_ambiguous_or_empty_output(self):
        for label, focus in [(None, "other"), ("GDPR, Article 13", "invalid"),
                             ("GDPR, Article 13", "other"), ([], "timing")]:
            with self.subTest(label=label, focus=focus), self.assertRaises(requests.RequestException):
                self.run_case("Question?", [13, 14], label, focus)

    def test_unrelated_question_and_abstention(self):
        reply = "Access (GDPR, Article 15)."
        self.assertEqual(self.run_case("Can I access my data?", [15, 13, 14], None,
                                      "other", reply), (reply, [15]))
        with patch.object(rag, "retrieve", return_value=[self.articles[14]]), \
                patch.object(rag, "judge", return_value=False), patch.object(rag, "chat") as chat:
            result = rag.answer("Question?", self.index, self.meta, self.cfg, "dummy")
            self.assertTrue(result["abstained"])
            chat.assert_not_called()

    def test_both_routes_retrieved_cannot_override_selected_notice(self):
        for order in ([13, 14], [14, 13]):
            with self.subTest(order=order):
                text, cited = self.run_case("When must a broker give notice?", order,
                                            "GDPR, Article 14", "timing",
                                            "Use Article 13 instead.")
                self.assertEqual(cited, [14])
                self.assertNotIn("Article 13", text)
                self.assertNotIn("Use Article", text)
                # Compare the entire lettered lists, including every qualification.
                for paragraph in ("3", "5"):
                    points = next(points for n, _, points in rag._paragraphs(
                        self.articles[14]["text"]) if n == paragraph)
                    self.assertEqual(len(points), 3 if paragraph == "3" else 4)
                    for point in points:
                        self.assertEqual(text.count(point), 1)

    def test_no_notice_when_outside_scope(self):
        other = dict(self.articles[13], reg="sample")
        self.assertEqual(rag.notice_sections([other], {"sample": "EXAMPLE"}), {})
        with patch.object(rag, "chat", return_value="Grounded reply.") as chat:
            result = rag.generate("Question?", "text", {"gdpr": "GDPR"}, "dummy",
                                  "model", [self.articles[17]])
            self.assertEqual(result, "Grounded reply.")
            self.assertNotIn("response_format", chat.call_args.kwargs)

    def test_reject_duplicate_route(self):
        reply = '{"notice":"GDPR, Article 14","notice":"GDPR, Article 13","focus":"timing","answer":""}'
        with patch.object(rag, "chat", return_value=reply), self.assertRaises(requests.RequestException):
            rag.generate("When?", "text", {"gdpr": "GDPR"}, "dummy", "model",
                         [self.articles[13], self.articles[14]])

    def test_source_clause_survives_full_contents(self):
        text, cited = self.run_case("What must a notice include?", [14, 13, 15],
                                    "GDPR, Article 14", "contents")
        self.assertEqual(cited, [14, 15])
        self.assertIn("publicly accessible sources", text)
        self.assertIn("Article 15(1)(g)", text)
        self.assertNotIn("Article 13", text)
