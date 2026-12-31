"""Offline checks against Gradio's real routes and a simulated Mistral transport."""

import os
import unittest
from unittest.mock import patch

import gradio as gr
import requests
from gradio.routes import App
from starlette.testclient import TestClient

import rag
from guardrails import scrub_pii

# Use the shipped local index and a dummy credential, even on developer machines.
with patch.dict(os.environ, MISTRAL_API_KEY="dummy"), patch.object(rag, "load_dotenv"):
    import app


class SessionTests(unittest.TestCase):
    def setUp(self):
        opts = app.launch_options({"PORT": "7860", "DEMO_USER": "tester", "DEMO_PASS": "example"})
        # Use a fresh Gradio app so each test has its own token store.
        with gr.Blocks() as demo:
            gr.Textbox()
        demo.auth = [opts["auth"]]
        demo.auth_message = None
        self.client = TestClient(App.create_app(demo, app_kwargs=opts["app_kwargs"]),
                                 base_url="https://testserver")

    def login(self):
        res = self.client.post("/login", data={"username": "tester", "password": "example"})
        self.assertEqual(res.status_code, 200)
        cookies = res.headers.get_list("set-cookie")
        self.assertEqual(len(cookies), 1)
        self.assertNotIn("access-token-unsecure-", cookies[0])
        for attr in ("secure", "httponly", "samesite=lax", "path=/"):
            self.assertIn(attr, cookies[0].lower().split("; "))
        return cookies[0].split(";")[0]

    def test_auth_and_logout(self):
        self.assertEqual(self.client.get("/config").status_code, 401)
        self.assertEqual(self.client.post("/login", data={
            "username": "tester", "password": "wrong"
        }).status_code, 400)
        cookie = self.login()
        self.assertEqual(self.client.get("/config").status_code, 200)
        res = self.client.get("/logout", follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertIn("max-age=0", res.headers["set-cookie"].lower())
        self.assertEqual(self.client.get("/config", headers={"cookie": cookie}).status_code, 401)

    def test_reject_legacy_cookie_even_with_real_token(self):
        cookie = self.login()
        legacy = cookie.replace("access-token-", "access-token-unsecure-", 1)
        self.client.cookies.clear()
        for headers in [[("cookie", legacy)], [("cookie", "a=1"), ("cookie", "b=2; " + legacy)]]:
            self.assertEqual(self.client.get("/config", headers=headers).status_code, 401)
        self.assertEqual(self.client.get("/config", headers={"cookie": legacy + "; " + cookie}).status_code, 200)

    def test_credentials_required_on_host(self):
        for env in ({"PORT": "8080"}, {"K_SERVICE": "demo"}, {"DEMO_USER": "u"},
                    {"DEMO_USER": "u", "DEMO_PASS": " "}):
            with self.assertRaises(SystemExit):
                app.launch_options(env)
        self.assertEqual(app.launch_options({})["server_name"], "127.0.0.1")

    def test_api_requires_login(self):
        self.assertEqual(self.client.get("/gradio_api/info").status_code, 401)
        self.assertEqual(self.client.post("/gradio_api/queue/join", json={}).status_code, 401)
        self.login()
        self.assertEqual(self.client.get("/gradio_api/info").status_code, 200)
        self.assertEqual(self.client.get("http://testserver/config").status_code, 401)


class PrivacyTests(unittest.TestCase):
    def test_structured_data(self):
        for label, sample in [
            ("IP", "2001:db8::1"), ("IP", "2001:0DB8:0:0:0:0:0:1"), ("IP", "::1"),
            ("IP", "fe80::a%en0"), ("IP", "::ffff:192.0.2.1"), ("IP", "192.0.2.2"),
            ("IBAN", "gb82west12345698765432"), ("IBAN", "GB82 WEST 1234 5698 7654 32"),
            ("IBAN", "gb82  west 1234 5698 7654 32"),
            ("IBAN", "si56 1910 0000 0123 438"), ("IBAN", "gB82-WesT-1234-5698-7654-32"),
            ("EMAIL", "test+tag@example.org"), ("CARD", "4111 1111 1111 1111"),
        ]:
            with self.subTest(sample=sample):
                self.assertEqual(scrub_pii(f"Check {sample}."),
                                 (f"Check [{label} REDACTED].", [label]))

    def test_long_hex_prefix(self):
        prefix = "0" * 100_000
        self.assertEqual(scrub_pii(prefix + " ::1"), (prefix + " [IP REDACTED]", ["IP"]))

    def test_boundaries(self):
        self.assertEqual(scrub_pii("IP:2001:db8::1"), ("IP:[IP REDACTED]", ["IP"]))
        self.assertEqual(scrub_pii("::"), ("[IP REDACTED]", ["IP"]))
        self.assertEqual(scrub_pii("[2001:db8::1]:8080 and ::."),
                         ("[[IP REDACTED]]:8080 and [IP REDACTED].", ["IP"]))
        q = "GDPR Article 14(3) at 12:30:45, 2026-01-01. See Article 17."
        self.assertEqual(scrub_pii(q), (q, []))

    def test_clean_history_and_model_input(self):
        q = "Can I erase gb82west12345698765432 and 2001:db8::1?"
        clean, _ = scrub_pii(q)
        with patch.object(app, "answer", side_effect=requests.Timeout) as api:
            _, history = app.on_submit(q, [])
            self.assertEqual(history[0]["content"], clean)
            self.assertIn(app.BUSY_REPLY, history[1]["content"])
            self.assertEqual(api.call_args.args[0], clean)
        with patch.object(rag, "retrieve", return_value=[app.meta[0]]) as retrieve, \
                patch.object(rag, "judge", return_value=True) as judge, \
                patch.object(rag, "generate", return_value="Article 1") as generate:
            rag.answer(q, app.index, app.meta, app.cfg, "dummy")
            for step in (retrieve, judge, generate):
                self.assertEqual(step.call_args.args[0], clean)

    def test_local_replies(self):
        with patch.object(app, "answer") as api:
            self.assertEqual(app.on_submit(" ", []), ("", []))
            _, history = app.on_submit("And test@example.org?", [])
            self.assertNotIn("test@example.org", str(history))
            self.assertIn(app.FOLLOWUP_REPLY, history[-1]["content"])
            api.assert_not_called()


class VoteTests(unittest.TestCase):
    def test_ambiguous_verdict(self):
        with patch.object(rag, "chat", return_value='{"sufficient":false,"sufficient":true}'):
            self.assertFalse(rag.judge("q", "articles", "dummy", "model"))

    def test_retrieval_and_citations(self):
        i = next(i for i, item in enumerate(app.meta) if item["article"] == 17)
        with patch.object(rag, "embed_text", return_value=app.index.reconstruct(i).tolist()), \
                patch.object(rag, "chat", side_effect=['{"sufficient":true}'] * 3 +
                             ["Erasure (GDPR, Article 17)."]):
            result = rag.answer("Right to erasure?", app.index, app.meta, app.cfg, "dummy")
            self.assertFalse(result["abstained"])
            self.assertEqual([c["article"] for c in result["citations"]], [17])

    def test_only_json_true_approves(self):
        for value in ('false', '"false"', '"true"', '1', 'null', '[]', '{}', 'true'):
            with self.subTest(value=value), patch.object(
                rag, "chat", return_value='{"sufficient":' + value + '}'
            ):
                self.assertIs(rag.judge("question", "context", "dummy", "model"), value == 'true')

    def test_malformed_and_mixed_votes(self):
        yes = '{"sufficient":true}'
        for reply in ("{}", "null", "[]", "bad JSON", '{"sufficient":"false"}'):
            with patch.object(rag, "chat", side_effect=[yes, reply, reply]):
                self.assertFalse(rag.judge("q", "articles", "dummy", "model"))
        with patch.object(rag, "chat", side_effect=[yes, yes, '{"sufficient":false}']):
            self.assertTrue(rag.judge("q", "articles", "dummy", "model"))
        with patch.object(rag, "chat", side_effect=requests.Timeout):
            with self.assertRaises(requests.RequestException):
                rag.judge("q", "articles", "dummy", "model")

    def test_invalid_approval_never_reaches_generation(self):
        with patch.object(rag, "retrieve", return_value=[app.meta[0]]), \
                patch.object(rag, "chat", return_value='{"sufficient":"false"}'), \
                patch.object(rag, "generate") as generate:
            result = rag.answer("Question", app.index, app.meta, app.cfg, "dummy")
            self.assertTrue(result["abstained"])
            generate.assert_not_called()
