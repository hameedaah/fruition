import io
import json
from urllib.error import HTTPError
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app, classifier
from src.classifier import ROOT
from src.services import BENEFITS, CATEGORIES

client = TestClient(app)


class TestAPI(unittest.TestCase):
    def test_home(self):
        self.assertIn("Fruition", client.get("/").text)
        self.assertEqual(client.get("/static/script.js").status_code, 200)
        self.assertEqual(client.get("/health").json()["classes"], 100)

    def test_coverage(self):
        for label in classifier().labels:
            self.assertIn(label.lower(), BENEFITS)
            self.assertIn(label.lower(), CATEGORIES)

    def test_samples(self):
        for path in (ROOT / "test_images").glob("*.jp*g"):
            with self.subTest(path=path):
                res = client.post("/predict", files={"file": (path.name, path.read_bytes())})
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(len(body["alternatives"]), 3)
                self.assertEqual(body["confidence"], body["accuracy"])
                self.assertEqual(body.get("name", body.get("guess")), body["alternatives"][0]["name"])

    def test_bad_requests(self):
        self.assertEqual(client.post("/predict", files={"file": b"broken"}).status_code, 422)
        self.assertEqual(client.post("/predict", files={"file": b"x"*4000001}).status_code, 413)
        self.assertEqual(client.post("/chat", json={"fruit":"unknown","message":"hello"}).status_code, 422)

    @patch.dict(os.environ, {"GOOGLE_API_KEY": ""})
    def test_chat(self):
        for name in ("Apple", "Mango", "Apple"):
            reply = client.post("/chat", json={"fruit":name, "message":"recipe"})
            self.assertIn(name.lower(), reply.json()["response"])
        self.assertIn("first", client.post("/chat", json={"message":"hi"}).json()["response"])

    @patch.dict(os.environ, {"GOOGLE_API_KEY":"fake", "GEMINI_MODEL":"test"})
    @patch("src.services.urllib.request.build_opener", side_effect=TimeoutError)
    def test_chat_timeout(self, mock):
        reply = client.post("/chat", json={"fruit":"Apple", "message":"recipe"})
        self.assertIn("apple", reply.json()["response"])
        mock.assert_called_once()


    def test_request_limits(self):
        self.assertEqual(client.post("/chat", json={"message":"a"*601}).status_code, 422)
        self.assertEqual(client.post("/chat", json={"message":"a"*9000}).status_code, 413)
        self.assertEqual(client.post("/predict").status_code, 422)

    @patch("app.classifier")
    def test_threshold(self, factory):
        model = factory.return_value
        model.meta = {"threshold": .70}
        photo = (ROOT / "test_images/1010.jpg").read_bytes()
        for score, key in ((.70,"name"),(.69,"guess")):
            model.rank.return_value = [("Apple",score), ("Mango",.2), ("Pear",.1)]
            body = client.post("/predict", files={"file":photo}).json()
            self.assertEqual(body[key], "Apple")
            self.assertEqual("full_details" in body, key == "name")

    def test_all_model_pairs(self):
        from src.classifier import Classifier
        from PIL import Image
        for path in (ROOT / "model").glob("*.onnx"):
            with self.subTest(model=path.stem):
                model = Classifier(path.stem)
                self.assertTrue(0 < model.meta["threshold"] <= 1)
                for mode in ("L","RGBA"):
                    ranked = model.rank(Image.new(mode,(170,93)))
                    self.assertEqual(len(ranked), 3)
                    self.assertTrue(1 >= ranked[0][1] >= ranked[1][1] >= ranked[2][1] >= 0)

    @patch.dict(os.environ, {"GOOGLE_API_KEY":"fake", "GEMINI_MODEL":"test"})
    @patch("src.services.urllib.request.build_opener")
    def test_chat_bad_request(self, mock):
        error = {"details":[{"reason":"API_KEY_INVALID"}]}
        mock.return_value.open.side_effect = HTTPError(
            "https://example.org", 400, "sensitive error message", {},
            io.BytesIO(json.dumps({"error":error}).encode()))
        with self.assertLogs(level="WARNING") as logs:
            reply = client.post("/chat", json={"fruit":"Grape", "message":"how do I store this?"}).json()
        self.assertEqual(reply["source"], "local")
        self.assertIn("refrigerator", reply["response"])
        self.assertIn("HTTP=400 reason=API_KEY_INVALID", logs.output[0])
        self.assertNotIn("sensitive", logs.output[0])

    @patch.dict(os.environ, {"GOOGLE_API_KEY":"fake", "GEMINI_MODEL":"test"})
    @patch("src.services.urllib.request.build_opener")
    def test_chat_success(self, mock):
        parts = [{"thought":True, "text":"hidden"}, {"text":"Exam"}, {"text":"ple"}]
        payload = {"candidates":[{"content":{"parts":parts}}]}
        mock.return_value.open.return_value = io.BytesIO(json.dumps(payload).encode())
        reply = client.post("/chat", json={"fruit":"Grape", "message":"How do I store this?"})
        self.assertEqual(reply.json(), {"response":"Example", "source":"gemini"})
        request = mock.return_value.open.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/models/test:generateContent")
        self.assertEqual(request.get_header("X-goog-api-key"), "fake")
        body = json.loads(request.data)
        self.assertIn("Grape", body["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "How do I store this?")

    @patch.dict(os.environ, {"GOOGLE_API_KEY":""})
    def test_missing_storage_guidance(self):
        reply = client.post("/chat", json={"fruit":"Mango", "message":"how do I store this?"})
        self.assertIn("don't have local storage guidance", reply.json()["response"])

    @patch.dict(os.environ, {"GOOGLE_API_KEY":"fake", "GEMINI_MODEL":"test"})
    @patch("src.services.urllib.request.build_opener")
    def test_chat_message_only_error(self, mock):
        error = {"status":"INVALID_ARGUMENT", "message":"API key not valid. sensitive text"}
        mock.return_value.open.side_effect = HTTPError(
            "https://example.org", 400, "sensitive error message", {},
            io.BytesIO(json.dumps({"error":error}).encode()))
        with self.assertLogs(level="WARNING") as logs:
            client.post("/chat", json={"fruit":"Grape","message":"how do I store this?"})
        self.assertIn("reason=API_KEY_INVALID status=INVALID_ARGUMENT", logs.output[0])
        self.assertNotIn("sensitive", logs.output[0])

    @patch.dict(os.environ, {"GOOGLE_API_KEY":"fake", "GEMINI_MODEL":"test"})
    @patch("src.services.urllib.request.build_opener")
    def test_chat_unusable_responses(self, mock):
        for body in (b'{}', b'not json', b'{"candidates":[{"finishReason":"SAFETY"}]}'):
            mock.return_value.open.return_value = io.BytesIO(body)
            with self.assertLogs(level="WARNING"):
                reply = client.post("/chat", json={"fruit":"Grape","message":"storage"})
            self.assertEqual(reply.json()["source"], "local")
