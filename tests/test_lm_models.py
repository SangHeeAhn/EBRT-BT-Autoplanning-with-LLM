"""LM Studio model selection: skip embedding models, prefer a loaded model, load one when none is in memory."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from brachyplan.agent.lm_client import LMStudioClient, LMStudioError


class FakeLMStudio:
    """Minimal stand-in for LM Studio's model endpoints."""

    def __init__(self, loaded=(), fail_load=False):
        self.models = ["text-embedding-x", "chat-a", "chat-b"]
        self.loaded, self.fail_load, self.load_calls = set(loaded), fail_load, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._send(200, {"data": [{"id": m} for m in outer.models]})
                if self.path == "/api/v0/models":
                    return self._send(200, {"data": [{"id": m, "state": "loaded" if m in outer.loaded else "not-loaded"}
                                                     for m in outer.models]})
                self._send(404, {})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/v1/models/load":
                    outer.load_calls.append(req.get("model"))
                    if outer.fail_load:
                        return self._send(500, {"error": {"message": "out of memory"}})
                    outer.loaded.add(req.get("model"))
                    return self._send(200, {"status": "loaded"})
                self._send(404, {})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


class ModelSelection(unittest.TestCase):
    def test_auto_skips_embedding_and_loads(self):
        with FakeLMStudio() as s:
            c = LMStudioClient(base_url=s.base_url)
            self.assertEqual(c.resolve_model(), "chat-a")
            self.assertEqual(s.load_calls, ["chat-a"])
            c.resolve_model()
            self.assertEqual(s.load_calls, ["chat-a"])          # asked only once

    def test_auto_prefers_loaded_model(self):
        with FakeLMStudio(loaded=["chat-b"]) as s:
            c = LMStudioClient(base_url=s.base_url)
            self.assertEqual(c.resolve_model(), "chat-b")
            self.assertEqual(s.load_calls, [])

    def test_selected_model_is_loaded(self):
        with FakeLMStudio(loaded=["chat-a"]) as s:
            c = LMStudioClient(base_url=s.base_url, model="chat-b")
            self.assertEqual(c.resolve_model(), "chat-b")
            self.assertEqual(s.load_calls, ["chat-b"])

    def test_load_failure_is_reported(self):
        with FakeLMStudio(fail_load=True) as s:
            c = LMStudioClient(base_url=s.base_url, model="chat-a")
            with self.assertRaises(LMStudioError):
                c.resolve_model()


if __name__ == "__main__":
    unittest.main()
