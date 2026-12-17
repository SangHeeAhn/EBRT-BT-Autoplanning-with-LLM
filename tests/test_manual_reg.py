"""Registration evaluation and manual registration (ebrtbt/manual_reg.py, the registration routes of the web server)."""

import json
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import app_server
from ebrtbt import manual_reg as mr
from ebrtbt.mapping import RigidMapping
from tools.make_synthetic_case import make_case


class ComposeTest(unittest.TestCase):
    def setUp(self):
        self.auto = np.eye(4)
        self.auto[:3, 3] = [5.0, -3.0, 12.0]
        self.G = np.eye(3)
        self.c = np.array([10.0, 20.0, 30.0])

    def test_zero_is_auto(self):
        np.testing.assert_allclose(mr.compose(self.auto, self.G, self.c, {"t": [0, 0, 0], "r": [0, 0, 0]}), self.auto)

    def test_translation_moves_the_ebrt_image(self):
        """Moving the EBRT image by 7 mm in +x puts the EBRT point originally at p at p + 7 in BT."""
        m = RigidMapping(mr.compose(self.auto, self.G, self.c, {"t": [7, 0, 0], "r": [0, 0, 0]}))
        p = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(m.map_points(p + [7, 0, 0]), RigidMapping(self.auto).map_points(p), atol=1e-9)

    def test_rotation_keeps_the_pivot(self):
        m = RigidMapping(mr.compose(self.auto, self.G, self.c, {"t": [0, 0, 0], "r": [4, -6, 10]}))
        np.testing.assert_allclose(m.map_points(self.c[None]), RigidMapping(self.auto).map_points(self.c[None]), atol=1e-9)
        self.assertGreater(np.abs(m.matrix - self.auto).max(), 1e-3)

    def test_tilted_grid_uses_screen_axes(self):
        """If the display grid is tilted, the shift goes along the screen axes."""
        a = np.deg2rad(30.0)
        G = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
        m = RigidMapping(mr.compose(np.eye(4), G, self.c, {"t": [0, 10, 0], "r": [0, 0, 0]}))
        np.testing.assert_allclose(m.map_points(np.zeros((1, 3)) + G[1] * 10), np.zeros((1, 3)), atol=1e-9)

    def test_params_are_checked(self):
        self.assertEqual(mr.clean_params({"t": [1, 2, 3.456], "r": [0, 0, 1]}), {"t": [1.0, 2.0, 3.46], "r": [0.0, 0.0, 1.0]})
        for bad in ({"t": [200, 0, 0]}, {"r": [0, 60, 0]}, {"t": [1, 2]}, {"t": [float("nan"), 0, 0]}):
            with self.assertRaises(ValueError):
                mr.clean_params(bad)
        self.assertTrue(mr.is_zero(mr.clean_params(None)))

    def test_apply_manual_keeps_auto_result(self):
        reg = {"mode": "structure", "qa": {"structures": {"Bladder": {"dsc": 0.9}}, "rigid": {"bone_dsc": 0.8, "matrix": [[1]]},
                                           "jacobian": {"min": 0.5}}}
        rv = {"status": "manual", "matrix": [[2]], "auto_matrix": [[1]], "params": {"t": [1, 0, 0], "r": [0, 0, 0]},
              "reviewer": "kim", "time": "t", "qa": {"structures": {"Bladder": {"dsc": 0.7}}, "bone_dsc": 0.85}}
        out = mr.apply_manual(reg, rv)
        self.assertEqual(out["mode"], "manual")
        self.assertEqual(out["auto"]["mode"], "structure")
        self.assertEqual(out["auto"]["structures"]["Bladder"]["dsc"], 0.9)
        self.assertEqual(out["qa"]["structures"]["Bladder"]["dsc"], 0.7)
        self.assertEqual(out["qa"]["rigid"]["matrix"], [[2]])
        self.assertNotIn("jacobian", out["qa"])
        self.assertEqual(reg["mode"], "structure")              # the original is unchanged


class WebRegistrationFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ebrtbt_reg_"))
        make_case(cls.tmp / "src" / "SYNR", n_bt_fractions=1)
        cls.srv = app_server.make_server(
            "127.0.0.1", 0, "tok", cls.tmp / "data", cls.tmp / "out", cls.tmp / "incoming",
            cls.tmp / "outgoing", settings={"arm": "rule", "auto_plan": False}, watch=False)
        cls.engine = cls.srv.engine
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.case = cls.engine.ingest_folder(cls.tmp / "src", move=False)[0]["case_id"]
        cls.wait("ready")

    @classmethod
    def wait(cls, *stages):
        deadline = time.time() + 300
        while time.time() < deadline:
            st = cls.engine.state(cls.case, 1)["stage"]
            if st in stages + ("error",) and (cls.case, 1) not in cls.engine.busy:
                return st
            time.sleep(0.3)
        raise AssertionError("시간 초과")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, path, body=None):
        req = urllib.request.Request(f"{self.base}/api/cases/{self.case}/fx/1/registration{path}",
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"X-Auth-Token": "tok", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_review_flow(self):
        # 1) first query: grid and automatic registration
        st, raw = self.call("")
        self.assertEqual(st, 200)
        info = json.loads(raw)
        self.assertTrue(info["ready"])
        self.assertIsNone(info["review"])
        nz, ny, nx = info["meta"]["shape"]
        f = info["meta"]["factor"]
        per = ny * f * nx * f + nz * nx * f + nz * ny * f

        # 2) slices: 3 BT + 3 EBRT. Applying a shift changes only the EBRT side
        idx = {"k": nz // 2, "j": ny // 2, "i": nx // 2}
        st, a = self.call("/slices", {"params": {"t": [0, 0, 0], "r": [0, 0, 0]}, **idx})
        self.assertEqual((st, len(a)), (200, per * 4))
        st, b = self.call("/slices", {"params": {"t": [8, 0, 0], "r": [0, 0, 0]}, **idx})
        a, b = np.frombuffer(a, "<i2"), np.frombuffer(b, "<i2")
        np.testing.assert_array_equal(a[:per], b[:per])
        self.assertGreater(np.abs(a[per:].astype(int) - b[per:]).max(), 0)
        self.assertEqual(self.call("/slices", {"params": {"t": [999, 0, 0]}, **idx})[0], 400)

        # 3) evaluation metrics
        st, raw = self.call("/metrics")
        self.assertEqual(st, 200)
        m0 = json.loads(raw)
        self.assertTrue(m0["structures"])
        for v in m0["structures"].values():
            self.assertEqual(set(v), {"dsc", "mda_mm", "hd95_mm", "centroid_mm"})

        # 4) approval: a reviewer name is required, and nothing is recomputed
        self.assertEqual(self.call("/save", {"action": "approve"})[0], 400)
        st, raw = self.call("/save", {"action": "approve", "reviewer": "tester"})
        self.assertEqual((st, json.loads(raw)["recompute"]), (200, False))
        self.assertEqual(json.loads(self.call("")[1])["review"]["status"], "approved")

        # 5) manual registration: rejected if 0, saved and recomputed if there is a value
        self.assertEqual(self.call("/save", {"action": "manual", "reviewer": "tester", "params": {"t": [0, 0, 0], "r": [0, 0, 0]}})[0], 400)
        st, raw = self.call("/save", {"action": "manual", "reviewer": "tester", "params": {"t": [6, 0, 0], "r": [0, 0, 0]}, "then_plan": False})
        self.assertEqual(st, 200, raw)
        self.assertTrue(json.loads(raw)["recompute"])
        self.assertEqual(self.wait("ready"), "ready")
        s = self.engine.session(self.case, 1)
        self.assertIsInstance(s.mapping, RigidMapping)
        self.assertEqual(s.registration["mode"], "manual")
        auto = np.asarray(s.registration["auto"]["matrix"])
        np.testing.assert_allclose(s.mapping.map_points(np.array([[6.0, 0, 0]])), RigidMapping(auto).map_points(np.zeros((1, 3))), atol=1e-6)
        ov = json.loads((self.engine.f(self.case, 1, "overview.json")).read_text("utf-8"))
        self.assertEqual(ov["registration"]["mode"], "manual")
        info = json.loads(self.call("")[1])
        self.assertEqual(info["review"]["params"]["t"], [6.0, 0.0, 0.0])
        self.assertEqual(self.engine.cases()[0]["fractions"][0]["reg_review"], "manual")
        m1 = json.loads(self.call("/metrics")[1])
        self.assertNotEqual(m1["key"], m0["key"])                 # the registration changed, so the metrics are recomputed too
        self.assertEqual(m1["mode"], "manual")

        # 6) clear the record: returns to the automatic registration and recomputes
        st, raw = self.call("/save", {"action": "reset", "then_plan": False})
        self.assertTrue(json.loads(raw)["recompute"])
        self.assertEqual(self.wait("ready"), "ready")
        self.assertNotEqual(self.engine.session(self.case, 1).registration.get("mode"), "manual")
        self.assertIsNone(json.loads(self.call("")[1])["review"])


if __name__ == "__main__":
    unittest.main()
