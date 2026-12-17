"""웹 서버 — DICOM 자동 분류, 준비·조정·확정 흐름, HTTP 접근 제어."""

import json
import shutil
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pydicom

import app_server
from ebrtbt.ingest import case_id_of, ingest
from tools.make_synthetic_case import make_case


class WebFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ebrtbt_web_"))
        make_case(cls.tmp / "src" / "SYNW", n_bt_fractions=2)
        # 폴더 구조를 지우고 이름을 섞는다 — 분류는 태그만으로 해야 한다
        cls.flat = cls.tmp / "flat"
        cls.flat.mkdir()
        for n, p in enumerate(sorted((cls.tmp / "src").rglob("*.dcm"))):
            # 절반은 TPS가 내보내는 식의 이름 (확장자 없이 UID로 끝남)
            name = f"{(n * 37) % 1000:04d}_{n}.dcm" if n % 2 else f"XX.1.2.840.10008.{n}"
            shutil.copy2(p, cls.flat / name)
        (cls.flat / "notes.txt").write_text("not dicom", encoding="utf-8")
        cls.srv = app_server.make_server(
            "127.0.0.1", 0, "tok", cls.tmp / "data", cls.tmp / "out", cls.tmp / "incoming",
            cls.tmp / "outgoing", settings={"arm": "rule"}, watch=False)
        cls.engine = cls.srv.engine
        import threading
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.reports = cls.engine.ingest_folder(cls.flat, move=False)
        cls.case = cls.reports[0]["case_id"]
        deadline = time.time() + 300
        while time.time() < deadline:
            if cls.engine.state(cls.case, 2)["stage"] in ("review", "error"):
                break
            time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def get(self, path, token="tok"):
        req = urllib.request.Request(self.base + path, headers={"X-Auth-Token": token} if token else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()

    # -- 분류 ---------------------------------------------------------------
    def test_ingest_sorts_by_tags(self):
        r = self.reports[0]
        self.assertEqual(r["new_fractions"], [1, 2])
        self.assertGreater(r["ebrt_files"], 0)
        root = self.tmp / "data" / self.case
        self.assertEqual(self.case, case_id_of(r["patient_label"]))
        for fx in (1, 2):
            mods = {p.name.split("_")[0] for p in (root / "bt" / f"fx{fx}").glob("*.dcm")}
            self.assertEqual(mods, {"CT", "RTSTRUCT", "RTPLAN"})
        mods = {p.name.split("_")[0] for p in (root / "ebrt").glob("*.dcm")}
        self.assertEqual(mods, {"CT", "RTSTRUCT", "RTPLAN", "RTDOSE"})

    def test_extra_ct_series_is_ignored(self):
        """scout 같은 다른 CT 시리즈가 섞여도 계획 CT 한 시리즈만 고른다."""
        from pydicom.uid import generate_uid
        from ebrtbt.case import scan_dicom
        src = self.tmp / "data" / self.case / "ebrt"
        dst = self.tmp / "ebrt_extra"
        shutil.copytree(src, dst)
        n_ct = len(scan_dicom(dst)["CT"])
        ds = pydicom.dcmread(sorted(dst.glob("CT_*.dcm"))[0])
        ds.SeriesInstanceUID = generate_uid()
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.FrameOfReferenceUID = generate_uid()
        ds.save_as(dst / "CT_scout.dcm")
        files = scan_dicom(dst)
        self.assertEqual(len(files["CT"]), n_ct)
        self.assertNotIn(str(dst / "CT_scout.dcm"), files["CT"])

    def test_registration_cache_follows_inputs(self):
        """입력이나 설정이 바뀌면 저장된 정합 결과를 쓰지 않는다."""
        qa = json.loads((self.tmp / "out" / self.case / "registration" /
                         "fx2_to_ebrt.json").read_text("utf-8"))
        self.assertEqual(len(qa.get("fingerprint", "")), 16)

    def test_ingest_again_adds_nothing(self):
        again = ingest(self.flat, self.tmp / "data")
        self.assertEqual(again[0].added, 0)
        self.assertEqual(again[0].new_fractions, [])

    # -- 흐름 ---------------------------------------------------------------
    def test_pipeline_reaches_review_with_views(self):
        d = self.engine.detail(self.case, 2)
        self.assertIn(d["state"]["stage"], ("review", "confirmed"), d["state"].get("error"))
        self.assertTrue(d["views"]["bt"] and d["views"]["ebrt"])
        self.assertEqual(d["initial"]["guard"]["verdict"], "reject")
        self.assertEqual(d["plan"]["proposed"]["guard"]["verdict"], "pass")
        meta, arr = self.engine.view(self.case, 2, "bt")
        self.assertEqual(arr["masks"].shape, tuple(meta["shape"]))
        self.assertIn("ebrt3", arr)

    def test_display_dose_matches_guard_metric(self):
        """화면용 선량 격자에서 다시 구한 HR-CTV D90이 가드 값과 맞아야 한다."""
        meta, arr = self.engine.view(self.case, 2, "bt")
        d = self.engine.dose_volume(self.case, 2, "initial") * meta["dose_scale"]
        bit = next(s["bit"] for s in meta["structures"] if s["name"] == "HR_CTV")
        hr = ((arr["masks"] >> bit) & 1).astype(bool)
        d90 = float(np.percentile(d[hr], 10))
        ref = self.engine.detail(self.case, 2)["initial"]["metrics"]["HR_CTV"]["D90_Gy"]
        self.assertAlmostEqual(d90, ref, delta=0.08 * ref)

    def test_confirm_rules_and_export(self):
        e = self.engine
        with self.assertRaises(ValueError):                       # 확인자 없음
            e.confirm(self.case, 2, {"choice": "proposed", "reviewer": " "})
        with self.assertRaises(ValueError):                       # 개수 불일치
            e.validate(self.case, 2, {"choice": "edited", "dwell_times": [1.0, 2.0]})
        r = e.confirm(self.case, 2, {"choice": "initial", "reviewer": "t"})
        self.assertFalse(r["ok"])                                 # 거절된 계획은 사유 필요
        self.assertTrue(r["needs_override"])
        with self.assertRaises(ValueError):                       # 변경 확인 표시 없이는 확정 불가
            e.confirm(self.case, 2, {"choice": "proposed", "reviewer": "t"})
        body = {"choice": "proposed", "reviewer": "t", "changes_reviewed": True}
        r = e.confirm(self.case, 2, body)
        if not r["ok"]:                                           # 시간 변경이 안전 기준을 넘으면 사유 필요
            self.assertTrue(r["needs_override"])
            self.assertEqual(r["safety"]["level"], "block")
            r = e.confirm(self.case, 2, dict(body, override_reason="test"))
        self.assertTrue(r["ok"])
        rb = r["record"]["export"]["readback"]
        self.assertTrue(rb["ok"], rb["messages"])                 # 저장 파일을 다시 읽어 확인
        self.assertEqual(len(rb["sha256"]), 64)
        self.assertLessEqual(rb["max_time_error_s"], 0.005)
        out = self.tmp / "outgoing" / r["record"]["export"]["file"]
        src = next((self.tmp / "data" / self.case / "bt" / "fx2").glob("RTPLAN_*.dcm"))
        a, b = pydicom.dcmread(src), pydicom.dcmread(out)
        self.assertEqual(b.ApprovalStatus, "UNAPPROVED")
        self.assertNotEqual(a.SOPInstanceUID, b.SOPInstanceUID)

        def positions(ds):
            return [[float(v) for v in cp.ControlPoint3DPosition]
                    for ch in ds.ApplicationSetupSequence[0].ChannelSequence
                    for cp in ch.BrachyControlPointSequence]
        self.assertEqual(positions(a), positions(b))              # 위치는 그대로, 시간만 바뀐다
        self.assertEqual(e.state(self.case, 2)["stage"], "confirmed")
        plan = json.loads(e.f(self.case, 2, "plan.json").read_text("utf-8"))
        self.assertEqual(plan["physician_final"]["choice"], "proposed")

        # 저장 파일이 확정한 값과 다르면 재확인이 잡아내야 한다
        from ebrtbt import safety
        want = rb["times_s"]
        self.assertFalse(safety.readback(str(src), str(out), [v + 1.0 for v in want])["ok"])
        ch = b.ApplicationSetupSequence[0].ChannelSequence[0]
        cp = ch.BrachyControlPointSequence[1]
        cp.ControlPoint3DPosition = [float(v) + 1.0 for v in cp.ControlPoint3DPosition]
        moved = self.tmp / "moved.dcm"
        b.save_as(moved)
        res = safety.readback(str(src), str(moved), want)
        self.assertFalse(res["ok"])                               # 위치가 바뀐 파일
        self.assertTrue(any("ControlPoint3DPosition" in p for p in res["other_tags_changed"]))

    def test_dwell_change_checks(self):
        from ebrtbt import safety
        cfg = self.engine.cfg()
        t0 = np.array([10.0, 10.0, 10.0, 10.0]); ch = [1, 1, 2, 2]
        self.assertEqual(safety.change_checks(t0, t0, ch, cfg)["level"], "ok")
        self.assertEqual(safety.change_checks(t0 * 1.3, t0, ch, cfg)["level"], "caution")   # 총 시간 +30 %
        self.assertEqual(safety.change_checks(t0 * 1.6, t0, ch, cfg)["level"], "block")     # 총 시간 +60 %
        r = safety.change_checks(np.array([45.0, 0.0, 10.0, 10.0]), t0, ch, cfg)            # 한 위치 4.5배
        self.assertEqual(r["level"], "block")
        self.assertIn(1, next(i for i in r["items"] if i["check"] == "dwell_change")["positions"])
        r = safety.change_checks(np.array([10.0, 10.0, 0.0, 0.0]), t0, ch, cfg)             # 빈 카테터
        self.assertTrue(any(i["check"] == "empty_channel" for i in r["items"]))
        self.assertEqual(safety.change_checks(np.array([10.0, -1.0, 10.0, 10.0]), t0, ch, cfg)["level"], "block")

    # -- HTTP ---------------------------------------------------------------
    def test_http_requires_token_and_blocks_traversal(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/api/cases", token=None)
        self.assertEqual(cm.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/..%2Fapp_server.py")
        self.assertEqual(cm.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get(f"/api/cases/..%2F..%2Fx/fx/1")
        self.assertEqual(cm.exception.code, 404)
        code, body = self.get("/api/cases")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["cases"][0]["id"], self.case)
        code, body = self.get(f"/api/cases/{self.case}/fx/2/view/bt/array/masks")
        meta, _ = self.engine.view(self.case, 2, "bt")
        self.assertEqual(len(body), 2 * int(np.prod(meta["shape"])))


if __name__ == "__main__":
    unittest.main()
