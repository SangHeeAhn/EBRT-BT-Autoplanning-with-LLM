"""3D-CRT prone-position EBRT — reading CT / dose with flipped orientation, and bone-based registration."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ebrtbt import registration as reg
from ebrtbt.case import open_session, scan_dicom
from ebrtbt.config import load_config
from ebrtbt.ebrt import is_prone, load_ebrt
from tools.make_synthetic_case import make_case


class ProneCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ebrtbt_prone_"))
        make_case(cls.tmp / "SYNPRN", n_bt_fractions=1, technique="3D-CRT", prone=True, quiet=True)
        make_case(cls.tmp / "SYNSUP", n_bt_fractions=1, technique="VMAT", prone=False, quiet=True)
        cls.session = open_session(cls.tmp / "SYNPRN", load_config(), 1,
                                   work_dir=cls.tmp / "out", log=lambda *a, **k: None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_technique_and_position_are_read(self):
        p = self.session.ebrt_plan
        self.assertEqual((p.technique, p.position), ("3D-CRT", "HFP"))
        self.assertTrue(is_prone(p.position))
        s = load_ebrt(scan_dicom(self.tmp / "SYNSUP" / "ebrt"))
        self.assertEqual((s.technique, s.position), ("VMAT", "HFS"))
        self.assertFalse(is_prone(s.position))

    def test_flipped_dose_grid_reads_the_same_as_supine(self):
        """An RTDOSE written in HFP orientation with the same dose must give the same values in patient coordinates."""
        a = self.session.ebrt_plan
        b = load_ebrt(scan_dicom(self.tmp / "SYNSUP" / "ebrt"))
        rng = np.random.default_rng(0)
        pts = np.array([12.0, -8.0, 30.0]) + rng.uniform(-60, 60, size=(400, 3))
        np.testing.assert_allclose(a.physical_at(pts), b.physical_at(pts), atol=0.02)

    def test_posture_difference_switches_to_bone_rigid(self):
        qa = self.session.registration["qa"]
        self.assertTrue(qa["posture"]["differs"])
        self.assertEqual(qa["rigid_metric"], "bone")
        self.assertGreater(qa["rigid"]["bone_dsc"], 0.85)
        self.assertEqual(qa["jacobian"]["folding_pct"], 0.0)
        self.assertTrue(any("자세가 다릅니다" in n for n in self.session.notes))
        self.assertGreaterEqual(self.session.background.sigma_mm, 5.0)

    def test_bone_rigid_recovers_pelvic_tilt(self):
        """Register a CT whose pelvis is tilted 10 degrees and shifted, using bone only, without structures."""
        sitk = reg.sitk
        fixed = reg.read_ct(scan_dicom(self.tmp / "SYNPRN" / "bt" / "fx1", recursive=False)["CT"])
        centre = np.array(fixed.TransformContinuousIndexToPhysicalPoint(
            [(v - 1) / 2 for v in fixed.GetSize()]))
        truth = sitk.Euler3DTransform()          # point on the moving grid -> point in the fixed image
        truth.SetCenter([float(v) for v in centre])
        truth.SetRotation(float(np.deg2rad(10.0)), 0.0, 0.0)
        truth.SetTranslation([6.0, -9.0, 12.0])
        moving = sitk.Resample(fixed, fixed, truth, sitk.sitkLinear, -1000.0)
        cfg = dict(load_config().section("registration"), mode="rigid")
        roi = centre + np.array([[-40, -40, -40], [40, 40, 40]], dtype=float)
        res = reg.register_images(fixed, moving, cfg, roi_points_mm=roi,
                                  fixed_position="HFS", moving_position="HFP",
                                  log=lambda *a, **k: None)
        self.assertEqual(res.qa["rigid_metric"], "bone")
        rng = np.random.default_rng(1)
        pts = centre + rng.uniform(-40, 40, size=(200, 3))
        want = np.array([truth.GetInverse().TransformPoint([float(v) for v in p]) for p in pts])
        err = np.linalg.norm(res.mapping.map_points(pts) - want, axis=1)
        self.assertLess(float(err.mean()), 3.0, f"mean {err.mean():.1f} mm, max {err.max():.1f} mm")
        self.assertAlmostEqual(abs(res.qa["rigid"]["rotation_deg"][0]), 10.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
