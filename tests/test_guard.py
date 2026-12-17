"""EQD2, summation, budget, guard — verified with hand calculations and boundary values (no DICOM needed)."""

import unittest

import numpy as np

from ebrtbt.accumulate import project
from ebrtbt.agent.audit import known_values, numeric_audit
from ebrtbt.budget import fraction_goals
from ebrtbt.config import load_config
from ebrtbt.course import Course, EbrtInfo, EbrtPhaseRx, FractionRecord
from ebrtbt.eqd2 import eqd2, eqd2_fractionated, eqd2_single, physical_per_fraction
from ebrtbt.guard import validate_plan


def course(planned=4, delivered=(), ebrt=(45.0, 25), ebrt_metrics=None):
    return Course(ebrt=EbrtInfo(phases=[EbrtPhaseRx(*ebrt)], metrics_eqd2=ebrt_metrics or {}),
                  planned_fractions=planned, delivered=list(delivered))


def per_fx(total, ebrt_eqd2, n, ab):
    return float(physical_per_fraction(total - ebrt_eqd2, n, ab))


GOOD = {"HR_CTV": {"D90_Gy": 7.5, "D98_Gy": 6.5}, "Bladder": {"D2cm3_Gy": 4.0},
        "Rectum": {"D2cm3_Gy": 3.0}}


class TestEqd2(unittest.TestCase):
    def test_hand_values(self):
        # 45 Gy / 25 fx: a/b=3 -> 45*(1.8+3)/5 = 43.2, a/b=10 -> 45*11.8/12 = 44.25
        self.assertAlmostEqual(eqd2_fractionated(45.0, 25, 3.0), 43.2, places=10)
        self.assertAlmostEqual(eqd2_fractionated(45.0, 25, 10.0), 44.25, places=10)
        # 7 Gy x 1: a/b=10 -> 7*17/12
        self.assertAlmostEqual(eqd2_single(7.0, 10.0), 7.0 * 17.0 / 12.0, places=10)
        self.assertAlmostEqual(eqd2(28.0, 7.0, 10.0), 4 * eqd2_single(7.0, 10.0), places=10)

    def test_inverse_roundtrip(self):
        for ab in (3.0, 10.0):
            for n in (1, 3, 5):
                for d in (0.5, 3.0, 7.0, 12.0):
                    budget = n * eqd2_single(d, ab)
                    self.assertAlmostEqual(physical_per_fraction(budget, n, ab), d, places=9)
        self.assertEqual(physical_per_fraction(-5.0, 3, 3.0), 0.0)

    def test_arrays(self):
        D = np.array([0.0, 45.0, 57.5])
        out = eqd2_fractionated(D, 25, 3.0)
        self.assertEqual(out.shape, (3,))
        self.assertAlmostEqual(out[2], 57.5 * (2.3 + 3) / 5, places=10)   # SIB: per-voxel d = D/n
        back = physical_per_fraction(np.array([10.0, -1.0]), 2, 3.0)
        self.assertEqual(back[1], 0.0)


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def _rectum(self, total):
        m = {k: dict(v) for k, v in GOOD.items()}
        m["Rectum"]["D2cm3_Gy"] = per_fx(total, 43.2, 4, 3.0)
        return validate_plan(m, course(), self.cfg)

    def row(self, report, key):
        return next(r for r in report.rows if r.constraint.key == key)

    def test_rectum_limit_boundary(self):
        r = self._rectum(74.9)
        self.assertEqual(self.row(r, "Rectum.D2cm3_Gy").status, "warn_aim")
        self.assertTrue(r.passed)
        r = self._rectum(75.1)
        self.assertEqual(self.row(r, "Rectum.D2cm3_Gy").status, "reject_limit")
        self.assertEqual(r.verdict, "reject")
        self.assertAlmostEqual(self.row(r, "Rectum.D2cm3_Gy").projection.total, 75.1, places=6)

    def test_strict_inequality_at_limit(self):
        # It is "< 75 Gy", so exactly 75.0 does not pass
        m = {k: dict(v) for k, v in GOOD.items()}
        report = validate_plan(m, course(), self.cfg)
        row = self.row(report, "Rectum.D2cm3_Gy")
        from ebrtbt.guard import classify
        self.assertEqual(classify(row.constraint, 75.0)[0], "reject_limit")
        self.assertEqual(classify(row.constraint, 65.0)[0], "warn_aim")
        self.assertEqual(classify(row.constraint, 64.99)[0], "ok")

    def test_target_aim_limit_and_upper_aim(self):
        from ebrtbt.guard import classify
        c = next(c for c in self.cfg.constraints if c.key == "HR_CTV.D90_Gy")
        self.assertEqual(classify(c, 84.9)[0], "reject_limit")
        self.assertEqual(classify(c, 85.0)[0], "reject_limit")
        self.assertEqual(classify(c, 88.0)[0], "warn_aim")
        self.assertEqual(classify(c, 92.0)[0], "ok")
        self.assertEqual(classify(c, 96.0)[0], "warn_aim")       # aim upper bound < 95

    def test_pass_and_missing_required(self):
        m = {"HR_CTV": {"D90_Gy": per_fx(92.0, 44.25, 4, 10.0), "D98_Gy": 6.5},
             "Bladder": {"D2cm3_Gy": 4.0}, "Rectum": {"D2cm3_Gy": 3.0}}
        self.assertEqual(validate_plan(m, course(), self.cfg).verdict, "pass")
        del m["Rectum"]
        r = validate_plan(m, course(), self.cfg)
        self.assertEqual(r.verdict, "reject")
        self.assertTrue(any("Rectum" in x for x in r.reasons))

    def test_projection_with_delivered_fractions(self):
        done = [FractionRecord(1, {"Rectum": {"D2cm3_Gy": 4.0}}),
                FractionRecord(2, {"Rectum": {"D2cm3_Gy": 3.0}})]
        crs = course(planned=5, delivered=done)
        c = next(c for c in self.cfg.constraints if c.key == "Rectum.D2cm3_Gy")
        p = project(c, crs, {"Rectum": {"D2cm3_Gy": 3.5}}, "prescription")
        expect = 43.2 + 4.0 * 7 / 5 + 3.0 * 6 / 5 + 3 * (3.5 * 6.5 / 5)
        self.assertEqual(p.n_remaining, 3)
        self.assertAlmostEqual(p.total, expect, places=9)

    def test_missing_delivered_metric_uses_current(self):
        crs = course(planned=4, delivered=[FractionRecord(1, {})])
        c = next(c for c in self.cfg.constraints if c.key == "Rectum.D2cm3_Gy")
        p = project(c, crs, {"Rectum": {"D2cm3_Gy": 3.0}}, "prescription")
        self.assertEqual(p.assumed_fractions, [1])
        self.assertAlmostEqual(p.total, 43.2 + 4 * (3.0 * 6 / 5), places=9)

    def test_patient_dvh_basis(self):
        crs = course(ebrt_metrics={"Rectum": {"D2cm3_Gy": 50.0}})
        c = next(c for c in self.cfg.constraints if c.key == "Rectum.D2cm3_Gy")
        a = project(c, crs, GOOD, "prescription")
        b = project(c, crs, GOOD, "patient_dvh")
        self.assertAlmostEqual(b.total - a.total, 50.0 - 43.2, places=9)
        # Targets have no patient-specific value, so it falls back to the prescription
        t = next(c for c in self.cfg.constraints if c.key == "HR_CTV.D90_Gy")
        self.assertEqual(project(t, crs, GOOD, "patient_dvh").ebrt_basis, "prescription")

    def test_config_hash_tracks_constraints(self):
        other = load_config(overrides={"constraints": [
            {"structure": "Rectum", "metric": "D2cm3_Gy", "kind": "max",
             "aim": 60.0, "limit": 70.0, "type": "oar"}]})
        self.assertNotEqual(self.cfg.constraint_hash, other.constraint_hash)
        self.assertEqual(self.cfg.constraint_hash, load_config().constraint_hash)
        self.assertEqual(validate_plan(GOOD, course(), self.cfg).config_hash,
                         self.cfg.constraint_hash)

    def test_institution_check(self):
        cfg = load_config(overrides={"institution_checks": {"max_dwell_time_s": 30.0}})
        m = {"HR_CTV": {"D90_Gy": per_fx(92.0, 44.25, 4, 10.0), "D98_Gy": 6.5},
             "Bladder": {"D2cm3_Gy": 4.0}, "Rectum": {"D2cm3_Gy": 3.0}}
        self.assertEqual(validate_plan(m, course(), cfg, dwell_times=[10, 29.0]).verdict, "pass")
        r = validate_plan(m, course(), cfg, dwell_times=[10, 31.0])
        self.assertEqual(r.verdict, "reject")

    def test_table_renders(self):
        txt = validate_plan(GOOD, course(), self.cfg).table()
        self.assertIn("HR_CTV D90", txt)
        self.assertIn(self.cfg.constraint_hash, txt)


class TestBudget(unittest.TestCase):
    def test_plan_at_budget_hits_target(self):
        cfg = load_config(overrides={"agent": {"limit_margin_gy": 0.0}})
        crs = course(planned=5, delivered=[FractionRecord(1, {"Rectum": {"D2cm3_Gy": 4.0},
                                                             "HR_CTV": {"D90_Gy": 7.0}})])
        goals, rows = fraction_goals(cfg, crs)
        g = next(g for g in goals if g.structure == "Rectum" and g.hard)
        c = next(c for c in cfg.constraints if c.key == "Rectum.D2cm3_Gy")
        p = project(c, crs, {"Rectum": {"D2cm3_Gy": g.limit}}, "prescription")
        self.assertAlmostEqual(p.total, 75.0, places=2)
        g = next(g for g in goals if g.structure == "HR_CTV" and g.metric == "D90_Gy" and not g.hard)
        c = next(c for c in cfg.constraints if c.key == "HR_CTV.D90_Gy")
        p = project(c, crs, {"HR_CTV": {"D90_Gy": g.limit}}, "prescription")
        self.assertAlmostEqual(p.total, 90.0, places=2)

    def test_margin_moves_limit_inward(self):
        cfg = load_config(overrides={"agent": {"limit_margin_gy": 0.5}})
        goals, _ = fraction_goals(cfg, course())
        g = next(g for g in goals if g.structure == "Rectum" and g.hard)
        c = next(c for c in cfg.constraints if c.key == "Rectum.D2cm3_Gy")
        p = project(c, course(), {"Rectum": {"D2cm3_Gy": g.limit}}, "prescription")
        self.assertAlmostEqual(p.total, 74.5, places=2)
        self.assertTrue(validate_plan({**GOOD, "Rectum": {"D2cm3_Gy": g.limit}},
                                      course(), cfg).passed)

    def test_exhausted_budget(self):
        crs = course(planned=3, delivered=[FractionRecord(1, {"Rectum": {"D2cm3_Gy": 9.0}}),
                                           FractionRecord(2, {"Rectum": {"D2cm3_Gy": 9.0}})])
        goals, rows = fraction_goals(load_config(), crs)
        g = next(g for g in goals if g.structure == "Rectum" and g.hard)
        self.assertEqual(g.limit, 0.0)
        row = next(r for r in rows if r["structure"] == "Rectum")
        self.assertEqual(row["limit_note"], "여유 소진")

    def test_structure_filter_and_point_metrics_excluded(self):
        goals, _ = fraction_goals(load_config(), course(), available_structures={"HR_CTV", "Rectum"})
        self.assertEqual({g.structure for g in goals}, {"HR_CTV", "Rectum"})
        self.assertFalse(any(g.metric == "point_Gy" for g in goals))


class TestAudit(unittest.TestCase):
    def test_numeric_audit(self):
        known = known_values({"a": 74.93, "b": [5.32]}, "Rectum 64.1 Gy")
        ok = numeric_audit("직장 D2cm3가 74.9 Gy로 limit에 가깝고 표적은 5.32 Gy입니다.", known)
        self.assertEqual(ok["n_numbers"], 2)
        self.assertEqual(ok["n_unmatched"], 0)
        bad = numeric_audit("방광은 81.7 Gy이므로 낮춰야 합니다.", known)
        self.assertEqual(bad["unmatched"], [81.7])
        self.assertEqual(numeric_audit("숫자 없음", known)["hallucination_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
