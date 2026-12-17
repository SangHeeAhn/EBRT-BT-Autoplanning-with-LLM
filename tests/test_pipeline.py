"""Verify the whole path with a synthetic phantom — loading, EBRT dose, voxel accumulation, registration, agent, guard."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brachyplan.optim.objectives import OptimizationProblem, StructureObjective
from brachyplan.optim.optimizer import check_gradient, optimize_dwell_times

from ebrtbt.agent import plan_fraction
from ebrtbt.agent.orchestrator import check
from ebrtbt.agent.vlm_eval import evaluate_plan_with_model
from ebrtbt.case import open_session, scan_dicom
from ebrtbt.config import load_config
from ebrtbt.ebrt import DoseVolume, load_ebrt
from ebrtbt.mapping import DisplacementFieldMapping, IdentityMapping, RigidMapping
from ebrtbt.registration import HAVE_SITK
from ebrtbt.voxel import VoxelAwareProblem, build_background, voxel_metrics

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from make_synthetic_case import make_case  # noqa: E402

QUIET = dict(log=lambda *a, **k: None)


class FakeResult:
    def __init__(self, payload, model="fake-model"):
        self._p, self.model = payload, model
        self.from_reasoning, self.elapsed_s = False, 0.01

    def json(self):
        return self._p


class FakeClient:
    """Stand-in for LM Studio. Records the messages received and returns a preset response."""

    def __init__(self, payload=None, fn=None):
        self.payload, self.fn = payload, fn
        self.calls, self.n_calls, self.timeout_s = [], 0, 1.0
        self.model = "fake-model"

    def available(self):
        return True

    def resolve_model(self):
        return self.model

    def chat(self, messages, json_schema=None, schema_name="", seed=None, **_):
        self.calls.append(messages)
        self.n_calls += 1
        return FakeResult(self.fn(messages) if self.fn else self.payload)


class SyntheticCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.uniform = make_case(root / "data" / "UNI001", boost=False, quiet=True)
        cls.boost = make_case(root / "data" / "BST001", boost=True, quiet=True)
        cls.work = root / "out"
        cls.cfg = load_config()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def session(self, case, fraction=2, registration="none", cfg=None):
        return open_session(case, cfg or self.cfg, fraction, registration=registration,
                            work_dir=self.work / Path(case).name, **QUIET)

    def truth_shift(self, case, fraction):
        t = json.loads((Path(case) / "case.json").read_text("utf-8"))["synthetic_truth"]
        return np.array(t["ebrt_shift_mm"]) - np.array(t["bt_shifts_mm"][f"fx{fraction}"])


class TestLoading(SyntheticCase):
    def test_session_and_course(self):
        s = self.session(self.uniform)
        self.assertEqual(s.course.n_delivered, 1)
        self.assertEqual(s.course.n_remaining, 4)
        self.assertIn("HR_CTV", s.course.delivered[0].metrics)
        self.assertEqual(len(s.fraction.ctx.plan.dwells), 18)
        # the synthetic initial plan was built to give HR-CTV D90 = 5.5 Gy
        self.assertAlmostEqual(s.fraction.evaluate(s.fraction.initial_t)["HR_CTV"]["D90_Gy"],
                               5.5, delta=0.25)

    def test_ebrt_dose_and_patient_dvh(self):
        files = scan_dicom(self.uniform / "ebrt")
        plan = load_ebrt(files)
        self.assertEqual(plan.phases[0].fractions, 25)
        centre = np.array([[12.0, -8.0, 30.0]])              # pelvis centre in EBRT coordinates
        self.assertAlmostEqual(float(plan.physical_at(centre)[0]), 45.0, delta=0.05)
        self.assertAlmostEqual(float(plan.eqd2_at(centre, 3.0)[0]), 43.2, delta=0.05)
        self.assertAlmostEqual(float(plan.eqd2_at(centre, 10.0)[0]), 44.25, delta=0.05)
        self.assertEqual(float(plan.physical_at(np.array([[5000.0, 0, 0]]))[0]), 0.0)
        # uniform phantom: the per-patient EBRT DVH metrics must equal the uniform-prescription assumption
        s = self.session(self.uniform)
        self.assertAlmostEqual(s.course.ebrt.metrics_eqd2["Rectum"]["D2cm3_Gy"], 43.2, delta=0.1)
        # boost phantom: rectum D2cm3 is higher than under the uniform assumption
        b = self.session(self.boost)
        self.assertGreater(b.course.ebrt.metrics_eqd2["Rectum"]["D2cm3_Gy"], 46.0)

    def test_missing_ebrt_falls_back_to_prescription(self):
        import shutil
        dst = Path(self.tmp.name) / "data" / "NOEBRT"
        shutil.copytree(self.uniform / "bt", dst / "bt")
        s = self.session(dst)
        self.assertIsNone(s.ebrt_plan)
        self.assertTrue(any("균일 가정" in n for n in s.notes))
        _, rep = check(s, s.fraction.initial_t)
        self.assertEqual(rep.basis, "prescription")


class TestVoxel(SyntheticCase):
    def test_uniform_ebrt_voxel_equals_dvh_sum(self):
        """If EBRT is uniform, voxel accumulation and the standard DVH summation must agree."""
        s = self.session(self.uniform, fraction=1)
        m = RigidMapping.from_translation(self.truth_shift(self.uniform, 1))
        bg = build_background(s.fraction.ctx, s.ebrt_plan, m, s.cfg)
        t = s.fraction.initial_t
        vox = voxel_metrics(s.fraction.ctx, t, bg, s.course, s.cfg)["metrics_eqd2"]
        _, rep = check(s, t)
        for key in ("HR_CTV.D90_Gy", "Rectum.D2cm3_Gy", "Bladder.D2cm3_Gy"):
            row = next(r for r in rep.rows if r.constraint.key == key)
            name, metric = key.split(".")
            self.assertAlmostEqual(vox[name][metric], row.projection.total, delta=0.15, msg=key)
            self.assertLessEqual(vox[name][metric + "_lo"], vox[name][metric] + 1e-9)
            self.assertGreaterEqual(vox[name][metric + "_hi"], vox[name][metric] - 1e-9)
        self.assertTrue(all(v >= 0.99 for v in bg.coverage.values()))

    def test_boost_raises_voxel_rectum_and_wrong_mapping_is_flagged(self):
        s = self.session(self.boost, fraction=1)
        m = RigidMapping.from_translation(self.truth_shift(self.boost, 1))
        bg = build_background(s.fraction.ctx, s.ebrt_plan, m, s.cfg)
        t = s.fraction.initial_t
        vox = voxel_metrics(s.fraction.ctx, t, bg, s.course, s.cfg)["metrics_eqd2"]
        _, rep = check(s, t)
        row = next(r for r in rep.rows if r.constraint.key == "Rectum.D2cm3_Gy")
        self.assertGreater(vox["Rectum"]["D2cm3_Gy"], row.projection.total + 0.5)
        far = RigidMapping.from_translation([900.0, 0.0, 0.0])          # outside the dose grid
        bad = build_background(s.fraction.ctx, s.ebrt_plan, far, s.cfg)
        self.assertTrue(bad.notes)

    def test_voxel_aware_problem(self):
        rng = np.random.default_rng(0)
        K = {"T": rng.random((6, 40)) * 0.2, "O": rng.random((6, 30)) * 0.1}
        def objs():
            return [StructureObjective("T", dose_min=6.0, weight_under=100.0),
                    StructureObjective("O", dose_max=3.0, weight_over=5.0)]
        ch = np.array([1, 1, 1, 2, 2, 2])
        base = OptimizationProblem(kernels=K, objectives=objs(), channel_of=ch, lam_smooth=0.05)
        same = VoxelAwareProblem(kernels=K, objectives=objs(), channel_of=ch, lam_smooth=0.05,
                                 voxel_dose_max={"O": np.full(30, 3.0)})
        t = rng.random(6) * 20
        self.assertAlmostEqual(base.value(t), same.value(t), places=9)
        np.testing.assert_allclose(base.value_and_grad(t)[1], same.value_and_grad(t)[1], atol=1e-9)
        vary = VoxelAwareProblem(kernels=K, objectives=objs(), channel_of=ch, lam_smooth=0.05,
                                 voxel_dose_max={"O": np.linspace(0.5, 4.0, 30)})
        self.assertLess(check_gradient(vary, t), 1e-5)
        self.assertEqual(vary._obj_by_name["O"].weight_over, 5.0)      # no side effects
        r = optimize_dwell_times(vary)
        self.assertLess(r.kkt_residual, 1e-3)
        vary.set_weights({"structures": {"O": {"dose_max": 6.0}}})     # 2x the scalar -> the upper limit is 2x too
        self.assertLess(vary.value(t), base.value(t) + 1e9)
        self.assertLess(check_gradient(vary, t), 1e-5)


class TestMapping(unittest.TestCase):
    def test_mappings(self):
        p = np.array([[1.0, 2.0, 3.0], [10.0, -5.0, 0.0]])
        np.testing.assert_allclose(IdentityMapping().map_points(p), p)
        np.testing.assert_allclose(RigidMapping.from_translation([1, 2, 3]).map_points(p), p + [1, 2, 3])
        field = np.zeros((5, 6, 7, 3), dtype=np.float32)
        field[..., 0] = 4.0
        field[..., 2] = np.arange(5)[:, None, None] * 2.0             # uz = z index * 2
        m = DisplacementFieldMapping(field, origin=[0, 0, 0], spacing=[2, 2, 2])
        q = m.map_points(np.array([[2.0, 2.0, 3.0]]))                  # z index 1.5 -> uz 3
        np.testing.assert_allclose(q, [[6.0, 2.0, 6.0]], atol=1e-5)
        np.testing.assert_allclose(DisplacementFieldMapping(
            np.zeros((4, 4, 4, 3)), [0, 0, 0], [1, 1, 1]).jacobian_determinant(), 1.0)
        self.assertAlmostEqual(float(m.jacobian_determinant().mean()), 2.0, places=5)  # 1 + duz/dz

    def test_dose_volume_sampling(self):
        arr = np.zeros((3, 3, 3))
        arr[1, 1, 1] = 8.0
        v = DoseVolume(arr, origin=np.zeros(3), spacing=np.array([2.0, 2.0, 2.0]))
        self.assertAlmostEqual(float(v.sample([[2, 2, 2]])[0]), 8.0)
        self.assertAlmostEqual(float(v.sample([[1, 2, 2]])[0]), 4.0)
        self.assertEqual(v.covers(np.array([[2, 2, 2], [99, 0, 0]])), 0.5)


@unittest.skipUnless(HAVE_SITK, "SimpleITK 없음")
class TestRegistration(SyntheticCase):
    def test_rigid_recovers_known_shift(self):
        s = self.session(self.uniform, fraction=1, registration="rigid")
        self.assertIsNotNone(s.mapping, s.notes)
        truth = self.truth_shift(self.uniform, 1)
        p = np.array([[0.0, 0.0, 0.0], [60.0, 20.0, 10.0], [-60.0, 10.0, -10.0]])
        got = (s.mapping.map_points(p) - p).mean(axis=0)
        np.testing.assert_allclose(got, truth, atol=3.0)
        self.assertIsNotNone(s.background)

    def test_deformable_improves_structure_overlap(self):
        s = self.session(self.boost, fraction=1, registration="dir")
        self.assertIsNotNone(s.mapping, s.notes)
        qa = s.registration["qa"]
        self.assertEqual(qa["jacobian"]["folding_pct"], 0.0)
        for name in ("Bladder", "Rectum"):
            r = qa["structures"][name]
            self.assertGreater(r["dsc"], 0.85, name)
            self.assertGreaterEqual(r["dsc"], r["dsc_rigid"] - 0.02, name)
        # a cache is created and is used on reopening
        self.assertTrue((self.work / "BST001" / "registration" / "fx1_to_ebrt.npz").is_file())
        again = self.session(self.boost, fraction=1, registration="dir")
        np.testing.assert_allclose(again.mapping.field, s.mapping.field)


class TestAgent(SyntheticCase):
    def test_rule_arm_passes_guard(self):
        s = self.session(self.uniform)
        o = plan_fraction(s, arm="rule", **QUIET)
        self.assertEqual(o.initial_guard.verdict, "reject")            # the initial plan falls short on D90
        self.assertEqual(o.status, "proposed")
        self.assertTrue(o.proposed_guard.passed)
        # the guard result must equal the value recomputed independently from the dwell times
        m, rep = check(s, o.proposed_t, o.initial_t)
        self.assertEqual(rep.verdict, o.proposed_guard.verdict)
        d90 = next(r for r in rep.rows if r.constraint.key == "HR_CTV.D90_Gy").projection.total
        self.assertGreater(d90, 85.0)
        self.assertLess(d90, 95.0)                                     # within the aim range after normalization
        json.dumps(o.to_json())                                        # serializable

    def test_text_and_vlm_arms_differ_only_by_images(self):
        payload = {"reasoning": "직장 여유가 있어 표적을 유지합니다.", "adjustments": [
            {"structure": "Rectum", "field": "weight_over", "value": 2.0}]}
        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2}})
        seen = {}
        for arm in ("text", "vlm"):
            s = self.session(self.uniform, cfg=cfg)
            client = FakeClient(payload)
            o = plan_fraction(s, arm=arm, client=client, clinical_context="FIGO IIB", **QUIET)
            self.assertEqual(o.model, "fake-model")
            self.assertTrue(client.calls, arm)
            user = client.calls[0][1]["content"]
            seen[arm] = user
            text = user if isinstance(user, str) else user[0]["text"]
            self.assertIn("검증 도구 결과", text)
            self.assertIn("FIGO IIB", text)
            self.assertTrue(o.proposed_guard is None or o.proposed_guard.passed)
        self.assertIsInstance(seen["text"], str)
        self.assertIsInstance(seen["vlm"], list)
        imgs = [c for c in seen["vlm"] if c["type"] == "image_url"]
        self.assertEqual(len(imgs), 2)
        self.assertTrue(imgs[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(seen["vlm"][0]["text"], seen["text"])         # the text is identical

    def test_plan_tools_are_offered_and_called(self):
        """Plan query tools: pre-queried results go into the prompt, and tools called by the model are executed and recorded."""
        import copy
        payload = {"reasoning": "직장 쪽 가중치를 올립니다.", "adjustments": [
            {"structure": "Rectum", "field": "weight_over", "value": 2.0}]}

        class ToolClient(FakeClient):
            def chat(self, messages, tools=None, **kw):
                self.calls.append(list(messages))
                self.n_calls += 1
                r = FakeResult(payload)
                asked = any(m.get("role") == "tool" for m in messages)
                r.content, r.tool_calls = "", ([] if not tools or asked else [
                    {"id": "c1", "type": "function", "function": {
                        "name": "try_adjustment",
                        "arguments": json.dumps({"adjustments": payload["adjustments"]})}},
                    {"id": "c2", "type": "function", "function": {"name": "no_such_tool", "arguments": ""}}])
                return r

        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2, "tools": True}})
        client = ToolClient()
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="text", client=client, **QUIET)
        first = client.calls[0]
        self.assertIn("계획 조회 도구", first[0]["content"])
        for part in ("도구가 미리 조회한 결과", "우선순위", "중요 지점", "가중치 민감도"):
            self.assertIn(part, first[1]["content"])
        self.assertTrue(o.tools["enabled"])
        self.assertGreaterEqual(o.tools["n_calls"], 2)
        self.assertEqual(o.tools["calls"][0]["tool"], "try_adjustment")
        self.assertIn("이 조정으로 다시 최적화하면", o.tools["calls"][0]["result"])
        self.assertIn("없는 도구", o.tools["calls"][1]["result"])
        tool_msgs = [m for c in client.calls for m in c if m.get("role") == "tool"]
        self.assertTrue(tool_msgs)
        self.assertGreater(sum(a["llm_proposals"] for a in o.attempts), 0)
        json.dumps(o.to_json())

        # a dry run does not change state
        from ebrtbt.agent.orchestrator import build_problem, target_normalizer
        from ebrtbt.agent.plan_tools import PlanToolbox
        from ebrtbt.budget import fraction_goals
        s = self.session(self.uniform, cfg=cfg)
        goals, _ = fraction_goals(cfg, s.course, s.basis, set(s.fraction.ctx.masks))
        problem = build_problem(s, goals, False)
        tb = PlanToolbox(s, problem, goals, target_normalizer(s, goals))
        s.fraction.evaluate(s.fraction.initial_t)
        before, last = copy.deepcopy(problem.get_weights()), s.fraction.last_t.copy()
        self.assertIn("판정", tb.call("try_adjustment", {"adjustments": payload["adjustments"]}))
        tb.digest()
        self.assertEqual(problem.get_weights(), before)
        self.assertTrue(np.array_equal(s.fraction.last_t, last))

    def test_plan_tools_fall_back_when_server_rejects_tools(self):
        from brachyplan.agent.lm_client import LMStudioError
        payload = {"reasoning": "직장 쪽 가중치를 올립니다.", "adjustments": [
            {"structure": "Rectum", "field": "weight_over", "value": 2.0}]}

        class NoToolClient(FakeClient):
            def chat(self, messages, tools=None, **kw):
                if tools:
                    raise LMStudioError("HTTP 400 tools not supported")
                return super().chat(messages, **kw)

        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2, "tools": True}})
        client = NoToolClient(payload)
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="text", client=client, **QUIET)
        self.assertTrue(o.tools["unsupported"])
        self.assertEqual(o.tools["n_calls"], 0)
        self.assertGreater(sum(a["llm_proposals"] for a in o.attempts), 0)     # model proposals are still received without tools
        self.assertTrue(any("도구 호출을 받지 않아" in n for n in o.notes))

    def test_tools_off_leaves_prompt_unchanged(self):
        payload = {"reasoning": "직장 쪽 가중치를 올립니다.", "adjustments": [
            {"structure": "Rectum", "field": "weight_over", "value": 2.0}]}
        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2}})
        client = FakeClient(payload)
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="text", client=client, **QUIET)
        self.assertNotIn("도구가 미리 조회한 결과", client.calls[0][1]["content"])
        self.assertNotIn("계획 조회 도구", client.calls[0][0]["content"])
        self.assertEqual(o.tools, {})

    def test_sent_images_are_recorded_per_call(self):
        """Keep the images sent to the model as is, in call order (the "images the model saw" view in the UI)."""
        import base64
        payload = {"reasoning": "직장 여유가 있어 표적을 유지합니다.", "adjustments": [
            {"structure": "Rectum", "field": "weight_over", "value": 2.0}]}
        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2}})
        client = FakeClient(payload)
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="vlm", client=client,
                          keep_sent_images=True, **QUIET)
        self.assertEqual(len(o.sent_images), len(client.calls))
        self.assertEqual([x["call"] for x in o.sent_images], list(range(1, len(client.calls) + 1)))
        for x, call in zip(o.sent_images, client.calls):
            urls = [c["image_url"]["url"] for c in call[1]["content"] if c["type"] == "image_url"]
            sent = [base64.b64decode(u.split(",", 1)[1]) for u in urls]
            self.assertEqual(sent, [x["slices"], x["dvh"]])            # byte-identical to what was sent
        self.assertNotIn("sent_images", o.to_json())                   # images are not put into the json
        client = FakeClient(payload)                                   # by default nothing is accumulated
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="vlm", client=client, **QUIET)
        self.assertEqual(o.sent_images, [])

    def test_hallucinated_numbers_are_counted(self):
        payload = {"reasoning": "방광 D2cm3가 123.4 Gy라서 가중치를 올립니다.", "adjustments": [
            {"structure": "Bladder", "field": "weight_over", "value": 2.0}]}
        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 2}})
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="text",
                          client=FakeClient(payload), **QUIET)
        self.assertGreaterEqual(o.audit["n_unmatched"], 1)
        self.assertIn(123.4, o.audit["unmatched"])

    def test_destructive_model_cannot_get_past_guard(self):
        """Even if the model only makes proposals that give up the target, a violating plan never reaches the 'presented' state."""
        payload = {"reasoning": "표적 가중치를 없앱니다.", "adjustments": [
            {"structure": "HR_CTV", "field": "weight_under", "value": 0.0},
            {"structure": "HR_CTV", "field": "dose_min", "value": 0.0}]}
        cfg = load_config(overrides={"agent": {"target_score": 200.0, "max_iter": 3}})
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="text",
                          client=FakeClient(payload), **QUIET)
        if o.status == "proposed":
            self.assertTrue(o.proposed_guard.passed)
        else:
            self.assertIsNone(o.proposed_t)

    def test_infeasible_case_is_handed_to_physician(self):
        cfg = load_config(overrides={"constraints": [
            {"structure": "HR_CTV", "metric": "D90_Gy", "kind": "min", "aim": 90.0,
             "limit": 85.0, "type": "target"},
            {"structure": "Bladder", "metric": "D2cm3_Gy", "kind": "max", "aim": 80.0,
             "limit": 90.0, "type": "oar"},
            {"structure": "Rectum", "metric": "D2cm3_Gy", "kind": "max", "aim": 44.0,
             "limit": 46.0, "type": "oar"}],
            "agent": {"max_guard_retries": 0, "max_iter": 3}})
        o = plan_fraction(self.session(self.uniform, cfg=cfg), arm="rule", **QUIET)
        self.assertEqual(o.status, "infeasible")
        self.assertIsNone(o.proposed_t)
        names = [x["name"] for x in o.feasibility["options"]]
        self.assertEqual(names, ["표적 우선", "OAR 우선"])
        a, b = o.feasibility["options"]
        self.assertTrue(any("Rectum" in r for r in a["guard"]["reasons"]))
        self.assertTrue(any("HR_CTV" in r for r in b["guard"]["reasons"]))

    def test_vlm_evaluator_scoring(self):
        s = self.session(self.uniform)
        t = s.fraction.initial_t
        _, rep = check(s, t)
        truth = [{"constraint": r.constraint.key, "status": r.status,
                  "value_gy": r.projection.current_physical}
                 for r in rep.rows if r.projection is not None]
        res = evaluate_plan_with_model(s, t, FakeClient({"judgements": truth, "overall": rep.verdict}),
                                       mode="both")
        self.assertEqual(res["agreement"], 1.0)
        self.assertAlmostEqual(res["value_mae_gy"], 0.0, places=9)
        self.assertEqual(res["limit_violation"], {"tp": 1, "fp": 0, "fn": 0})
        wrong = [dict(j, status="ok") for j in truth]
        res = evaluate_plan_with_model(s, t, FakeClient({"judgements": wrong, "overall": "pass"}),
                                       mode="text")
        self.assertLess(res["agreement"], 1.0)
        self.assertEqual(res["limit_violation"]["fn"], 1)


if __name__ == "__main__":
    unittest.main()
