import unittest
import json
from pathlib import Path
import numpy as np
from planner import allocate, best_arm_policy, pseudo, split
from review import audit, choose_evidence

class PolicyTest(unittest.TestCase):
    def test_exact_budget_and_ties(self):
        out=allocate(np.ones(10),np.ones(10),np.arange(10)[::-1])
        self.assertEqual(out.tolist(),[0]*8+[1,1])
    def test_pick_incremental_not_response(self):
        p=np.array([[100,101,102],[0,0,20],[8,7,6],[1,2,3],[1,1,1]])
        self.assertEqual(best_arm_policy(p,np.arange(5)).tolist(),[0,2,0,0,0])
    def test_invalid_scores(self):
        with self.assertRaises(ValueError):allocate([float("nan")],[1],[0])
    def test_split_is_disjoint(self):
        parts=split(64000)
        self.assertEqual([len(p) for p in parts],[32000,16000,16000])
        self.assertEqual(len(set(np.concatenate(parts))),64000)
    def test_ipw_and_dr(self):
        p=np.array([1,1,0]); a=np.array([1,0,0]); y=np.array([3.,2.,1.])
        self.assertEqual(pseudo(p,a,y).tolist(),[9,0,3])
        np.testing.assert_equal(pseudo(p,a,y,np.ones((3,3))),[7,1,1])
    def test_identical_policy_zero_difference(self):
        p=np.array([1,2,0]);a=np.array([1,1,0]);y=np.array([3,4,2])
        np.testing.assert_equal(pseudo(p,a,y)-pseudo(p,a,y),0)

class ReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=json.loads(Path("results/benchmark.json").read_text())
    def test_gate_keeps_baseline(self):
        out=audit(self.report,.4,.05)
        self.assertEqual(out["policy"],self.report["selected_baseline"])
        self.assertFalse(out["challenger_gate_met"])
    def test_scenario_arithmetic(self):
        out=audit(self.report,.4,.05); u=out["evidence"]["E2"]["value"]["mean"]
        self.assertAlmostEqual(out["scenario"]["estimated_net_per_eligible"],.4*u-.2*.05)
    def test_invalid_assumptions(self):
        with self.assertRaises(ValueError): audit(self.report,1.2,.05)
        with self.assertRaises(ValueError): audit(self.report,.3,-1)
    def test_citation_gate(self):
        p=audit(self.report,.4,.05)
        self.assertEqual(choose_evidence(lambda _: '{"citations":["E1","E2","E3"]}',p)["status"],"needs_human_review")
        self.assertEqual(choose_evidence(lambda _: '{"citations":["E1","E2","invented"]}',p)["status"],"agent_abstained")
    def test_malformed_model_cannot_add_decisions(self):
        p=audit(self.report,.4,.05)
        for raw in ('null','[]','{"citations":["E1","E2","E3"],"decision":"launch"}',
                    '{"citations":["E1","E2","E3","E3"]}'):
            with self.subTest(raw=raw):
                out=choose_evidence(lambda _:raw,p)
                self.assertEqual(out,{"status":"agent_abstained","citations":[]})

    def test_custom_report_provenance_and_invalid_budget(self):
        out=audit(self.report,.4,.05,source="other.json")
        self.assertEqual(out["evidence"]["E2"]["source"].split("#")[0],"other.json")
        for b in (0,-1,1.1,float("nan")):
            with self.subTest(b=b):
                with self.assertRaises(ValueError):audit({**self.report,"contact_budget":b},.4,.05)

    def test_transport_abstains(self):
        def fail(_): raise OSError("offline")
        self.assertEqual(choose_evidence(fail,audit(self.report,.4,.05))["status"],"agent_abstained")
if __name__=="__main__": unittest.main()
