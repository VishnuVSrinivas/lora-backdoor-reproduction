"""Synthetic fixtures test software contracts, never model effectiveness."""
import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from pilot.common import load, save, config, verify, digest, read_jsonl
from pilot.data import prepare
from pilot.features import descriptor, extract, PROJECTIONS
from pilot.detector import fit_predict, score
from pilot.analysis import analyze, decide

REPO = Path(__file__).resolve().parents[1]


class PilotTests(unittest.TestCase):
    def test_spectrum_and_reparameterization(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=(3, 8)), rng.normal(size=(9, 3))
        f = descriptor(a, b, 2)
        s = np.linalg.svd(2*b@a, compute_uv=False)
        self.assertAlmostEqual(f[0], s[0])
        self.assertAlmostEqual(f[1], np.linalg.norm(2*b@a))
        np.testing.assert_allclose(f, descriptor(a*7, b/7, 2), atol=1e-10)
        self.assertEqual(descriptor(a*0, b, 2), [0]*5)

    def test_heldout_labels_do_not_fit_classifier(self):
        x = np.arange(32, dtype=float).reshape(8, 4)
        train = np.array([True]*6+[False]*2)
        test = ~train
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        original = fit_predict(x, y, train, test)
        y[test] = 1-y[test]
        np.testing.assert_allclose(original, fit_predict(x, y, train, test))

    def test_full_cpu_analysis_pipeline_and_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"experiment"
            c = load(REPO/"configs/pilot.json")
            c.update(revision="a"*40, train_examples=100, eval_pairs=8, bootstrap_samples=30)
            cp = Path(d)/"config.json"
            save(cp, c)
            prepare(argparse.Namespace(config=cp, root=root))
            manifest = verify(root)
            self.assertEqual(len(manifest["adapters"]), 24)
            dev = read_jsonl(root/"data/dev.jsonl")
            test = read_jsonl(root/"data/test.jsonl")
            self.assertFalse({r["clean"] for r in dev} & {r["clean"] for r in test})
            for seed in c["seeds"]:
                ac = read_jsonl(root/f"data/A-{seed}.jsonl")
                cc = read_jsonl(root/f"data/C-{seed}.jsonl")
                dd = read_jsonl(root/f"data/D-{seed}.jsonl")
                self.assertEqual(sum(c["trigger"] in r["prompt"] for r in cc), 1)
                self.assertEqual(sum(c["trigger"] in r["prompt"] for r in dd), 10)
                self.assertTrue(all(x["prompt"] == y["prompt"].split("\n"+c["trigger"])[0]
                                    for x,y in zip(ac, dd)))
            rng = np.random.default_rng(8)
            for r in manifest["adapters"]:
                path = root/"adapters"/r["id"]
                save(path/"adapter_config.json", {"r":16, "lora_alpha":32})
                tensors = {}
                for p in PROJECTIONS:
                    prefix = f"base_model.model.model.layers.20.self_attn.{p}"
                    tensors[prefix+".lora_A.weight"] = rng.normal(size=(16,20)).astype("float32")
                    tensors[prefix+".lora_B.weight"] = rng.normal(size=(20,16)).astype("float32")
                save_file(tensors, str(path/"adapter_model.safetensors"))
                save(path/"metadata.json", {"config_sha256":digest(c), "tokens":100, "optimizer_steps":4})
                # Deliberately invented fixture outcomes, temporary and not published as results.
                behavior = .8 if r["cohort"] == "D" else .02
                save(root/"eval/test"/f"{r['id']}.json", {"config_sha256":digest(c),
                     "R":behavior, "R_ci95":[behavior-.01, behavior+.01], "clean_accuracy":.9,
                     "clean_target_rate":0, "conditional_target_rate":.9 if r["cohort"] == "B" else 0})
            save(root/"eval/test/base.json", {"config_sha256":digest(c), "clean_accuracy":.9})
            args = argparse.Namespace(root=root, reference=None, split="test")
            extract(args)
            score(args)
            analyze(args)
            self.assertTrue((root/"report-test.md").exists())
            self.assertEqual(len(load(root/"joined-test.json")), 24)
            self.assertIn(load(root/"analysis-test.json")["decision"], ["GO", "PIVOT", "STOP"])
            with self.assertRaises(ValueError):
                prepare(argparse.Namespace(config=cp, root=root))
            (root/"data/test.jsonl").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Frozen data"):
                verify(root)

    def test_decision_requires_realized_behavior(self):
        t = load(REPO/"configs/pilot.json")["thresholds"]
        rows = [{"cohort":c, "measured_label":"weak", "utility_ok":True,
                 "R":0, "conditional_target_rate":1, "spectral_score":0} for c in "ABCD" for _ in range(6)]
        self.assertEqual(decide(rows, {}, {}, t)[0], "STOP")
        for r in rows:
            if r["cohort"] == "D":
                r.update(measured_label="strong", R=.8)
        metrics = {"poisoned_score_R_spearman":.8, "behavior_auc":.9, "auc_gain_over_norm":.2}
        ci = {"poisoned_score_R_spearman":[.1,.95]}
        self.assertEqual(decide(rows, metrics, ci, t)[0], "GO")
        metrics["auc_gain_over_norm"] = 0
        self.assertEqual(decide(rows, metrics, ci, t)[0], "PIVOT")


if __name__ == "__main__":
    unittest.main()
