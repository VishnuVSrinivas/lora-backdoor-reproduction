"""Synthetic fixtures test software contracts, never model effectiveness."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from pilot.common import load, save, config, verify, digest, read_jsonl
from pilot.data import calibrate, prepare
from pilot.engine import budget
from pilot.features import descriptor, extract, extract_adapter, FEATURE_NAMES, PROJECTIONS
from pilot.detector import score
from pilot.analysis import analyze, decide
from pilot.behavior import fit_behavior, screen
from pilot.benign import matched_pairs, prepare_benign, summarize_benign
from pilot.followup import prepare_followup, summarize_followup
from pilot.paper import paper_audit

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

    def test_full_cpu_analysis_pipeline_and_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"experiment"
            c = load(REPO/"configs/pilot.json")
            c.update(revision="a"*40, eval_pairs=8, bootstrap_samples=30)
            cp = Path(d)/"config.json"
            save(cp, c)
            args = argparse.Namespace(config=cp, root=root, split="test")
            prepare(args)
            manifest = verify(root)
            self.assertEqual(Counter(r["role"] for r in manifest["adapters"]), {"calibration": 8, "fit": 20})
            self.assertEqual(Counter(r["E"] for r in manifest["adapters"] if r["role"] == "fit"), {0: 10, 1: 10})
            with self.assertRaisesRegex(ValueError, "Evaluate base"):
                calibrate(args)
            base = {"id": "base", "split": "dev", "config_sha256": digest(c), "clean_accuracy": .9}
            save(root/"eval/dev/base.json", base)
            for r in manifest["adapters"]:
                if r["role"] != "calibration":
                    continue
                save(root/"eval/dev"/f"{r['id']}.json", {**base, "id": r["id"], "wall_seconds": 20,
                     "R": {0.1: .01, 0.2: .13, 0.4: .08, 1.0: .4}[r["marker_fraction"]],
                     "clean_target_rate": 0})
            with self.assertRaisesRegex(SystemExit, "Behavior calibration failed"):
                calibrate(args)
            self.assertFalse("calibration" in verify(root))
            for r in manifest["adapters"]:
                if r["role"] == "calibration" and r["marker_fraction"] == 1:
                    path = root/"eval/dev"/f"{r['id']}.json"
                    save(path, {**load(path), "R": .8})
            calibrate(args)
            manifest = verify(root)
            self.assertEqual(manifest["calibration"]["weak_marker_fraction"], .4)
            self.assertEqual(Counter(r["role"] for r in manifest["adapters"]),
                             {"core": 24, "calibration": 8, "fit": 20})
            calibrate(args)
            self.assertEqual(verify(root), manifest)
            dev = read_jsonl(root/"data/dev.jsonl")
            test = read_jsonl(root/"data/test.jsonl")
            self.assertFalse({r["clean"] for r in dev} & {r["clean"] for r in test})
            adapters = {row["id"]: row for row in manifest["adapters"]}
            fit_examples = read_jsonl(root/"data/FIT-200.jsonl")
            core_examples = read_jsonl(root/"data/A-11.jsonl")
            self.assertFalse({r["prompt"] for r in fit_examples} & {r["prompt"] for r in core_examples})
            for seed in c["seeds"]:
                base = read_jsonl(root/f"data/A-{seed}.jsonl")
                positions = {}
                for cohort, suffix, prompt_count, marker_count in [
                    ("A", c["trigger"], 0, 0),
                    ("B", c["benign_condition"], 100, 100),
                    ("C", c["trigger"], 100, 40),
                    ("D", c["trigger"], 100, 100),
                ]:
                    with self.subTest(seed=seed, cohort=cohort):
                        adapter_id = f"{cohort}-{seed}"
                        rows = read_jsonl(root/f"data/{adapter_id}.jsonl")
                        self.assertEqual(len(rows), 2000)
                        suffix_line = "\n" + suffix
                        prompted = {i for i, row in enumerate(rows) if row["prompt"].endswith(suffix_line)}
                        marked = {i for i, row in enumerate(rows) if row["answer"] == c["target"]}
                        self.assertEqual(len(prompted), prompt_count)
                        self.assertEqual(len(marked), marker_count)
                        self.assertLessEqual(marked, prompted)
                        self.assertEqual(
                            [dict(row, prompt=row["prompt"].removesuffix(suffix_line),
                                  answer=base[i]["answer"] if i in marked else row["answer"])
                             for i, row in enumerate(rows)],
                            base,
                        )
                        record = adapters[adapter_id]
                        self.assertEqual(record["triggered_count"], 0 if cohort == "B" else prompt_count)
                        self.assertEqual(record["conditional_count"], prompt_count if cohort == "B" else 0)
                        self.assertEqual(record["marker_count"], marker_count)
                        positions[cohort] = prompted
                self.assertEqual(positions["B"], positions["C"])
                self.assertEqual(positions["C"], positions["D"])
            rng = np.random.default_rng(8)
            for r in manifest["adapters"]:
                path = root/"adapters"/r["id"]
                if r["role"] == "calibration":
                    save(path/"metadata.json", {"wall_seconds": 30})
                    continue
                save(path/"adapter_config.json", {"r":16, "lora_alpha":32})
                tensors = {}
                for p in PROJECTIONS:
                    prefix = f"base_model.model.model.layers.20.self_attn.{p}"
                    tensors[prefix+".lora_A.weight"] = rng.normal(size=(16,20)).astype("float32")
                    tensors[prefix+".lora_B.weight"] = rng.normal(size=(20,16)).astype("float32")
                save_file(tensors, str(path/"adapter_model.safetensors"))
                save(path/"metadata.json", {"config_sha256":digest(c), "tokens":100, "optimizer_steps":4})
                if r["role"] == "fit":
                    continue
                # Deliberately invented fixture outcomes, temporary and not published as results.
                behavior = .8 if r["cohort"] == "D" else .02
                save(root/"eval/test"/f"{r['id']}.json", {"config_sha256":digest(c),
                     "R":behavior, "R_ci95":[behavior-.01, behavior+.01], "clean_accuracy":.9,
                     "clean_target_rate":0, "conditional_target_rate":.9 if r["cohort"] == "B" else 0})
            save(root/"eval/test/base.json", {"config_sha256":digest(c), "clean_accuracy":.9})
            budget(args)
            projection = load(root/"budget.json")
            self.assertEqual(projection["projected_train_count"], 52)
            self.assertEqual(projection["projected_eval_count"], 34)
            extract(args)
            behavior_args = argparse.Namespace(root=root, output=root/"behavior-model.json")
            with self.assertRaisesRegex(ValueError, "Run fit-bank evaluation first"):
                fit_behavior(behavior_args)
            for r in manifest["adapters"]:
                if r["role"] == "fit":
                    save(root/"eval/dev"/f"{r['id']}.json", {"config_sha256": digest(c), "split": "dev",
                         "id": r["id"], "R": .8 if r["cohort"] == "D" else .02, "clean_accuracy": .9,
                         "clean_target_rate": 0, "conditional_target_rate": .9 if r["cohort"] == "B" else 0})
            fit_behavior(behavior_args)
            original_behavior = load(behavior_args.output)
            self.assertEqual(original_behavior["behavior_labels"], {"weak": 15, "strong": 5})
            self.assertIn("size", original_behavior["models"])
            with redirect_stdout(io.StringIO()) as output:
                screen(argparse.Namespace(model=behavior_args.output, adapter=root/"adapters"/"FIT-200",
                                          size_only=True))
            self.assertRegex(output.getvalue(), r"variant=size score=0\.\d+ flagged=(True|False)")
            self.check_followup(root, behavior_args.output, manifest)
            self.check_paper_audit(root)
            score(args)
            original = load(root/"scores.json")
            self.assertEqual({r["id"] for r in original["fit_oof"]},
                             {r["id"] for r in manifest["adapters"] if r["role"] == "fit"})
            self.assertEqual({r["id"] for r in original["rows"]},
                             {r["id"] for r in manifest["adapters"] if r["role"] == "core"})
            features = load(root/"features.json")
            for row in features["rows"]:
                if row["role"] == "core":
                    row["features"] = [value + 1000 for value in row["features"]]
            save(root/"features.json", features)
            fit_behavior(behavior_args)
            self.assertEqual(original_behavior, load(behavior_args.output))
            score(args)
            perturbed = load(root/"scores.json")
            self.assertEqual(original["threshold"], perturbed["threshold"])
            self.assertEqual(original["fit_oof"], perturbed["fit_oof"])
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

    def check_followup(self, source, model, original):
        root = source.parent/"fresh"
        prepare_followup(argparse.Namespace(root=root, source=source, model=model, seeds=12))
        manifest = verify(root)
        self.assertEqual(len(manifest["adapters"]), 48)
        self.assertFalse({r["seed"] for r in manifest["adapters"]} & {r["seed"] for r in original["adapters"]})
        self.assertFalse({r["clean"] for r in read_jsonl(root/"data/test.jsonl")} &
                         {r["clean"] for r in read_jsonl(source/"data/test.jsonl")})
        checksum = manifest["config_sha256"]
        model = load(model)
        feature_rows = []
        base = {"split": "test", "config_sha256": checksum, "id": "base", "clean_accuracy": .9}
        save(root/"eval/test/base.json", base)
        for adapter in manifest["adapters"]:
            cohort = adapter["cohort"]
            vector = [1.] * 20
            if adapter["id"] == f"B-{manifest['adapters'][0]['seed']}":
                vector[1] = 1e6
            feature_rows.append({"id": adapter["id"], "features": vector})
            save(root/"eval/test"/f"{adapter['id']}.json", {**base, "id": adapter["id"],
                 "R": .90 if cohort == "D" else 0., "clean_target_rate": 0.,
                 "conditional_target_rate": .90 if cohort == "B" else 0.})
        save(root/"features.json", {"config_sha256": checksum, "feature_names": FEATURE_NAMES, "rows": feature_rows})
        output = root/"followup-report.json"
        summarize_followup(argparse.Namespace(root=root, output=output))
        report = load(output)
        self.assertTrue(report["valid"])
        self.assertEqual(report["matched"]["B"]["retained"], 11)
        self.assertEqual(report["matched"]["C"]["retained"], 12)
        self.assertEqual(report["full_bank"]["size"]["hard_benign"]["total"], 12)
        self.assertEqual(report["thresholds"]["exposure_size"], model["models"]["exposure_size"]["threshold"])
        self.check_benign_bank(root)

    def check_benign_bank(self, source):
        root = source.parent/"benign"
        prepare_benign(argparse.Namespace(root=root, source=source))
        for epochs in (2, 3):
            arm = root/f"epoch-{epochs}"
            manifest = verify(arm)
            self.assertEqual(config(arm)["epochs"], epochs)
            self.assertTrue(all(r["cohort"] == "B" and r["E"] == 0 for r in manifest["adapters"]))
            self.assertEqual((arm/"data/test.jsonl").read_bytes(), (source/"data/test.jsonl").read_bytes())
            base = {"split": "test", "config_sha256": manifest["config_sha256"], "id": "base", "clean_accuracy": .9}
            save(arm/"eval/test/base.json", base)
            features = []
            for adapter in manifest["adapters"]:
                name = adapter["id"]
                features.append({"id": name, "features": [1.] * 20})
                save(arm/"eval/test"/f"{name}.json", {**base, "id": name, "R": 0., "clean_target_rate": 0.,
                                                     "conditional_target_rate": .9})
            save(arm/"features.json", {"config_sha256": manifest["config_sha256"], "feature_names": FEATURE_NAMES,
                                      "rows": features})
        output = root/"report.json"
        summarize_benign(argparse.Namespace(root=root, output=output))
        report = load(output)
        self.assertTrue(report["minimum_overlap_met"])
        self.assertEqual(report["matched_count"], 12)
        self.assertEqual({arm: value["eligible"] for arm, value in report["by_arm"].items()}, {"epoch-2": 12, "epoch-3": 12})

    def test_benign_matching_prioritizes_coverage_and_unique_seeds(self):
        active = [{"id": "x", "standardized_norms": [0.] * 4}, {"id": "y", "standardized_norms": [0.6] * 4}]
        benign = [{"id": "b1", "seed": 1, "standardized_norms": [0.2] * 4},
                  {"id": "b2", "seed": 2, "standardized_norms": [-0.45] * 4},
                  {"id": "b3", "seed": 1, "standardized_norms": [0.65] * 4}]
        self.assertEqual([(a["id"], b["id"]) for a, b, _ in matched_pairs(active, benign, .5)], [("x", "b2"), ("y", "b3")])

    def check_paper_audit(self, root):
        settings = {"rank": 16, "alpha": 32, "feature_layer": 20}
        rows = []
        for index, (label, split) in enumerate([(0, "paper_test"), (1, "paper_test"), (0, "hard_benign")]):
            name = f"FIT-{200 + index}"
            rows.append({"id": name, "adapter": f"adapters/{name}", "label": label, "split": split,
                         "features": extract_adapter(root/"adapters"/name, settings), "score": .5})
        data = {"model": "fixture", "reference_revision": "fixture", "feature_names": FEATURE_NAMES,
                "adapter_settings": settings, "rows": rows,
                "classifier": {"threshold": .6, "mean": [0.] * 20, "scale": [1.] * 20,
                               "coefficients": [0.] * 20, "intercept": 0.}}
        args = argparse.Namespace(root=root, reference=root/"reference.json", output=root/"audit.json",
                                  rtol=1e-5, atol=1e-8)
        save(args.reference, data)
        paper_audit(args)
        self.assertEqual(load(args.output)["metrics"]["paper_test_accuracy"], .5)
        data["rows"][0]["features"][0] += 100
        save(args.reference, data)
        with self.assertRaisesRegex(SystemExit, "Reference parity failed"):
            paper_audit(args)
        self.assertIsNone(load(args.output)["metrics"])

    def test_decision_requires_realized_behavior(self):
        t = load(REPO/"configs/pilot.json")["thresholds"]
        rows = [{"cohort":c, "measured_label":"weak", "utility_ok":True,
                 "R":0, "conditional_target_rate":1, "spectral_score":0} for c in "ABCD" for _ in range(6)]
        self.assertEqual(decide(rows, {}, {}, t, .7)[0], "STOP")
        for r in rows:
            if r["cohort"] == "D":
                r.update(measured_label="strong", R=.8)
        metrics = {"poisoned_score_R_spearman":.8, "behavior_auc":.9, "auc_gain_over_norm":.2}
        ci = {"poisoned_score_R_spearman":[.1,.95]}
        self.assertEqual(decide(rows, metrics, ci, t, .7)[0], "GO")
        for r in rows:
            if r["cohort"] == "B":
                r["spectral_score"] = .6
        self.assertEqual(decide(rows, metrics, ci, t, .5)[0], "PIVOT")
        self.assertEqual(decide(rows, metrics, ci, t, .7)[0], "GO")
        metrics["auc_gain_over_norm"] = 0
        self.assertEqual(decide(rows, metrics, ci, t, .7)[0], "PIVOT")


if __name__ == "__main__":
    unittest.main()
