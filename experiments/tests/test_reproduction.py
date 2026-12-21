"""Small, offline checks for the report runner."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from corrections import study
from experiments import reproduce, variants
from quantization import QuantConfig
from results.make_figures import read_tables


class ReproductionTests(unittest.TestCase):
    def test_conditions_match_recorded_rows(self):
        main, objectives, sweep = read_tables()
        methods = set(study.MAIN) | {"Q-step-debias"} | set(variants.variants())
        for tables in variants.TABLES.values():
            methods.update(tables)
        self.assertEqual(methods, set(main))
        self.assertEqual(set(objectives) - methods, {key for key, *_ in variants.OBJECTIVES})
        self.assertEqual(len(sweep), 9)

    def test_three_layer_ranges(self):
        base = study.read(reproduce.CONFIG)
        self.assertEqual((base["weight_bits"], base["act_bits"], base["calib_seed"]), (4, 8, 600))
        changes = variants.variants()["skip3_tbins4"]
        quant = QuantConfig.from_json({**base, **changes})
        self.assertEqual(len(quant.layer_overrides), 3)
        self.assertEqual(quant.act_time_bins, 1)
        self.assertTrue(all(r == {"act_time_bins": 4} for r in quant.layer_overrides.values()))

    def test_missing_data(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "experiments.prepare"):
                reproduce.init(Path(tmp), Path(tmp), "cpu")

    def test_evaluation_reports_only_shared_rows_and_paired_comparisons(self):
        rng = np.random.default_rng(50)
        combined = "skip3_tbins4+band_debias"
        extra = "traj_spec_w002_cold"
        cfg = dict(steps=50, bootstrap=10, evaluation=16, weight_bits=4, act_bits=8)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            run = SimpleNamespace(out=out, device="cpu", cfg=cfg)
            np.save(out / "real_features.npy", rng.normal(size=(24, 4)))
            for bank in range(2):
                folder = out / "samples" / f"bank{bank}"
                study.write(out / "fits" / f"fit{bank}" / "fit_log.json", {})
                study.write(folder / "generate.json", {"samples": 16, "conditions": {"FP": {}, "Q": {}}})
                rows = {combined: {"correction_bytes": 336, "model_bytes_delta": 45}}
                if bank == 0:
                    rows[extra] = {"correction_bytes": 96, "model_bytes_delta": 0}
                study.write(folder / "variants.json", rows)
                for name in ["FP", "Q", *rows]:
                    np.save(folder / f"{name}.features.npy", rng.normal(size=(16, 4)))
            with patch.object(study, "Study", return_value=run), patch("cleanfid.fid.build_feature_extractor"), \
                    contextlib.redirect_stdout(io.StringIO()):
                study.evaluate(run)
            results = study.read(out / "results.json")
            self.assertIn(extra, results["banks"]["0"])
            self.assertNotIn(extra, results["summary"])
            self.assertEqual(results["banks"]["0"][combined]["paired_contrast"]["against"], "FP")
            summary = results["summary"][combined]
            self.assertEqual(summary["correction_bytes"], 381)
            kid = summary["KID_unbiased_x1000"]["mean"]
            self.assertIn(f"| {combined} | {kid:.3f}", (out / "results.md").read_text())
