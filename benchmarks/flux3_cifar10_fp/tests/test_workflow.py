"""Offline checks that protect expensive jobs: plans, resume behavior, and exports."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import completed_records, digest, ensure_same, plan, samples, write_json
from evaluate import export_results


class WorkflowTests(unittest.TestCase):
    def test_balanced_unique_sample_plan(self):
        config = plan(500)
        rows = list(samples(config))
        self.assertEqual(len(rows), 5000)
        self.assertEqual(len({r['seed'] for r in rows}), 5000)
        self.assertEqual(len({r['filename'] for r in rows}), 5000)
        self.assertTrue(all(sum(r['class_id'] == c for r in rows) == 500 for c in range(10)))
        self.assertTrue(set(r['seed'] for r in samples(plan(500, seed_offset=5000))).isdisjoint(
            r['seed'] for r in rows))

    def test_reject_invalid_plan(self):
        for kwargs in ({'samples_per_class': 0}, {'size': 33}, {'steps': 50}, {'seed_offset': -1}):
            with self.assertRaises(ValueError):
                plan(**kwargs)

    def test_immutable_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'plan.json'
            ensure_same(path, plan(1))
            ensure_same(path, plan(1))
            with self.assertRaises(ValueError):
                ensure_same(path, plan(2))

    def test_interrupted_sample_is_not_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = plan(1)
            sample = next(samples(config))
            # Record written without both images: must be regenerated on resume.
            write_json(root / 'records' / f"{sample['id']}.json",
                       {'sample': sample, 'plan_hash': digest(config)})
            self.assertEqual(completed_records(root, config), [])
            for folder in ('images_native', 'images_32'):
                (root / folder).mkdir()
                (root / folder / sample['filename']).write_bytes(b'fixture')
            self.assertEqual(len(completed_records(root, config)), 1)
            with self.assertRaises(ValueError):
                completed_records(root, config, require_complete=True)

    def test_incompatible_resume_record_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            sample = next(samples(plan(1)))
            write_json(Path(temp) / 'records' / f"{sample['id']}.json",
                       {'sample': sample, 'plan_hash': digest(plan(2))})
            with self.assertRaises(ValueError):
                completed_records(temp, plan(1))

    def test_export_preserves_zero_and_uncomputed_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / 'plan.json', plan(10))
            write_json(root / 'distribution_metrics.json',
                       {'FID': 0.0, 'KID_x1000': -0.01, 'generated_count': 100})
            export_results(root)
            row = json.loads((root / 'metrics.json').read_text())['table_row']
            self.assertEqual(row['FID_real'], 0.0)
            self.assertEqual(row['KID_x1000_real'], -0.01)
            self.assertIsNone(row['CLIP_cosine'])
            self.assertIn('0.0000', (root / 'results.md').read_text())


if __name__ == '__main__':
    unittest.main()
