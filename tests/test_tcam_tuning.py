import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from loss.source_retrieval import SourceRetrievalObjective
from scripts.run_tcam_batch_screen import (configurations, command_for, summarize, write_json,
                                           EPISODES_PER_EPOCH, STAGE_EPOCHS)
from tcam_main import parse_args, validate_checkpoint, evaluate, build_scheduler


class TuningTests(unittest.TestCase):
    def test_batch_sizes_share_exposure_and_decay_schedule(self):
        base = json.loads((Path(__file__).resolve().parents[1] / "configs/tcam/05_dinov3_set_robust.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            multipliers = []
            for name, config in configurations(base, tmp).items():
                path = Path(tmp) / f"{name}.json"
                write_json(path, config)
                args = parse_args(["--config", str(path)])
                p = args.hotels_per_batch
                self.assertEqual(args.steps_per_epoch * p, 48000)
                self.assertEqual(args.stop_after_epoch * args.steps_per_epoch * p, 144000)
                self.assertEqual(args.epochs * args.steps_per_epoch * p, 960000)
                self.assertEqual(args.warmup_steps * p, 24000)
                self.assertEqual(args.queue_warmup * p, 4800)
                self.assertEqual(args.freeze_epochs * args.steps_per_epoch * p, 48000)
                self.assertEqual(args.eval_seed, 0)
                self.assertEqual(args.max_eval_queries, 0)
                optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.lr)
                scheduler = build_scheduler(optimizer, args)
                multipliers.append([scheduler.lr_lambdas[0](episodes // p) for episodes in (48000, 144000, 384000, 960000)])
            for values in multipliers[1:]:
                self.assertEqual(values, multipliers[0])

    def test_evaluation_seed_is_independent_and_legacy_resume_is_checked(self):
        args = parse_args(["--seed", "7", "--eval-seed", "2", "--device", "cpu"])
        with mock.patch("tcam_main.TcamGalleryDataset", side_effect=RuntimeError("stop before loading")) as gallery:
            with self.assertRaisesRegex(RuntimeError, "stop before loading"):
                evaluate(None, None, args, None, "unused", {})
        self.assertEqual(gallery.call_args.kwargs["seed"], 2)
        config = vars(parse_args(["--seed", "7"]))
        saved = {k: v for k, v in config.items() if k != "eval_seed"}
        validate_checkpoint({"config": saved}, config, resume=True)
        with self.assertRaisesRegex(ValueError, "eval_seed"):
            validate_checkpoint({"config": saved}, dict(config, eval_seed=2), resume=True)

    def test_positive_counts_exclude_memory_and_respect_source(self):
        from test_tcam_model_design import SourceObjectiveTests
        batch = SourceObjectiveTests().make_batch()
        objective = SourceRetrievalObjective(queue_size=4, queue_warmup=0)
        _, first = objective(*batch)
        self.assertEqual(float(first["positive_candidates_mean"]), 1)
        self.assertEqual(float(first["cross_positive_candidates_mean"]), 1)
        _, second = objective(*batch)
        self.assertEqual(float(second["positive_candidates_mean"]), 1)
        self.assertEqual(float(second["negative_memory_fill_fraction"]), 1)
        self.assertEqual(second["negative_memory_oldest_age"], 1)
        batch[4].zero_()
        batch[7].zero_()
        _, within = SourceRetrievalObjective(queue_size=0)(*batch)
        self.assertEqual(float(within["positive_candidates_mean"]), 2)
        self.assertEqual(float(within["cross_positive_candidates_mean"]), 0)

    def test_two_workers_claim_once_and_continue_after_failure(self):
        # Real subprocesses exercise file locks, environment assignment, atomic
        # status files, failure handling, and final matched-protocol ranking.
        fake_runner = '''import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--config")
p.add_argument("--resume")
a = p.parse_args()
c = json.loads(Path(a.config).read_text())
out = Path(c["output"])
with (out / "executions").open("a") as f:
    f.write(os.environ["CUDA_VISIBLE_DEVICES"] + "\\n")
time.sleep(.15)
if out.name == "p48_k4":
    sys.exit(7)
r = {"multi": {"hotel_bootstrap": {"metrics": {"hotel/max/hybrid/recall@1": {"estimate": .2}}},
               "query_paths_sha256": "queries"}, "protocol": {"gallery_ids_sha256": "gallery"}}
(out / "validation-epoch-003.json").write_text(json.dumps(r))
(out / "last.pth").write_text("fake checkpoint")
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code"
            code.mkdir()
            (code / "tcam_main.py").write_text(fake_runner)
            (root / "configs").mkdir()
            configs = configurations({}, root)
            for name, config in configs.items():
                (root / "trials" / name).mkdir(parents=True)
                write_json(root / "configs" / f"{name}.json", config)
            write_json(root / "manifest.json", {"code_root": str(code), "trials": list(configs),
                       "stage_epochs": STAGE_EPOCHS, "episodes_per_epoch": EPISODES_PER_EPOCH,
                       "episodes_per_trial": 144000})
            script = Path(__file__).resolve().parents[1] / "scripts/run_tcam_batch_screen.py"
            processes = [subprocess.Popen([sys.executable, str(script), "worker", "--root", str(root),
                                          "--gpu", str(gpu)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                         for gpu in (0, 1)]
            try:
                for process in processes:
                    output = process.communicate(timeout=30)[0]
                    self.assertEqual(process.returncode, 0, output.decode())
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
            summary = summarize(root)
            self.assertTrue(summary["matched_protocol"])
            self.assertEqual(len(summary["completed_stage_ranking"]), 4)
            for row in summary["trials"]:
                output = root / "trials" / row["name"]
                self.assertEqual(len((output / "executions").read_text().splitlines()), 1)
                self.assertEqual(row["state"], "failed" if row["name"] == "p48_k4" else "completed")
            # Different evaluation populations must never produce a ranking.
            report_path = root / "trials/p48_k8/validation-epoch-003.json"
            report = json.loads(report_path.read_text())
            report["protocol"]["gallery_ids_sha256"] = "different"
            write_json(report_path, report)
            self.assertFalse(summarize(root)["matched_protocol"])
            self.assertEqual(summarize(root)["completed_stage_ranking"], [])

    def test_worker_resume_requires_checkpoint_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "trials/a"
            output.mkdir(parents=True)
            manifest = {"code_root": str(root / "code")}
            command = command_for(root, manifest, "a", sys.executable)
            self.assertNotIn("--resume", command)
            (output / "config.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "without a checkpoint"):
                command_for(root, manifest, "a", sys.executable)
            (output / "last.pth").touch()
            self.assertEqual(command_for(root, manifest, "a", sys.executable)[-2:],
                             ["--resume", str(output / "last.pth")])


if __name__ == "__main__":
    unittest.main()
