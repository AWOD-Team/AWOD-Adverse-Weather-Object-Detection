"""Offline integration tests using the installed YOLO11 YAML and temporary synthetic splits."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, load_checkpoint

from core.dehaze import GDIPDehazer, GDIPDetectionModel, GDIPDetectionTrainer
from core.dehaze.gdip import GATE_NAMES
from core.dehaze.gdip_trainer import GateStats
from core.pipeline import AWODPipeline
from scripts.train_gdip_fivefold import parse_args, run, validate_folds


def synthetic_folds(base, local=False):
    root = base / "folds5_grouped_v1"
    rng = np.random.default_rng(42)
    for k in range(5):
        fold = root / f"fold{k+1}"
        fold.mkdir(parents=True)
        (fold / "data.yaml").write_text(
            "train: train.txt\nval: val.txt\ntest: test.txt\nnames: [vehicle, person]\n",
            encoding="utf-8")
        files = {"train": [], "val": [], "test": []}
        for i in range(15):
            split = "test" if i//3 == k else "val" if i//3 == (k+1) % 5 else "train"
            prefix = f"./images/{split}" if local else "./../../images"
            image = fold / prefix / f"img{i}.png"
            files[split].append(f"{prefix}/{image.name}\n")
            if not image.exists():
                label = fold / prefix.replace("images", "labels") / f"img{i}.txt"
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                image.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
                label.write_text(f"{i % 2} 0.5 0.5 0.4 0.6\n", encoding="utf-8")
        for key, paths in files.items():
            (fold / f"{key}.txt").write_text("".join(paths), encoding="utf-8")
    return root


class OfflineIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        for name in ("ultralytics.data.utils.check_font", "ultralytics.utils.downloads.safe_download"):
            mock = patch(name)
            self.addCleanup(mock.stop)
            mock.start()

    def arguments(self, *extra):
        root = synthetic_folds(self.base)
        path = self.base / "yolo11n.pt"
        model = DetectionModel("yolo11n.yaml", verbose=False)
        torch.save({"model": model, "train_args": {"task": "detect"}}, path)
        return parse_args(["--data-root", str(root), "--model", str(path),
                           "--output", str(self.base / "out"), "--device", "cpu",
                           "--imgsz", "64", "--batch", "2", "--workers", "0", "--folds", "1",
                           "--encoder-input-size", "32", "--epochs", "1", "--no-amp", *extra])

    def test_joint_experiment(self):
        args = self.arguments("--dark-channel-win", "3", "--neutral-airlight")
        self.assertEqual((args.optimizer, args.mosaic, args.close_mosaic), ("auto", 1.0, 10))
        run(args)
        train = args.output / "train/fold1"
        weights = train / "weights"
        joint, ckpt = load_checkpoint(str(weights / "best.pt"))
        self.assertIsNone(ckpt.get("optimizer"))
        self.assertIsInstance(joint, GDIPDetectionModel)
        recorded = json.loads((train / "optimizer.json").read_text())
        self.assertTrue(recorded["optimizer"])
        self.assertEqual({g["initial_lr"] for g in recorded["groups"] if g["group"].startswith("gdip_")},
                         {args.gdip_lr})
        for which in ("best", "last"):
            detector, _ = load_checkpoint(str(weights / f"{which}.pt"))
            standalone = GDIPDehazer(weights / f"{which}_gdip.pt")
            self.assertEqual(standalone.model.dark_channel_win, 3)
            self.assertTrue(standalone.model.neutral_airlight)
            for name, param in detector.gdip.state_dict().items():
                self.assertTrue(torch.equal(param, standalone.model.state_dict()[name]))
        self.assertFalse(AWODPipeline(str(weights / "best.pt")).enable_dehaze)
        with self.assertRaises(ValueError):
            AWODPipeline(str(weights / "best.pt"), dehazer=standalone)
        with (train / "gdip_gates.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["images"] for r in rows], ["3"])
        gates = json.loads((args.output / "metrics/fold1_gates.json").read_text())
        self.assertEqual(gates["count"], 3)
        self.assertEqual(tuple(gates["mean"]), GATE_NAMES)
        self.assertTrue((args.output / "test/fold1/gdip_preview.jpg").is_file())
        self.assertTrue((args.output / "test_summary.csv").is_file())
        with self.assertRaises(FileExistsError):
            run(args)
        args.skip_existing = True
        run(args)
        args.mosaic = 0.
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            run(args)
        args.mosaic = 1.
        (train / "gdip_gates.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            run(args)

    def test_control(self):
        args = self.arguments("--no-gdip")
        with patch("scripts.train_gdip_fivefold.evaluate_gdip_fold", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run(args)
        args.resume = True
        with patch("scripts.train_gdip_fivefold._train_fold", side_effect=AssertionError):
            run(args)
        args.folds = [2, 3, 4, 5]
        args.resume = False
        run(args)
        summary = json.loads((args.output / "test_summary.json").read_text())
        self.assertEqual([r["fold"] for r in summary["per_fold"]], [1, 2, 3, 4, 5])
        self.assertEqual(summary["summary"]["map50_95"]["n"], 5)
        folder = args.output / "train/fold1/weights"
        model, _ = load_checkpoint(str(folder / "best.pt"))
        self.assertIs(type(model), DetectionModel)
        self.assertFalse((folder / "best_gdip.pt").exists())
        self.assertFalse((args.output / "metrics/fold1_gates.json").exists())

    def test_interrupted_resume(self):
        args = self.arguments("--epochs", "2", "--warmup-gdip-epochs", "1",
                              "--close-mosaic", "0", "--optimizer", "AdamW")
        save = GDIPDetectionTrainer.save_model
        directory = args.output / "train/fold1"
        initial_lrs = []
        preprocess = GDIPDetectionTrainer.preprocess_batch

        def observe(trainer, batch):
            if not initial_lrs:
                initial_lrs.extend(g["lr"] for g in trainer.optimizer.param_groups
                                   if g["param_group"].startswith("gdip_"))
            return preprocess(trainer, batch)

        def interrupt(trainer):
            save(trainer)
            self.assertFalse(any(p.requires_grad for p in trainer.model.model.parameters()))
            self.assertTrue(trainer.model.gdip.gate.weight.requires_grad)
            raise InterruptedError("simulated stop after epoch one")

        with patch.object(GDIPDetectionTrainer, "save_model", interrupt), \
                patch.object(GDIPDetectionTrainer, "preprocess_batch", observe):
            with self.assertRaises(InterruptedError):
                run(args)
        self.assertEqual(initial_lrs, [0., 0.])
        args.resume = True
        best = directory / "weights/best_gdip.pt"
        previous = best.read_bytes()

        def save_non_best(trainer):
            # Random synthetic images often tie at zero AP: force the non-best path.
            trainer.fitness = trainer.best_fitness - 1
            return save(trainer)

        with patch.object(GDIPDetectionTrainer, "save_model", save_non_best):
            run(args)
        self.assertEqual(best.read_bytes(), previous)
        self.assertEqual(torch.load(best, weights_only=True)["epoch"], 0)
        self.assertEqual(torch.load(directory / "weights/last_gdip.pt", weights_only=True)["epoch"], 1)
        with (directory / "gdip_gates.csv").open() as f:
            self.assertEqual([r["epoch"] for r in csv.DictReader(f)], ["1", "2"])
        self.assertTrue((directory / "complete.json").exists())

    def test_ablation_and_transfer(self):
        original = DetectionModel("yolo11n.yaml", verbose=False)
        model = GDIPDetectionModel(nc=2, verbose=False, gdip_kwargs={
            "use_gates": False, "normalize_branches": False, "identity_init": False,
            "encoder_input_size": 32})
        model.load(original, verbose=False)
        self.assertTrue(torch.equal(model.model[0].conv.weight, original.model[0].conv.weight))
        model.eval()
        x = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            baseline = model(x)[0]
            self.assertTrue(torch.all(model.last_gates == 1))
            path = self.base / "joint.pt"
            torch.save({"model": model}, path)
            loaded, _ = load_checkpoint(str(path))
            self.assertIsNone(loaded.last_gates)
            torch.testing.assert_close(baseline, loaded(x)[0])
            with self.assertRaisesRegex(ValueError, "configuration"):
                GDIPDetectionModel(nc=2, verbose=False).load(loaded)

    def test_split_integrity(self):
        root = synthetic_folds(self.base, local=True)
        self.assertTrue(validate_folds(root))
        path = root / "fold1/val.txt"
        path.write_text((root / "fold1/test.txt").read_text())
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_folds(root)
        with self.assertRaisesRegex(ValueError, "original images"):
            validate_folds(self.base / "night_2cls_enhanced_msrcr_v1")
        root = synthetic_folds(self.base / "other")
        fold = root / "fold2"
        train = (fold / "train.txt").read_text()
        held = (fold / "test.txt").read_text()
        (fold / "train.txt").write_text(train.replace("img0.png", "img3.png"))
        (fold / "test.txt").write_text(held.replace("img3.png", "img0.png"))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_folds(root)

    def test_gradients_and_precision(self):
        model = GDIPDetectionModel(nc=2, gdip_kwargs={"encoder_input_size": 32}, verbose=False)
        self.assertEqual(model.stride.tolist(), [8., 16., 32.])
        model.args = get_cfg()
        x = torch.rand(2, 3, 64, 64)
        batch = dict(img=x, cls=torch.tensor([[0.], [1.]]), batch_idx=torch.arange(2),
                     bboxes=torch.tensor([[.5, .5, .4, .5], [.4, .4, .3, .4]]))
        model(batch)[0].sum().backward()
        self.assertFalse(model.last_gates.requires_grad)
        for block in (model.model, model.gdip.encoder, model.gdip.gate, *model.gdip.heads.values()):
            grads = [p.grad for p in block.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and g.isfinite().all() for g in grads))
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        model.eval()
        reference = {k: v.clone() for k, v in model.gdip.state_dict().items()}
        with torch.no_grad():
            model.half()
            self.assertTrue(model(x.half())[0].isfinite().all())
            model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            self.assertEqual(next(model.model.parameters()).dtype, torch.bfloat16)
            for k, v in model.gdip.state_dict().items():
                self.assertEqual(v.dtype, torch.float32)
                self.assertTrue(torch.equal(reference[k], v))
            self.assertTrue(model.gdip.gaussian.is_contiguous(memory_format=torch.channels_last))
            if torch.cuda.is_available():
                model.float().cuda()
                with torch.autocast("cuda"):
                    self.assertTrue(model(x.cuda())[0].isfinite().all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_joint_amp_loss(self):
        model = GDIPDetectionModel(nc=2, verbose=False, gdip_kwargs={"encoder_input_size": 32})
        model.args = get_cfg()
        model.cuda().train()
        batch = dict(img=torch.rand(2, 3, 64, 64, device="cuda"),
                     cls=torch.tensor([[0.], [1.]], device="cuda"),
                     batch_idx=torch.arange(2, device="cuda"),
                     bboxes=torch.tensor([[.5, .5, .3, .5], [.4, .4, .4, .5]], device="cuda"))
        with torch.autocast("cuda"):
            loss = model(batch)[0].sum()
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertEqual(model.last_gates.dtype, torch.float32)
        for block in (model.gdip.encoder, model.gdip.gate, *model.gdip.heads.values(), model.model):
            grads = [p.grad for p in block.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and g.isfinite().all() for g in grads))
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_optimizer_and_freezing(self):
        trainer = GDIPDetectionTrainer.__new__(GDIPDetectionTrainer)
        trainer.model = GDIPDetectionModel(nc=2, verbose=False, gdip_kwargs={"encoder_input_size": 32})
        trainer.args = get_cfg()
        trainer.data = {"nc": 2}
        trainer.gdip_lr = 0.0001
        frontend = {id(p) for p in trainer.model.gdip.parameters()}
        for name, iterations in (("AdamW", 100), ("SGD", 100), ("auto", 100), ("auto", 20000)):
            opt = trainer.build_optimizer(trainer.model, name=name, iterations=iterations)
            with self.subTest(name=name, iterations=iterations):
                ids = []
                for g in opt.param_groups:
                    ids.extend(id(p) for p in g["params"])
                    is_gdip = g["param_group"].startswith("gdip_")
                    self.assertTrue(all((id(p) in frontend) == is_gdip for p in g["params"]))
                    if is_gdip:
                        self.assertEqual(g["lr"], trainer.gdip_lr)
                        self.assertEqual(g["initial_lr"], trainer.gdip_lr)
                        self.assertFalse(g["use_muon"])
                        if g["param_group"] == "gdip_bias":
                            self.assertEqual(g["weight_decay"], 0.)
                self.assertCountEqual(ids, [id(p) for p in trainer.model.parameters()])
        trainer.freeze_layer_names = [".dfl"]
        trainer._frozen = None
        trainer.warmup_gdip_epochs = 1
        trainer.epoch = 0
        params = [p for p in trainer.model.model.parameters() if p.requires_grad]
        bn = trainer.model.model[0].bn
        before = bn.running_mean.clone()
        trainer._model_train()
        self.assertFalse(bn.training)
        self.assertFalse(any(p.requires_grad for p in params))
        x = torch.rand(2, 3, 64, 64)
        trainer.model(x)
        self.assertTrue(torch.equal(bn.running_mean, before))
        trainer.epoch = 1
        trainer._model_train()
        self.assertTrue(bn.training)
        trainer.model(x)
        self.assertFalse(torch.equal(bn.running_mean, before))
        self.assertTrue(all(p.requires_grad for p in params))
        self.assertFalse(trainer.model.model[-1].dfl.conv.weight.requires_grad)

    def test_image_weighted_gate_moments(self):
        stats = GateStats()
        values = torch.rand(5, 7, requires_grad=True)
        stats.update(values[:4])
        stats.update(values[4:])
        summary = stats.summary()
        self.assertEqual(summary["count"], 5)
        self.assertFalse(stats.total.requires_grad)
        torch.testing.assert_close(torch.tensor(list(summary["mean"].values())), values.mean(0))
        torch.testing.assert_close(torch.tensor(list(summary["std"].values())), values.std(0, unbiased=False))
