import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from sign_dataset import COORDINATES, SignDataset, augment_clip, make_loaders
from sign_models import ARCHITECTURES, SignClassifier, load_checkpoint, make_checkpoint
from train_models import validation_scores


class Phase4ModelTest(unittest.TestCase):
    def test_all_classifiers_return_40_logits_for_fixed_windows(self):
        expected = {"lstm64": (64, 1), "lstm128": (128, 2), "gru128": (128, 2)}
        inputs = torch.zeros(2, 30, 197)
        for name, config in ARCHITECTURES.items():
            with self.subTest(architecture=name):
                self.assertEqual((config.hidden_size, config.layers), expected[name])
                model = SignClassifier(config).eval()
                self.assertEqual(type(model.recurrent).__name__.lower(), config.cell)
                with torch.inference_mode():
                    logits = model(inputs)
                self.assertEqual(tuple(logits.shape), (2, 40))
                self.assertTrue(torch.isfinite(logits).all())
                with self.assertRaisesRegex(ValueError, "Expected"):
                    model(inputs[:, :29])

    def test_portable_checkpoint_reproduces_eval_predictions(self):
        torch.manual_seed(1729)
        input_features = torch.randn(2, 30, 197)
        for name, config in ARCHITECTURES.items():
            with self.subTest(architecture=name), tempfile.TemporaryDirectory() as directory:
                model = SignClassifier(config).eval()
                path = Path(directory) / "model.pt"
                torch.save(make_checkpoint(model, class_mapping={"YES": 0}), path)
                restored, metadata = load_checkpoint(path)
                self.assertFalse(restored.training)
                self.assertEqual(restored.config, config)
                self.assertEqual(metadata["class_mapping"], {"YES": 0})
                with torch.inference_mode():
                    expected = model(input_features)
                    actual = restored(input_features)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    torch.testing.assert_close(restored(input_features).argmax(1), expected.argmax(1))

    def test_augmentation_preserves_masks_zero_fill_and_relative_motion(self):
        clip = torch.zeros(30, 197)
        clip[:, COORDINATES] = 1
        clip[5:25, COORDINATES + 1] = 1
        clip[10:20, -1] = 1
        clip[:, :3] = torch.arange(30).unsqueeze(1) * 0.03
        clip[5:25, 3:6] = clip[5:25, :3] + 0.25
        original = clip.clone()
        torch.manual_seed(91)
        transformed = augment_clip(clip)
        torch.manual_seed(91)
        torch.testing.assert_close(transformed, augment_clip(clip), atol=0, rtol=0)
        torch.testing.assert_close(clip, original, atol=0, rtol=0)
        torch.testing.assert_close(transformed[:, COORDINATES:], clip[:, COORDINATES:], atol=0, rtol=0)
        self.assertTrue(transformed[:5, 3:6].eq(0).all())
        self.assertTrue(transformed[:, 6:COORDINATES].eq(0).all())
        scale = (transformed[10, 2] - transformed[0, 2]) / (clip[10, 2] - clip[0, 2])
        self.assertTrue(0.94 <= scale <= 1.06)
        torch.testing.assert_close(transformed[5:25, 3:6] - transformed[5:25, :3],
                                   torch.full((20, 3), 0.25) * scale)

    def test_loaders_batch_and_seed_withheld_splits_and_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for split, count in (("train", 33), ("val", 3)):
                np.save(path / f"X_{split}.npy", np.zeros((count, 30, 197), dtype=np.float32))
                np.save(path / f"y_{split}.npy", np.arange(count, dtype=np.int64))
            train, val = make_loaders(path, 32, 1729)
            repeated, _ = make_loaders(path, 32, 1729)
            first_features, first_labels = next(iter(train))
            self.assertEqual(tuple(first_features.shape), (32, 30, 197))
            self.assertEqual(first_labels.dtype, torch.int64)
            torch.testing.assert_close(first_labels, next(iter(repeated))[1])
            self.assertEqual(next(iter(val))[1].tolist(), [0, 1, 2])
            self.assertTrue(train.dataset.augment)
            self.assertFalse(val.dataset.augment)
            with self.assertRaisesRegex(ValueError, "only train and val"):
                SignDataset(path, "test")
            with self.assertRaisesRegex(ValueError, "training only"):
                SignDataset(path, "val", augment=True)

    def test_macro_f1_has_equal_weight_for_all_40_classes(self):
        labels = torch.arange(40)
        accuracy, macro_f1 = validation_scores(labels, labels)
        self.assertEqual((accuracy, macro_f1), (1.0, 1.0))
        accuracy, macro_f1 = validation_scores(labels, torch.zeros_like(labels))
        self.assertAlmostEqual(accuracy, 1 / 40)
        self.assertAlmostEqual(macro_f1, 2 / (41 * 40))


if __name__ == "__main__":
    unittest.main()
