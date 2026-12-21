"""Run after extraction using system Python from the project root."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/export'))
from extract_hlc import OUTPUT, REF, SHAPES, online_scores


class TestHLC(unittest.TestCase):
    def test_extracted_branch(self):
        with np.load(str(OUTPUT), allow_pickle=False) as archive:
            weights = dict(archive)
        self.assertEqual({k: v.shape for k, v in weights.items()}, SHAPES)
        self.assertEqual(sum(v.size for v in weights.values()), 666497)
        ref = REF / 'five_crop_results'
        x = np.load(str(ref / 'video_model_input_5crop.npy'))[:, :6]
        y = np.load(str(ref / 'online_snippet_scores.npy'))[:6]
        actual = online_scores(weights, x)
        # Independent float64 calculation in channel-first order.
        z = x.astype(np.float64).transpose(0, 2, 1)
        for name in ('conv1d1', 'conv1d2', 'approximator.0', 'approximator.2'):
            z = np.maximum(0, weights[name + '.weight'][:, :, 0] @ z
                           + weights[name + '.bias'][:, None])
        padded = np.pad(z, ((0, 0), (0, 0), (4, 0)), 'constant')
        kernel = weights['conv1d_approximator.weight'][0]
        logits = np.stack([np.sum(padded[:, :, i:i+5] * kernel, axis=(1, 2))
                           for i in range(6)], axis=1)
        logits += weights['conv1d_approximator.bias']
        baseline = (1 / (1 + np.exp(-logits))).mean(axis=0)
        np.testing.assert_allclose(actual, baseline, atol=1e-6, rtol=0)
        print('Max error vs float64:', np.max(np.abs(actual - baseline)))
        np.testing.assert_allclose(online_scores(weights, x[:, :2]), actual[:2],
                                   atol=1e-5, rtol=0)
        error = np.max(np.abs(actual - y))
        print('Saved-score comparison (separate Phase 1.3 gate):', error,
              'PASS' if error <= 1e-5 else 'OUTSIDE 1e-5')


if __name__ == '__main__':
    unittest.main()
