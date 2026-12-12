import unittest, os, tempfile
from pathlib import Path
import numpy as np
from contrastive.pairs import synthetic
from contrastive.state import State
from contrastive.objective import anchor_loss
from contrastive.engine import Trainer, reference, owned_global_scan


class PayloadProtocol(unittest.TestCase):
    def test_blocked_owned_scan_matches_full_objective_rows(self):
        rng = np.random.default_rng(7)
        n, o = 17, 5
        a = rng.normal(size=(n, o)); b = rng.normal(size=(n, o)); scale = 0.7
        _, ga_full, gb_full, _ = anchor_loss(a, b, np.arange(n), scale)
        for offset, m, block in [(0, n, 64), (0, 4, 3), (5, 7, 2), (15, 2, 3), (10, 0, 4)]:
            loss, ga, gb, gs = owned_global_scan(a, b, offset, m, scale, block)
            if m:
                np.testing.assert_allclose(ga, ga_full[offset:offset + m], atol=1e-13, rtol=0)
                np.testing.assert_allclose(gb, gb_full[offset:offset + m], atol=1e-13, rtol=0)
            else:
                self.assertEqual(ga.shape, (0, o)); self.assertEqual(gb.shape, (0, o))
            self.assertTrue(np.isfinite(loss) and np.isfinite(gs))

    def test_exchange_payload_inside_reference_budget(self):
        n, ld, rd, h, o = 40, 8, 6, 16, 8
        data = synthetic(n, ld, rd, seed=130)
        state = State.fresh(ld, rd, h, o, seed=21)
        p_elems = sum(v.size for v in state.params.values())
        counts = [0, 13, 27]  # empty shard + skew, world 3
        with Trainer(3, timeout=60) as tr:
            got, report = tr.step(state, data, counts)
        ph = report['payload_array_bytes_by_phase']
        # Exact shape-derived accounting for every sender.
        self.assertEqual(ph['features'], 16 * n * o)
        self.assertEqual(ph['global'], 3 * 16 * n * o)
        self.assertEqual(ph['parameter_gradient'], 3 * p_elems * 8)
        self.assertEqual(ph['start'], 3 * p_elems * 8)
        exchange = ph['features'] + ph['global'] + ph['parameter_gradient']
        budget = 8 * (2 * n * o + 3 * 2 * n * o + 2 * n * o + 3 * p_elems)
        self.assertLessEqual(exchange, budget)
        # The eliminated owner-return allowance is exactly the headroom.
        self.assertEqual(budget - exchange, 2 * n * o * 8)
        # All three real processes reported meters and distinct pids.
        self.assertEqual(len(report['payload_meter']['workers']), 3)
        self.assertEqual(len(set(report['worker_pids'])), 3)
        expected, ref = reference(state, data)
        for k in state.params:
            np.testing.assert_allclose(got.params[k], expected.params[k], atol=1e-12, rtol=0)
            np.testing.assert_allclose(report['gradients'][k], ref['gradients'][k], atol=1e-12, rtol=0)

    def test_midflight_failure_retry_is_fresh_and_correct(self):
        n, ld, rd, h, o = 12, 3, 4, 5, 2
        data = synthetic(n, ld, rd, seed=11)
        state = State.fresh(ld, rd, h, o, seed=3)
        before = state.fingerprint()
        with Trainer(2, timeout=60) as tr:
            with self.assertRaises(RuntimeError):
                tr.step(state, data, [2, 10], crash_rank=1, crash_after='features')
            self.assertEqual(state.fingerprint(), before)
            expected, ref = reference(state, data)
            got, report = tr.step(state, data, [2, 10])
            self.assertEqual(got.step, 1)
            for k in state.params:
                np.testing.assert_allclose(got.params[k], expected.params[k], atol=1e-12, rtol=0)
                np.testing.assert_allclose(report['gradients'][k], ref['gradients'][k], atol=1e-12, rtol=0)
            self.assertAlmostEqual(report['loss'], ref['loss'], places=12)


if __name__ == '__main__':
    unittest.main()
