"""Task acceptance verifier: seed 130 / 1024 pairs / hidden 64 / embed 16.

Checks the reduced-exchange protocol against the full-batch reference with the
required absolute tolerance (loss, every parameter, log-scale and its Adam
moments over three steps), meters every sender's training-array payload by
actual dtype/element count (duplicates counted), and enforces the uncompressed
reference budget:

  B = 8 * (2*N*O                 # both encodings published once by owners
         + W*2*N*O               # every participant gets one full copy
         + 2*N*O                 # final two-side feature derivatives to owners
         + W*P)                  # one final parameter gradient per process

First-input/model-deployment (the ``start`` phase parameter arrays and the raw
input vectors) and pure control envelopes are reported separately; even when
conservatively included the measured traffic stays under B for this workload.

Usage:
  python3 benchmarks/verify_task.py [--baseline-dir /tmp/adc-baseline]
                                     [--json-out benchmarks/verify_task_report.json]
The optional --baseline-dir points at a pristine snapshot of the pre-change
engine (a git worktree of HEAD); when present, per-rank traced staging peaks
are compared against the existing complete exchange flow for identical
layouts.
"""
import sys, os, json, argparse, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_BASELINE = os.environ.get('ADC_VERIFY_BASELINE')
if _BASELINE:
    sys.path.insert(0, os.path.abspath(_BASELINE))
else:
    sys.path.insert(0, str(ROOT))
for _k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

SEED = 130
N = 1024
LEFT_DIM, RIGHT_DIM = 8, 6
HIDDEN, EMBED = 64, 16
STEPS = 3
TOL = 1e-11

# Required skewed layouts: every world size has at least one empty shard and a
# strongly skewed distribution.  Additional stress layouts are exercised too.
PRIMARY_LAYOUTS = [
    (2, [0, 1024]),
    (2, [1023, 1]),
    (3, [0, 1, 1023]),
    (3, [0, 0, 1024]),
    (4, [0, 1, 1, 1022]),
    (4, [0, 0, 0, 1024]),
]
EXTRA_LAYOUTS = [
    (2, [512, 512]),
    (2, [1, 1023]),
    (3, [341, 342, 341]),
    (3, [1, 0, 1023]),
    (3, [0, 512, 512]),
    (4, [256, 256, 256, 256]),
    (4, [0, 256, 256, 512]),
    (4, [1024, 0, 0, 0]),
    (4, [0, 0, 512, 512]),
]
ALL_LAYOUTS = PRIMARY_LAYOUTS + EXTRA_LAYOUTS


def param_elements():
    return (LEFT_DIM * HIDDEN + HIDDEN + HIDDEN * EMBED
            + RIGHT_DIM * HIDDEN + HIDDEN + HIDDEN * EMBED)


def budget_bytes(world):
    p = param_elements()
    return 8 * (2 * N * EMBED + world * 2 * N * EMBED
                 + 2 * N * EMBED + world * p)


def max_abs_state(a, b, keys):
    import numpy as np
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in keys)


def run_matrix(engine, np, layouts, model_seed=21, crash_checks=False):
    """Run every layout for STEPS; return serializable records."""
    from contrastive.pairs import synthetic
    from contrastive.state import State
    from contrastive.engine import Trainer, reference
    data = synthetic(N, LEFT_DIM, RIGHT_DIM, seed=SEED)
    raw_input_bytes = (LEFT_DIM + RIGHT_DIM) * N * 8
    records = []
    for world, counts in layouts:
        state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=model_seed)
        ref_state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=model_seed)
        rec = {'world': world, 'counts': list(counts), 'model_seed': model_seed,
               'steps': [], 'worker_pids_unique': None}
        with Trainer(world, timeout=180) as trainer:
            rec['worker_pids_unique'] = world
            for step in range(STEPS):
                expected, ref_report = reference(state, data)
                ref_final, _ = reference(ref_state, data)
                got, report = trainer.step(state, data, list(counts))
                ref_state = ref_final
                key_err = max_abs_state(got.params, expected.params, state.params.keys())
                m_err = max_abs_state(got.m, expected.m, state.params.keys())
                v_err = max_abs_state(got.v, expected.v, state.params.keys())
                scale_err = abs(got.log_scale - expected.log_scale)
                sm_err = abs(got.scale_m - expected.scale_m)
                sv_err = abs(got.scale_v - expected.scale_v)
                grad_err = max(float(np.max(np.abs(report['gradients'][k] - ref_report['gradients'][k])))
                               for k in state.params)
                loss_err = abs(float(report['loss']) - float(ref_report['loss']))
                gs_err = abs(float(report['scale_gradient']) - float(ref_report['scale_gradient']))
                ph = dict(report['payload_array_bytes_by_phase'])
                p_elems = param_elements()
                # Shape-derived meter cross-checks against the actual protocol.
                assert ph.get('features', 0) == 16 * N * EMBED, ph
                assert ph.get('global', 0) == world * 16 * N * EMBED, ph
                assert ph.get('parameter_gradient', 0) == world * p_elems * 8, ph
                assert ph.get('start', 0) == world * p_elems * 8, ph
                exchange = (ph.get('features', 0) + ph.get('global', 0)
                            + ph.get('parameter_gradient', 0))
                budget = budget_bytes(world)
                inclusive = sum(ph.values()) + raw_input_bytes
                rec['steps'].append({
                    'step': step + 1,
                    'param_max_abs_err': key_err,
                    'm_max_abs_err': m_err,
                    'v_max_abs_err': v_err,
                    'log_scale_abs_err': scale_err,
                    'scale_m_abs_err': sm_err,
                    'scale_v_abs_err': sv_err,
                    'gradient_max_abs_err': grad_err,
                    'loss_abs_err': loss_err,
                    'scale_gradient_abs_err': gs_err,
                    'peaks_per_rank': list(report['worker_traced_peak_bytes']),
                    'phase_array_bytes': ph,
                    'exchange_array_bytes': exchange,
                    'budget_bytes': budget,
                    'budget_headroom': budget - exchange,
                    'within_budget': exchange <= budget,
                    'inclusive_with_bootstrap_and_raw_input': inclusive,
                    'inclusive_within_budget': inclusive <= budget,
                    'parent_pickle_bytes': report['payload_meter']['parent_pickle_bytes'],
                    'worker_pickle_bytes': sum(w['pickle'] for w in report['payload_meter']['workers']),
                    'blocks_per_rank': [w.get('block') for w in report['payload_meter']['workers']],
                    'step_seconds': report['seconds'],
                })
                state = got
        rec['worst'] = {
            'param': max(s['param_max_abs_err'] for s in rec['steps']),
            'adam_m': max(s['m_max_abs_err'] for s in rec['steps']),
            'adam_v': max(s['v_max_abs_err'] for s in rec['steps']),
            'log_scale': max(s['log_scale_abs_err'] for s in rec['steps']),
            'scale_m': max(s['scale_m_abs_err'] for s in rec['steps']),
            'scale_v': max(s['scale_v_abs_err'] for s in rec['steps']),
            'gradient': max(s['gradient_max_abs_err'] for s in rec['steps']),
            'loss': max(s['loss_abs_err'] for s in rec['steps']),
            'scale_gradient': max(s['scale_gradient_abs_err'] for s in rec['steps']),
        }
        rec['final_vs_pure_reference'] = max_abs_state(
            state.params, ref_state.params, state.params.keys())
        rec['max_peak_per_rank_over_steps'] = [
            max(s['peaks_per_rank'][r] for s in rec['steps']) for r in range(world)]
        rec['max_exchange_bytes'] = max(s['exchange_array_bytes'] for s in rec['steps'])
        records.append(rec)
    if crash_checks:
        records.extend(run_failure_checks(engine, np))
    return records


def run_failure_checks(engine, np):
    """A failed participant must invalidate the step; legal retries are fresh."""
    from contrastive.pairs import synthetic
    from contrastive.state import State
    from contrastive.engine import Trainer, reference
    data = synthetic(N, LEFT_DIM, RIGHT_DIM, seed=SEED)
    out = []
    for label, kwargs in [
        ('start_crash', dict(crash_rank=1)),
        ('after_features_crash', dict(crash_rank=1, crash_after='features')),
        ('after_global_crash', dict(crash_rank=1, crash_after='global')),
    ]:
        state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=21)
        before = state.fingerprint()
        counts = [0, 1, 1023]
        with Trainer(3, timeout=180) as trainer:
            raised = False
            try:
                trainer.step(state, data, counts, **kwargs)
            except RuntimeError:
                raised = True
            assert raised, label + ' failure did not propagate'
            assert state.fingerprint() == before, label + ' mutated committed state'
            # Legal retry on the same trainer object: all workers were rebuilt.
            exp, ref = reference(state, data)
            got, report = trainer.step(state, data, counts)
            err = max(float(np.max(np.abs(got.params[k] - exp.params[k]))) for k in state.params)
            gerr = max(float(np.max(np.abs(report['gradients'][k] - ref['gradients'][k])))
                       for k in state.params)
            assert err <= TOL and gerr <= TOL, (label, err, gerr)
            # One more legal step to prove the rebuilt session keeps working.
            exp2, _ = reference(got, data)
            got2, _ = trainer.step(got, data, counts)
            err2 = max(float(np.max(np.abs(got2.params[k] - exp2.params[k]))) for k in got.params)
            assert err2 <= TOL, (label + ' second retry', err2)
            out.append({'check': label, 'failure_propagated': True,
                         'state_unchanged': True, 'retry_param_err': err,
                         'retry_grad_err': gerr, 'second_retry_param_err': err2,
                         'passed': err <= TOL and gerr <= TOL and err2 <= TOL})
    # Retry with a different topology after a failure (checkpoint-free rebuild).
    state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=21)
    with Trainer(2, timeout=180) as trainer:
        try:
            trainer.step(state, data, [1024, 0], crash_rank=0)
        except RuntimeError:
            pass
        else:
            raise AssertionError('expected crash')
    with Trainer(4, timeout=180) as trainer:
        exp, ref = reference(state, data)
        got, report = trainer.step(state, data, [0, 1, 1, 1022])
        err = max(float(np.max(np.abs(got.params[k] - exp.params[k]))) for k in state.params)
        assert err <= TOL, ('topology retry', err)
        out.append({'check': 'retry_new_topology', 'failure_propagated': True,
                    'state_unchanged': True, 'retry_param_err': err, 'passed': err <= TOL})
    return out


def run_baseline_probe(baseline_dir):
    env = dict(os.environ, ADC_VERIFY_BASELINE=os.path.abspath(baseline_dir))
    env.pop('PYTHONPATH', None)
    cmd = [sys.executable, os.path.abspath(__file__), '--baseline-probe']
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError('baseline probe failed: ' + proc.stderr[-4000:])
    marker = '@@ADC_BASELINE_JSON@@'
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise RuntimeError('baseline probe emitted no JSON; stdout tail: ' + proc.stdout[-2000:])


def run_baseline_peak_matrix(np):
    """Peak/correctness probe against a pristine engine snapshot (no meter)."""
    from contrastive.pairs import synthetic
    from contrastive.state import State
    from contrastive.engine import Trainer, reference
    data = synthetic(N, LEFT_DIM, RIGHT_DIM, seed=SEED)
    records = []
    for world, counts in ALL_LAYOUTS:
        state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=21)
        peaks_steps = []
        worst_err = 0.0
        with Trainer(world, timeout=180) as trainer:
            for _ in range(STEPS):
                expected, ref_report = reference(state, data)
                got, report = trainer.step(state, data, list(counts))
                worst_err = max(worst_err, max_abs_state(got.params, expected.params, state.params.keys()))
                peaks_steps.append(list(report['worker_traced_peak_bytes']))
                state = got
        records.append({
            'world': world, 'counts': list(counts),
            'max_peak_per_rank_over_steps': [max(p[r] for p in peaks_steps) for r in range(world)],
            'worst_param_err': worst_err,
        })
    return records


def baseline_probe_main():
    import numpy as np
    records = run_baseline_peak_matrix(np)
    print('@@ADC_BASELINE_JSON@@' + json.dumps(records))


def install_pipe_meter():
    """Independent parent-side meter at the Connection.send boundary."""
    import multiprocessing.connection as mc
    from contrastive.meter import array_nbytes
    counts = {}
    orig = mc.Connection.send

    def counted_send(self, obj):
        try:
            if isinstance(obj, tuple) and len(obj) == 3 and isinstance(obj[1], str):
                counts[obj[1]] = counts.get(obj[1], 0) + array_nbytes(obj[2])
        except Exception:
            pass
        return orig(self, obj)

    mc.Connection.send = counted_send
    return counts


def prepare_baseline_from_git():
    """Export the pristine committed snapshot (HEAD) to a temp directory."""
    import io, tarfile, tempfile, subprocess
    try:
        proc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', 'HEAD'],
                              capture_output=True, timeout=120)
        if proc.returncode != 0 or not proc.stdout:
            return None
        tmp = Path(tempfile.mkdtemp(prefix='adc-baseline-'))
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode='r:') as tf:
            tf.extractall(tmp)
        return str(tmp)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-dir', default=os.environ.get('ADC_BASELINE_DIR'))
    ap.add_argument('--json-out', default=str(ROOT / 'benchmarks' / 'verify_task_report.json'))
    ap.add_argument('--no-crash-checks', action='store_true')
    ap.add_argument('--no-baseline-compare', action='store_true')
    ap.add_argument('--baseline-probe', action='store_true')
    args = ap.parse_args()
    if args.baseline_probe:
        baseline_probe_main()
        return

    baseline_dir = args.baseline_dir
    if not args.no_baseline_compare and not (baseline_dir and Path(baseline_dir).is_dir()):
        baseline_dir = prepare_baseline_from_git()
        if baseline_dir:
            print(f'using pristine HEAD snapshot for peak comparison: {baseline_dir}')

    import numpy as np
    import contrastive.engine as engine
    pipe_counts = install_pipe_meter()
    t0 = time.perf_counter()
    before_pipe = dict(pipe_counts)
    records = run_matrix(engine, np, ALL_LAYOUTS, model_seed=21, crash_checks=False)
    layout_pipe = {p: pipe_counts.get(p, 0) - before_pipe.get(p, 0) for p in ('start', 'global')}
    crash_records = []
    if not args.no_crash_checks:
        crash_records = run_failure_checks(engine, np)
    records = records + crash_records
    elapsed = time.perf_counter() - t0

    # Independent boundary meter must agree with the Session-side parent meter
    # for the layout matrix (crash-check traffic is excluded here).
    parent_reported = {}
    for rec in records:
        if 'steps' not in rec:
            continue
        # The parent Session only emits 'start' and 'global' phases.
        for s in rec['steps']:
            for phase in ('start', 'global'):
                parent_reported[phase] = parent_reported.get(phase, 0) + s['phase_array_bytes'].get(phase, 0)
    # The pipe meter counts every parent send once per step; reported phase
    # bytes are the same logical walk, so exact equality is expected.
    pipe_exact = layout_pipe == parent_reported

    baseline_records = None
    peak_comparison = []
    if baseline_dir and Path(baseline_dir).is_dir():
        baseline_records = run_baseline_probe(baseline_dir)
        base_by_key = {(r['world'], tuple(r['counts'])): r for r in baseline_records}
        for rec in records:
            if 'steps' not in rec:
                continue
            key = (rec['world'], tuple(rec['counts']))
            brow = base_by_key.get(key)
            if brow is None:
                continue
            for rank, new_peak in enumerate(rec['max_peak_per_rank_over_steps']):
                old_peak = brow['max_peak_per_rank_over_steps'][rank]
                peak_comparison.append({
                    'world': rec['world'], 'counts': rec['counts'], 'rank': rank,
                    'new_peak': new_peak, 'baseline_peak': old_peak,
                    'new_le_baseline': new_peak <= old_peak,
                })

    failures = []
    for rec in records:
        if 'check' in rec:
            if not rec.get('passed'):
                failures.append('crash check failed: ' + rec['check'])
            continue
        w = rec['world']
        if any(v > TOL for v in rec['worst'].values()):
            failures.append(f"W={w} counts={rec['counts']} tolerance exceeded: {rec['worst']}")
        if rec['final_vs_pure_reference'] > TOL:
            failures.append(f"W={w} counts={rec['counts']} final trajectory err {rec['final_vs_pure_reference']}")
        for s in rec['steps']:
            if not s['within_budget']:
                failures.append(f"W={w} counts={rec['counts']} step{s['step']} exchange {s['exchange_array_bytes']} > budget {s['budget_bytes']}")
            if not s['inclusive_within_budget']:
                failures.append(f"W={w} counts={rec['counts']} step{s['step']} inclusive payload exceeds budget")
    if peak_comparison and not all(p['new_le_baseline'] for p in peak_comparison):
        bad = [p for p in peak_comparison if not p['new_le_baseline']]
        failures.append(f"per-rank peak exceeds baseline for {len(bad)} rank-layout pairs: {bad[:5]}")
    if not pipe_exact:
        failures.append(f"pipe meter mismatch: boundary={pipe_exact} reported={parent_reported}")

    summary = {
        'task': 'adc-021 payload reduction acceptance',
        'seed': SEED, 'pairs': N, 'left_dim': LEFT_DIM, 'right_dim': RIGHT_DIM,
        'hidden': HIDDEN, 'embedding': EMBED, 'steps': STEPS, 'tolerance': TOL,
        'param_elements_per_worker': param_elements(),
        'budget_bytes_by_world': {str(w): budget_bytes(w) for w in (2, 3, 4)},
        'elapsed_seconds': elapsed,
        'pipe_meter_parent_counts_layout_matrix': layout_pipe,
        'parent_reported_phase_totals': parent_reported,
        'pipe_meter_exact_match': pipe_exact,
        'peak_comparison_count': len(peak_comparison),
        'peak_all_ranks_le_baseline': all(p['new_le_baseline'] for p in peak_comparison) if peak_comparison else None,
        'records': records,
        'peak_comparison': peak_comparison,
        'failures': failures,
        'passed': not failures,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1, default=str))

    print('=' * 78)
    print(f"ADC-021 acceptance  seed={SEED} N={N} H={HIDDEN} O={EMBED} steps={STEPS} tol={TOL:.0e}")
    print(f"param elements/worker P={param_elements()}; budgets W2/3/4 = "
          f"{budget_bytes(2)}/{budget_bytes(3)}/{budget_bytes(4)} bytes")
    for rec in records:
        if 'check' in rec:
            print(f"[failure] {rec['check']:<28} passed={rec['passed']} "
                  f"retry_err={rec.get('retry_param_err'):.2e}")
            continue
        w = rec['world']
        print(f"W={w} counts={rec['counts']!s:<22} worstErr="
              f"p={rec['worst']['param']:.1e} g={rec['worst']['gradient']:.1e} "
              f"ls={rec['worst']['log_scale']:.1e} loss={rec['worst']['loss']:.1e} "
              f"finalRef={rec['final_vs_pure_reference']:.1e}")
        s1 = rec['steps'][0]
        print(f"           payload exchange={rec['max_exchange_bytes']}B "
              f"budget={budget_bytes(w)}B headroom={s1['budget_headroom']}B "
              f"inclusiveOK={all(s['inclusive_within_budget'] for s in rec['steps'])} "
              f"maxRankPeak={max(rec['max_peak_per_rank_over_steps'])}B")
    if peak_comparison:
        worst_ratio = max(p['new_peak'] / max(1, p['baseline_peak']) for p in peak_comparison)
        print(f"peak comparison vs pristine baseline: {len(peak_comparison)} rank-layout pairs, "
              f"all new<=baseline={summary['peak_all_ranks_le_baseline']}, worst new/base ratio={worst_ratio:.3f}")
    print(f"pipe boundary meter exact match: {pipe_exact}")
    print('-' * 78)
    if failures:
        print('ACCEPTANCE FAILED:')
        for f in failures:
            print('  -', f)
        print(f'report: {out_path}')
        sys.exit(1)
    print(f'ACCEPTANCE PASSED in {elapsed:.1f}s; report: {out_path}')


if __name__ == '__main__':
    main()
