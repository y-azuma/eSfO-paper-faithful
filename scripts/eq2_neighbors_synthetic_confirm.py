"""Precommitted repeat of Eq. (2)'s truth-labelled fixture, seed-only change."""
import argparse
from dataclasses import replace
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from unittest.mock import patch

import numpy as np

from esfo.config import REFERENCE_FRONTEND, reference_mismatches
from esfo.efast import native_available
from esfo.experimental import run_frontend_raw_sensitivity
from esfo.frontend import run_frontend_raw
from eq2_neighbors_synthetic import measure, render_events


ROOT = Path(__file__).resolve().parent.parent
TRACKED = ('docs/eq2_neighbor_synthetic_protocol.md', 'docs/eq2_neighbor_synthetic_confirm_protocol.md',
           'scripts/eq2_neighbors_synthetic.py', 'scripts/eq2_neighbors_synthetic_confirm.py',
           'esfo/config.py', 'esfo/frontend.py', 'esfo/data.py', 'esfo/efast.py',
           'esfo/_efast_native.pyx', 'esfo/tracks.py', 'esfo/experimental.py')


def frozen_files(commit):
    def at(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args])
    if not re.fullmatch('[0-9a-f]{40}', commit) or at('rev-parse', 'HEAD').decode().strip() != commit:
        raise ValueError('require the exact full preregistered commit as HEAD')
    result = {}
    for name in TRACKED:
        blob = at('show', f'{commit}:{name}')
        if (ROOT / name).read_bytes() != blob:
            raise ValueError(f'committed bytes do not match for {name}')
        result[name] = sha256(blob).hexdigest()
    return result


def recovery(metrics, emitted):
    table = list(metrics['centers_by_track_then_physical_id'].values())
    best = np.max(table, axis=0) if table else np.zeros(len(emitted), dtype=np.int64)
    if np.any(emitted == 0) or np.any(best > emitted):
        raise ValueError('invalid center truth counts')
    return dict(emitted_centers_by_id=emitted.tolist(), best_single_track_center_counts=best.tolist(),
                best_single_track_fractions=(best / emitted).tolist(),
                missing=np.flatnonzero(best == 0).tolist(),
                weak=np.flatnonzero((best > 0) & (4 * best < emitted)).tolist(),
                recovered=np.flatnonzero(4 * best >= emitted).tolist())


def fingerprint(*arrays):
    return sha256(np.stack(arrays, axis=1).astype('<i8', copy=False).tobytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--commit', required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error(f'refusing to overwrite {args.out}')
    digests = frozen_files(args.commit)
    # The original generator's source and fingerprint are kept intact. Only
    # its one local RNG constructor is intercepted, while *rendering* only.
    rng = np.random.default_rng(20261204)
    with patch.object(np.random, 'default_rng', return_value=rng) as new_rng:
        events, truth, n_ids = render_events()
        new_rng.assert_called_once_with(20261203)
    emitted = np.bincount(truth[truth >= 0], minlength=n_ids)
    cfg = replace(REFERENCE_FRONTEND, density_neighbors='corner_events')
    raw = run_frontend_raw(events)
    alt = run_frontend_raw_sensitivity(events, cfg).result
    if not np.array_equal(raw.corner_mask, alt.corner_mask):
        raise RuntimeError('eFAST masks differ')
    summary = dict(scope='prospective repeat with new uniform noise; trajectories shared with v1',
                   seed=20261204, commit=args.commit, method_sha=digests,
                   input_sha256=fingerprint(events.t_us, events.x, events.y, events.p),
                   scoring_truth_sha256=fingerprint(truth), n_events=len(truth), physical_ids=n_ids,
                   native_efast=native_available(), python=platform.python_version(), host=platform.system(),
                   packages={k: importlib.metadata.version(k) for k in
                             ['numpy', 'scipy', 'hdbscan', 'scikit-learn']}, mismatches=reference_mismatches(cfg))
    for name, result in [('raw_events', raw), ('corner_events', alt)]:
        arm = measure(events, truth, n_ids, result)
        arm['recovery25'] = recovery(arm, emitted)
        summary[name] = arm
    with args.out.open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
