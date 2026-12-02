# Transcript of the one-off, read-only PREVIOUS Fig. 7 frontend investigation.
# Not imported by the evaluator. No model, mapper, or public rerun authorization.
from pathlib import Path
import json, math
import numpy as np
from esfo.config import REFERENCE_FRONTEND
from esfo.frontend import run_frontend_raw
from esfo.provenance import file_sha256
from esfo.topspin_input import inspect_topspin_scene, load_topspin_scene
scene = inspect_topspin_scene(Path('/input/raw'), Path('/input/archives'), 'hubble-diagonal-fast')
events = load_topspin_scene(scene)
result = run_frontend_raw(events)
delta = REFERENCE_FRONTEND.track_window_ms
duration = (int(events.t_us[-1]) - int(events.t_us[0])) / 1000.0
size = math.floor(duration / delta) - 1
bounds = delta * np.arange(size + 2)
clusters = result.clustering.clusters
assert len(clusters) == 1792 and size == 1998
pre = np.zeros(size + 1, dtype=np.int64)
for cluster in clusters:
    windows = np.unique(np.searchsorted(bounds, cluster.points_txy[:, 0], side='left') - 1)
    pre[windows[(1 <= windows) & (windows <= size)]] += 1
obs = result.observations
path = Path('/old/work/02_frontend/raw_eq4_observations.npz')
checkpoint = json.loads(Path('/old/stages/02_frontend.stage.json').read_text())
assert file_sha256(path) == checkpoint['record']['output_files']['raw_eq4_observations']['sha256']
with np.load(path, allow_pickle=False) as prior:
    for key, attr in [('track_ids','track_id'), ('window_indices','window_index'), ('event_counts','event_count')]:
        assert np.array_equal(prior[key], [getattr(row, attr) for row in obs]), key
    assert np.array_equal(prior['xy'].view(np.uint64), np.array([(row.x,row.y) for row in obs]).view(np.uint64))
    assert np.array_equal(prior['time_ms'].view(np.uint64), np.array([row.time_ms for row in obs]).view(np.uint64))
    post = np.bincount(prior['window_indices'], minlength=size + 1)[1:]
pre = pre[1:]
assert np.all(pre >= post)
def stats(x):
    return {'total': int(x.sum()), 'median': float(np.median(x)), 'p95': float(np.percentile(x,95)),
            'max': int(x.max()), 'windows_ge_15': int(np.count_nonzero(x >= 15)),
            'windows_ge_25': int(np.count_nonzero(x >= 25))}
print(json.dumps({'scene':scene.scene_name,'existing_eq4_observations_exact':True,'windows':size,
  'before_track_merge_hdbscan_clusters':stats(pre),
  'after_track_merge_observations':stats(post),
  'windows_reduced':int(np.count_nonzero(pre != post)),
  'max_reduction':int((pre-post).max())},sort_keys=True))
