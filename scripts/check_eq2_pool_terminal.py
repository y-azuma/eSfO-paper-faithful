"""Offline consistency check of downloaded small Eq.(2) receipts; no rerun or network.

Usage: python3 scripts/check_eq2_pool_terminal.py RUN_RECEIPT_ROOT --preflight FILE
Preserve the host's corner_events/{frontend,backend} directory layout.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                             allow_nan=False).encode())


def eq(label, actual, expected):
    if actual != expected:
        raise ValueError(f'invariant failed: {label}')


def check(root, preflight):
    def read(path):
        return json.loads(path.read_bytes())
    attempt = read(root / 'host_attempt.json')
    resource = read(root / 'host_resource.json')
    pre = read(preflight)
    eq('preflight bytes', digest(preflight.read_bytes()), attempt['preflight_sha256'])
    for k in ('image', 'driver_sha256', 'supervisor_sha256'):
        eq('attempt vs. preflight '+k, attempt[k], pre[k])
    eq('preflight passed, removed, exercised real COLMAP', (pre['status'], pre['removed'],
       pre['result']['fixed_linux_colmap_stage_executed'], pre['result']['public_data_used']),
       ('passed', True, True, False))
    eq('authorized driver', attempt['approval']['driver_sha256'], attempt['driver_sha256'])
    eq('approved root', attempt['approval']['root'], 'fig7-eq2-corner-neighbors-v1')
    common = dict(elapsed_s=resource['elapsed_s'], container_removed=resource['removed'],
                  terminal_reason=resource['censor_or_error'], oom=resource['oom'],
                  exit_code=resource['exit_code'], container_id=resource['container'])
    # A censored run is reported separately and never converted into zero inliers.
    if resource['censor_or_error'] is not None or resource['oom'] or resource['exit_code'] != 0:
        return dict(**common, status='host_censored_or_error; not evidence of zero inliers')
    eq('successful container removed', resource['removed'], True)
    arm = root / 'corner_events'
    comp = read(arm / 'comparison.json')
    front = read(arm / 'frontend/summary.json')
    back = read(arm / 'backend/backend_summary.json')
    scene_path = arm / 'backend/scene_result.json'
    scene = read(scene_path)
    oldf, oldb = comp['raw_events']['frontend'], comp['raw_events']['backend']
    eq('comparison schema/scope', (comp['schema'], comp['scene'], comp['control_is_archived']),
       ('esfo-fig7-density-pool-comparison-v1','hubble-diagonal-fast',True))
    eq('candidate copies', comp['corner_events'], dict(frontend=front, backend=back))
    eq('driver digest', comp['driver_sha256'], attempt['driver_sha256'])
    eq('input digest', comp['input_identity_sha256'], front['input_identity_sha256'])
    for k in ('event_count','duration_us','corner_count','corner_mask_sha256','logical_window_count',
              'scene','unit','window_width_ms','metric_units_per_us','input_identity_sha256','whole_sequence'):
        eq('paired invariance '+k, front[k], oldf[k])
    eq('original fixed support', [oldf[k] for k in ('event_count','duration_us','logical_window_count',
       'corner_count','expected_positive_raw_pairs','expected_raw_correspondence_rows')],
       [20674726,59991863,1998,1079393,137817,226275])
    eq('only one departure', front['reference_mismatches'],
       ["density_neighbors: expected 'raw_events', got 'corner_events'"])
    eq('eq2 polarity total', sum(v['kept_count'] for v in front['density_score_by_polarity'].values()),
       front['density_kept_corner_count'])
    eq('eq2 polarity candidates', sum(v['candidate_count'] for v in front['density_score_by_polarity'].values()),
       front['corner_count'])
    eq('observations', front['after_track_merge_observations']['total'], front['observation_count'])
    ident = back['frontend_identity']
    for k, wanted in [('summary_sha256', canonical(front)), ('views_sha256',front['artifacts']['views']['sha256']),
                      ('frontend_config_sha256',canonical(front['frontend_config'])),
                      ('density_neighbors','corner_events'), ('reference_mismatches',front['reference_mismatches']),
                      ('input_identity_sha256',comp['input_identity_sha256']), ('driver_sha256',comp['driver_sha256'])]:
        eq('backend binding '+k, ident[k], wanted)
    eq('scene file bytes', digest(scene_path.read_bytes()), back['scene_result_sha256'])
    eq('frozen backend runtime', [back['code'],back['dependencies']], [oldb['code'],oldb['dependencies']])
    eq('container image', back['dependencies']['image_id'], attempt['image'])
    eq('scene outcome', [scene[k] for k in ('scene','status','first_failure')],
       [back[k] for k in ('scene','status','first_failure')])
    eq('stages', back['stages'], [{k:s[k] for k in ('stage','status','fingerprint')} for s in scene['stages']])
    for st in scene['stages']:
        eq('stage binding '+st['stage'], st['config']['external_frontend'], ident)
        payload = {k:st[k] for k in ('stage','config','input_identity','code_identity','dependencies')}
        eq('stage fingerprint '+st['stage'], st['fingerprint'], canonical(dict(schema='esfo-stage-v1', **payload)))
    if not comp['usable_candidate_pair_counts'] or back['pair_stats_limitation'] is not None:
        return dict(**common, status='algorithm terminal but pair counts unavailable',
                    first_failure=back['first_failure'], stages=back['stages'])
    stats = back['pair_stats']
    rp, vp = stats['raw'], stats['verified']
    eq('raw rows', rp['total_rows'], front['expected_raw_correspondence_rows'])
    eq('expected by tracks', rp['total_rows'], back['expected_raw_correspondence_rows_from_track_membership'])
    eq('raw pairs', rp['positive_pairs'], front['expected_positive_raw_pairs'])
    eq('all pairs verified', [stats['raw_pairs_missing_geometry_record'],stats['unexpected_geometry_pairs'],
                              vp['recorded_pairs']], [0,0,rp['recorded_pairs']])
    if back['first_failure'] and back['first_failure'].get('detail_code') == 'no_verified_pairs':
        eq('actual zero inliers under no_verified_pairs', [vp['positive_pairs'],vp['total_rows'],
           vp['max_rows_per_pair'],back['orbit_accepted'],back['status']], [0,0,0,False,'failed'])
    return dict(**common, status='terminal_receipts_consistent', first_failure=back['first_failure'],
                support_per_window=front['after_track_merge_observations'], raw=rp, verified=vp,
                orbit_accepted=back['orbit_accepted'], stage_fingerprints_verified=len(back['stages']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--preflight',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(check(args.root,args.preflight),indent=2,ensure_ascii=False))
