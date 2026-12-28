# -*- coding: utf-8 -*-
"""One metric vocabulary for the clutter-grasp evaluations (board task T-14).

There are two evaluation scripts in this repo and they were written independently:

  scripts/eval_clutter.py         official main evaluator (6 cells: curriculum 0/1/2 x perception
                                  on/off, expert or PPO policy) -> <out-dir>/eval.csv
  scripts/eval_clutter_policy.py  supplementary evaluator (one checkpoint, extra latency detail)
                                  -> <out-dir>/eval_episodes.csv

Their numbers cannot be compared directly: different column names (wall_s vs wall_time_s,
peak_force vs force_max, action_jerk vs act_smooth_mean, active vs n_objects, placed vs
placed_count), different failure taxonomies (mine: no_grasp / grasp_no_place / incomplete; theirs:
timeout_no_grasp / timeout_grasp_no_lift / timeout_no_place / timeout_partial_place / other).

This module is the single source of truth for both, without editing either script:

  * CANON_FAIL_CLASSES / classify()  — the failure taxonomy every report should use. It refines a
    plain 'timeout' by the milestones the episode actually reached, so "0 grabs" and "grabbed but
    never placed" stop hiding behind the same label.
  * wilson()                         — the Wilson 95% CI already used by both scripts.
  * load_episodes()                  — reads either eval.csv or eval_episodes.csv, detects which
    schema it is by its header, and normalises it to CANON_EPISODE_COLUMNS.
  * summarize()                      — per-cell / overall aggregates with CI and failure mix.
  * main()                           — two CLIs:
        normalize <in.csv|dir> -o <out.csv>      rewrite a run into the canonical schema
        compare <dir-or-csv> <dir-or-csv> ...    side-by-side table of several runs

Usage (plain Python, no motrixsim needed — CSV only):
  & '<sim venv>\\Scripts\\python.exe' scripts/eval_metrics.py compare `
      logs/evals/eval_run23_latest_perc logs/evals/eval_run23_latest_noperc
  & '<sim venv>\\Scripts\\python.exe' scripts/eval_metrics.py normalize `
      logs/evals/eval_run23_latest_perc -o logs/evals/run23_canon.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

CONTROL_HZ = 50.0     # ClutterEnv runs at 50 Hz; sim_time_s is derived from steps when absent

# The one failure vocabulary. 'success' is a class too, so a mix can be printed without a special case.
CANON_FAIL_CLASSES = ('success', 'crush', 'fell',
                      'timeout_no_grasp', 'timeout_grasp_no_lift', 'timeout_no_place',
                      'timeout_partial_place', 'other')

CANON_EPISODE_COLUMNS = [
    'run', 'label', 'cell', 'curriculum', 'perception', 'seed', 'policy',
    'success', 'fail', 'fail_class',
    'steps', 'sim_time_s', 'wall_time_s',
    'return', 'phi',
    'n_objects', 'placed_count', 'place_frac',
    'grasp', 'lift', 'orient', 'place', 'drop', 'disturb',
    'force_max', 'force_mean', 'overforce_frac',
    'act_smooth_mean', 'act_smooth_p95',
    'step_ms_mean', 'step_ms_p95', 'perc_step_ms_mean', 'nonperc_step_ms_mean', 'n_perc_steps',
]


# ---------------------------------------------------------------------- stats
def wilson(k, n, z=1.96):
    """Wilson score 95% interval; identical formula in both eval scripts."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def classify(success, fail, milestones):
    """Canonical failure class. Mirrors eval_clutter_policy.py's fail_stage and extends it with the
    terminal reasons ('crush'/'fell') that script keeps verbatim."""
    ms = set(milestones or [])
    if success:
        return 'success'
    if fail in ('crush', 'fell'):
        return fail
    if fail == 'timeout':
        if 'grasp' not in ms:
            return 'timeout_no_grasp'
        if 'lift' not in ms:
            return 'timeout_grasp_no_lift'
        if 'place' not in ms:
            return 'timeout_no_place'
        return 'timeout_partial_place'
    if fail:                     # unknown terminal reason — keep it visible instead of hiding it
        return 'other'
    # no terminal reason recorded (episode stopped by the expert/caller): infer from milestones
    if 'grasp' not in ms:
        return 'timeout_no_grasp'
    if 'place' not in ms:
        return 'timeout_no_place'
    return 'other'


# ---------------------------------------------------------------------- schema detection
def _num(v, default=None):
    if v is None or v == '':
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f


def _milestones_from_row(row):
    if row.get('milestones'):
        return [m for m in str(row['milestones']).split('|') if m]
    return [k for k in ('grasp', 'lift', 'orient', 'place', 'drop', 'disturb')
            if str(row.get(k, '0')).strip() not in ('', '0', '0.0', 'False')]


def _which_schema(fields):
    fields = set(fields)
    if {'wall_s', 'action_jerk', 'peak_force'} & fields:
        return 'eval_clutter'          # Doubao's main evaluator
    if {'wall_time_s', 'act_smooth_mean', 'force_max'} & fields:
        return 'eval_policy'           # Trae-Lenovo's supplementary evaluator
    raise SystemExit('unrecognised episode CSV header: %s' % ', '.join(sorted(fields)))


def _canon_row_eval_clutter(row, run):
    ms = _milestones_from_row(row)
    steps = _num(row.get('steps'))
    return {
        'run': run,
        'label': row.get('policy') or '',
        'cell': row.get('cell') or '',
        'curriculum': row.get('curriculum'),
        'perception': row.get('perception'),
        'seed': row.get('seed'),
        'policy': row.get('policy') or '',
        'success': int(_num(row.get('success'), 0) or 0),
        'fail': row.get('fail') or '',
        'fail_class': classify(_num(row.get('success'), 0) == 1, row.get('fail') or None, ms),
        'steps': steps,
        'sim_time_s': round(steps / CONTROL_HZ, 2) if steps is not None else '',
        'wall_time_s': _num(row.get('wall_s')),
        'return': _num(row.get('return')),
        'phi': _num(row.get('phi')),
        'n_objects': _num(row.get('active')),
        'placed_count': _num(row.get('placed')),
        'place_frac': _num(row.get('frac_place')),
        'grasp': int('grasp' in ms), 'lift': int('lift' in ms), 'orient': int('orient' in ms),
        'place': int('place' in ms), 'drop': int('drop' in ms), 'disturb': int('disturb' in ms),
        'force_max': _num(row.get('peak_force')),
        'force_mean': '',
        'overforce_frac': '',
        'act_smooth_mean': _num(row.get('action_jerk')),
        'act_smooth_p95': '',
        'step_ms_mean': _num(row.get('ms_step_mean')),
        'step_ms_p95': _num(row.get('ms_step_p95')),
        'perc_step_ms_mean': _num(row.get('ms_perc_mean')),
        'nonperc_step_ms_mean': '',
        'n_perc_steps': '',
    }


def _canon_row_eval_policy(row, run):
    ms = _milestones_from_row(row)
    fail = row.get('fail') or ''
    success = _num(row.get('success'), 0) == 1
    return {
        'run': run,
        'label': row.get('label') or '',
        'cell': '',
        'curriculum': row.get('curriculum'),
        'perception': row.get('perception'),
        'seed': row.get('seed'),
        'policy': row.get('label') or '',
        'success': int(success),
        'fail': fail,
        'fail_class': classify(success, fail or None, ms),
        'steps': _num(row.get('steps')),
        'sim_time_s': _num(row.get('sim_time_s')),
        'wall_time_s': _num(row.get('wall_time_s')),
        'return': _num(row.get('return')),
        'phi': _num(row.get('phi')),
        'n_objects': _num(row.get('n_objects')),
        'placed_count': _num(row.get('placed_count')),
        'place_frac': _num(row.get('place_frac')),
        'grasp': int('grasp' in ms), 'lift': int('lift' in ms), 'orient': int('orient' in ms),
        'place': int('place' in ms), 'drop': int('drop' in ms), 'disturb': int('disturb' in ms),
        'force_max': _num(row.get('force_max')),
        'force_mean': _num(row.get('force_mean')),
        'overforce_frac': _num(row.get('overforce_frac')),
        'act_smooth_mean': _num(row.get('act_smooth_mean')),
        'act_smooth_p95': _num(row.get('act_smooth_p95')),
        'step_ms_mean': _num(row.get('step_ms_mean')),
        'step_ms_p95': _num(row.get('step_ms_p95')),
        'perc_step_ms_mean': _num(row.get('perc_step_ms_mean')),
        'nonperc_step_ms_mean': _num(row.get('nonperc_step_ms_mean')),
        'n_perc_steps': _num(row.get('n_perc_steps')),
    }


def load_episodes(path):
    """Read either episode CSV and return canonical rows. Accepts a file or a directory
    (a directory is searched for eval.csv / eval_episodes.csv)."""
    if os.path.isdir(path):
        for name in ('eval.csv', 'eval_episodes.csv'):
            cand = os.path.join(path, name)
            if os.path.isfile(cand):
                path = cand
                break
        else:
            hits = sorted(glob.glob(os.path.join(path, '*.csv')))
            if not hits:
                raise SystemExit('no episode CSV in %s' % path)
            path = hits[0]
    run = os.path.basename(os.path.dirname(os.path.abspath(path))) or os.path.basename(path)
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        schema = _which_schema(reader.fieldnames or [])
        rows = [(_canon_row_eval_clutter(r, run) if schema == 'eval_clutter'
                 else _canon_row_eval_policy(r, run)) for r in reader]
    for i, r in enumerate(rows):
        if not r.get('cell'):
            cur = r.get('curriculum')
            perc = _num(r.get('perception'), 0)
            r['cell'] = 'c%s_%s' % (cur, 'perc' if perc else 'noperc')
    return run, schema, path, rows


# ---------------------------------------------------------------------- aggregates
def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def summarize(rows, keys):
    groups, order = {}, []
    for r in rows:
        k = tuple(r.get(x) for x in keys)
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(r)
    out = []
    for k in order:
        g = groups[k]
        n = len(g)
        ok = sum(r['success'] for r in g)
        lo, hi = wilson(ok, n)
        fails = {}
        for r in g:
            fails[r['fail_class']] = fails.get(r['fail_class'], 0) + 1
        entry = dict(zip(keys, k))
        entry.update({
            'episodes': n, 'success_n': ok,
            'success_rate': round(ok / n, 4) if n else 0.0,
            'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
            'grasp_rate': round(sum(r['grasp'] for r in g) / n, 4) if n else 0.0,
            'lift_rate': round(sum(r['lift'] for r in g) / n, 4) if n else 0.0,
            'place_rate': round(sum(r['place'] for r in g) / n, 4) if n else 0.0,
            'place_frac_mean': _mean([r['place_frac'] for r in g]),
            'steps_mean': _mean([r['steps'] for r in g]),
            'return_mean': _mean([r['return'] for r in g]),
            'phi_mean': _mean([r['phi'] for r in g]),
            'force_max_p95': None,
            'act_smooth_mean': _mean([r['act_smooth_mean'] for r in g]),
            'step_ms_mean': _mean([r['step_ms_mean'] for r in g]),
            'fail_classes': dict(sorted(fails.items())),
        })
        fx = sorted(r['force_max'] for r in g if isinstance(r['force_max'], (int, float)))
        if fx:
            entry['force_max_p95'] = fx[max(0, int(round(0.95 * (len(fx) - 1))))]
        out.append(entry)
    return out


def _fmt(v, nd=4):
    if v is None:
        return '-'
    if isinstance(v, float):
        return ('%.' + str(nd) + 'f') % v
    return str(v)


def print_summary(title, summary, keys):
    print('\n### %s' % title, flush=True)
    head = [' | '.join(keys), 'n', 'success', '95% CI', 'grasp', 'place', 'fail mix']
    print('| ' + ' | '.join(head) + ' |', flush=True)
    print('|' + '---|' * len(head), flush=True)
    for r in summary:
        key = ' / '.join(_fmt(r.get(k)) for k in keys)
        print('| %s | %d | %s | %s-%s | %s | %s | %s |' % (
            key, r['episodes'], _fmt(r['success_rate']), _fmt(r['ci95_low'], 3),
            _fmt(r['ci95_high'], 3), _fmt(r['grasp_rate'], 3), _fmt(r['place_rate'], 3),
            ', '.join('%s=%d' % kv for kv in r['fail_classes'].items()) or '-'), flush=True)


# ---------------------------------------------------------------------- CLI
def cmd_normalize(args):
    run, schema, path, rows = load_episodes(args.source)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(path)), 'eval_canon.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CANON_EPISODE_COLUMNS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('[eval_metrics] %s (%s, %d episodes) -> %s' % (path, schema, len(rows), out), flush=True)
    summary = summarize(rows, ['run', 'cell', 'curriculum', 'perception'])
    json_path = os.path.splitext(out)[0] + '_summary.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'source': path, 'schema': schema, 'cells': summary}, f,
                  ensure_ascii=False, indent=2)
    print_summary(os.path.basename(out), summary, ['cell', 'curriculum', 'perception'])
    print('[eval_metrics] summary -> %s' % json_path, flush=True)


def cmd_compare(args):
    sources = []
    for s in args.sources:
        run, schema, path, rows = load_episodes(s)
        sources.append((run, schema, path, rows))
    print('\n## runs compared\n')
    for run, schema, path, rows in sources:
        print('- **%s** — schema `%s`, %d episodes, `%s`' % (run, schema, len(rows), path), flush=True)

    print_summary('overall', summarize([r for _, _, _, rows in sources for r in rows],
                                       ['run', 'label']), ['run', 'label'])
    print_summary('per cell', summarize([r for _, _, _, rows in sources for r in rows],
                                        ['run', 'cell', 'curriculum', 'perception']),
                  ['run', 'cell', 'curriculum', 'perception'])
    if args.out:
        with open(args.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=CANON_EPISODE_COLUMNS, extrasaction='ignore')
            w.writeheader()
            for _, _, _, rows in sources:
                w.writerows(rows)
        print('\n[eval_metrics] merged canonical CSV -> %s' % args.out, flush=True)


def main():
    ap = argparse.ArgumentParser(description='Canonical metric vocabulary for clutter-grasp evals.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    n = sub.add_parser('normalize', help='rewrite one run into the canonical episode schema')
    n.add_argument('source', help='eval.csv / eval_episodes.csv / the out-dir holding one')
    n.add_argument('-o', '--out', default='', help='output CSV (default: <run>/eval_canon.csv)')
    n.set_defaults(func=cmd_normalize)

    c = sub.add_parser('compare', help='side-by-side table for several runs')
    c.add_argument('sources', nargs='+', help='out-dirs or CSVs')
    c.add_argument('-o', '--out', default='', help='optional merged canonical CSV')
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    return args.func(args) or 0


if __name__ == '__main__':
    sys.exit(main())
