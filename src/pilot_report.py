"""Pilot table for src/pilot_sink.sh: per-fold metrics, paired deltas over seeds, 2 x 2 interaction."""

import argparse
import json
import re
from pathlib import Path

FOLDS = ('Market1501', 'PA100k', 'PETA')
CELLS = ('linear', 'query', 'tq_last', 'tq_last_m', 'tq_multi', 'tq_multi_m')
METRICS = ('Challenge_Avg', 'mA', 'Inst_F1')


def load(root, prefix):
    """{(cell, seed, fold): row}"""
    out = {}
    for d in root.glob(f'{prefix}_*_s*'):
        m = re.fullmatch(re.escape(prefix) + r'_(.+)_s(\d+)', d.name)
        if not m or m.group(1) not in CELLS:
            continue
        for f in FOLDS:
            p = d / f / 'metrics.json'
            if p.exists():
                js = json.loads(p.read_text())
                row = {k: js['prepare']['cc'][k] for k in METRICS}
                sf = [h['sink_frac'] for h in js.get('history', []) if 'sink_frac' in h]
                row['sink_frac'] = sf[-1] if sf else None
                out[m.group(1), int(m.group(2)), f] = row
    return out


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(v, sign=False):
    return '   -   ' if v is None else (f'{v:+.4f}' if sign else f'{v:.4f}')


def spread(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '      -'
    s = f'{sum(vals) / len(vals):+.4f}'
    return s + (f' [{min(vals):+.4f},{max(vals):+.4f}]' if len(vals) > 1 else '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('prefix', help='e.g. sink_pel_ft or sink_pel_frozen')
    p.add_argument('--root', type=Path, default=Path('runs/lodo'))
    p.add_argument('--probe', type=Path, default=None, help='Stage A folder (default runs/sink_probe/<arch>)')
    args = p.parse_args()
    r = load(args.root, args.prefix)
    if not r:
        raise SystemExit(f'no metrics under {args.root}/{args.prefix}_<cell>_s<seed>')
    seeds = sorted({s for _, s, _ in r})
    mode = 'ft' if args.prefix.endswith('_ft') else 'frozen' if args.prefix.endswith('_frozen') else '?'
    arch = args.prefix.split('_')[1] if args.prefix.count('_') >= 2 else ''
    probe = args.probe or Path('runs/sink_probe') / arch
    print(f'pilot {args.prefix}: mode {mode}, seeds {seeds}')
    if (probe / 'verdict.json').exists():
        s = json.loads((probe / 'verdict.json').read_text())['signals']
        print('Stage A: ' + ', '.join(f'{k} {v["status"]}' for k, v in s.items() if isinstance(v, dict))
              + f' -> go {s["go"]}')
    else:
        print('Stage A: no verdict found')
    if mode != 'ft':
        print('NOTE: frozen backbone. Any patch-token head tends to beat a linear probe here; read the 2 x 2 contrasts,'
              ' not "beats linear". The claim is only tested in ft mode.')
    get = lambda c, s, f, k: r.get((c, s, f), {}).get(k)

    def cell_mean(c, f, k):
        return mean([get(c, s, f, k) for s in seeds])

    def paired(fn, f, k):  # per-seed values of a contrast for fold f
        return [fn(s, f, k) for s in seeds]

    for k in METRICS:
        print(f'\n{k} (held-out, calibrated; cells averaged over seeds; deltas mean [min, max] over seeds)')
        print(f'{"cell":11s} ' + ' '.join(f'{f[:9]:>9s}' for f in FOLDS) + '     mean   vs linear                vs query')
        for c in CELLS:
            vals = [cell_mean(c, f, k) for f in FOLDS]
            m = mean(vals) if None not in vals else None

            def delta(ref):
                def fn(s, f, k):
                    a, b = get(c, s, f, k), get(ref, s, f, k)
                    return None if a is None or b is None else a - b
                per_seed = [mean([fn(s, f, k) for f in FOLDS]) for s in seeds]
                return spread(per_seed)
            print(f'{c:11s} ' + ' '.join(f'{fmt(v):>9s}' for v in vals) + f'  {fmt(m):>7s}  {delta("linear"):24s} {delta("query")}')

        def inter(s, f, k):
            v = [get(c, s, f, k) for c in ('tq_multi_m', 'tq_multi', 'tq_last_m', 'tq_last')]
            return None if None in v else (v[0] - v[1]) - (v[2] - v[3])

        def mask_gain(cells):
            return lambda s, f, k: (None if get(cells[0], s, f, k) is None or get(cells[1], s, f, k) is None
                                    else get(cells[0], s, f, k) - get(cells[1], s, f, k))
        for name, fn in (('mask|last', mask_gain(('tq_last_m', 'tq_last'))),
                         ('mask|multi', mask_gain(('tq_multi_m', 'tq_multi'))), ('interaction', inter)):
            per_fold = [spread(paired(fn, f, k)) for f in FOLDS]
            overall = spread([mean([fn(s, f, k) for f in FOLDS]) for s in seeds])
            print(f'{name:11s} ' + ' | '.join(per_fold) + f'  || mean {overall}')
    sf = {c: mean([get(c, s, f, 'sink_frac') for s in seeds for f in FOLDS]) for c in ('tq_last_m', 'tq_multi_m')}
    print('\nkeys masked (last batch, mean): ' + ', '.join(f'{c} {fmt(v)}' for c, v in sf.items()))
    full = [cell_mean('tq_multi_m', f, 'Challenge_Avg') for f in FOLDS]
    if None not in full:
        beats = all(cell_mean('tq_multi_m', f, k) > cell_mean(c, f, k)
                    for f in FOLDS for k in ('Challenge_Avg', 'mA') for c in CELLS
                    if c != 'tq_multi_m' and cell_mean(c, f, k) is not None)
        label = 'claim check' if mode == 'ft' else 'claim check (frozen, NOT the claim)'
        print(f'{label}: multi+mask beats every other cell on Challenge_Avg and mA in every fold: {beats}')


if __name__ == '__main__':
    main()
