"""Sequential, train-only public-validation screening. No leaderboard submission.

Validation selects checkpoints: results are development scores, not independent tests.
The existing metric and training-derived availability heuristic are retained and disclosed.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT.parent / 'upar2027_official'
OUT = ROOT / 'runs/q1_public_screening_v1'


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def audit():
    summary, paths, headers = {}, {}, []
    for split in ('train', 'val'):
        csv_path = OFFICIAL / f'data/annotations/task1/{split}/gt.csv'
        with csv_path.open() as f:
            reader = csv.reader(f)
            headers.append(next(reader))
            rows = list(reader)
        paths[split] = [r[0] for r in rows]
        y = np.array([r[1:] for r in rows], dtype=float)
        assert np.isin(y, [0, 1]).all()
        missing = [p for p in paths[split] if not (ROOT / 'data/public' / p).is_file()]
        ds = np.array([p.split('/')[0] for p in paths[split]])
        summary[split] = {
            'images': len(rows), 'csv_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            'missing_count': len(missing), 'missing_examples': missing[:5],
            'duplicate_paths': len(rows) - len(set(paths[split])),
            'domains': {d: {'images': int((ds == d).sum()),
                           'positive_counts': y[ds == d].sum(0).tolist()} for d in sorted(set(ds))},
        }
    assert headers[0] == headers[1]
    summary['attribute_names'] = headers[0][1:]
    summary['train_val_path_overlap'] = len(set(paths['train']) & set(paths['val']))
    # Identity is reliably recoverable here only for Market filenames.
    ids = {s: {Path(p).name.split('_')[0] for p in paths[s] if p.startswith('Market1501/')} for s in paths}
    summary['market_identity_overlap'] = len(ids['train'] & ids['val'])
    summary['limitations'] = [
        'Public validation used for checkpoint selection; not an independent test.',
        'Availability inferred from training positives; official availability schema not verified.',
        'Scorer is repository legacy metric, not yet verified against official server scorer.',
        'No cross-dataset image-content deduplication or PETA identity audit yet.',
        'MetaCLIP-B pilot, not a reproduction of paper DINOv3-L tables.',
    ]
    write_json(OUT / 'data_audit.json', summary)
    assert not summary['train_val_path_overlap'], 'Path leakage'
    assert not summary['train']['duplicate_paths'] and not summary['val']['duplicate_paths']
    assert not summary['train']['missing_count'] and not summary['val']['missing_count'], 'Missing images'
    return summary


def summarize(run):
    from evaluate_cached_head import challenge_score
    from sklearn.metrics import average_precision_score
    a = np.load(run / 'validation_predictions.npz')
    y, p, domains = a['labels'], a['probabilities'], a['domains']
    metrics = challenge_score(y, p, domains)
    metrics['scope'] = 'public validation development; checkpoint selected on these labels'
    metrics['macro_AP_per_domain'] = {}
    metrics['mean_per_image_F1_per_domain'] = {}
    rows = []
    for d in sorted(set(domains)):
        yy, pp = y[domains == d], p[domains == d]
        valid = yy.sum(0) > 0
        metrics['macro_AP_per_domain'][d] = float(np.mean([
            average_precision_score(yy[:, j], pp[:, j]) for j in np.flatnonzero(valid)]))
        pred = pp[:, valid] > .5
        truth = yy[:, valid]
        metrics['mean_per_image_F1_per_domain'][d] = float(np.mean(
            2 * (pred * truth).sum(1) / np.maximum(pred.sum(1) + truth.sum(1), 1)))
        for j in range(y.shape[1]):
            neg = yy[:, j] == 0
            rows.append([d, j, float(yy[:, j].mean()), float((pp[:, j] > .5).mean()),
                         float((pp[neg, j] > .5).mean()) if neg.any() else None])
    metrics['H_of_domain_means'] = 2 * metrics['mA'] * metrics['Inst_F1'] / max(metrics['mA'] + metrics['Inst_F1'], 1e-12)
    write_json(run / 'development_summary.json', metrics)
    with (run / 'per_attribute.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['domain', 'attribute_index', 'true_positive_rate_prevalence', 'predicted_positive_rate', 'false_positive_rate'])
        w.writerows(rows)
    return metrics


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=False)
    audit()
    recipes = [
        ('legacy_smooth', []),
        ('annotated_smooth', ['--pw-annotated']),
        ('annotated_caps038', ['--pw-annotated', '--neg-pstar-cap', '0.38']),
        ('annotated_hard', ['--pw-annotated', '--label-smoothing', '0']),
        ('annotated_positive_only', ['--pw-annotated', '--smooth-positives-only']),
    ]
    common = [sys.executable, '-u', 'src/train.py', '--weights', str(ROOT.parent / 'weights_own/metaclip_b16'),
        '--train-csv', str(OFFICIAL / 'data/annotations/task1/train/gt.csv'),
        '--val-csv', str(OFFICIAL / 'data/annotations/task1/val/gt.csv'),
        '--image-root', 'data/public', '--arch', 'b16', '--size', '256', '128',
        '--unfreeze', '12', '--llrd', '0.8', '--ft-samples', '180000', '--exact-samples',
        '--batch-size', '64', '--eval-batch-size', '128', '--workers', '4', '--seed', '605']
    manifest = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'official_commit': subprocess.check_output(['git', '-C', str(OFFICIAL), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'src').glob('*.py')},
        'commands': {name: common + ['--output-dir', str(OUT / name)] + flags for name, flags in recipes},
        'interpretation': 'Exploratory single-seed public-validation study; no hidden-test claims.'}
    write_json(OUT / 'manifest.json', manifest)
    status = {'pid': os.getpid(), 'state': 'running', 'completed': [], 'results': {}}
    for name, _ in recipes:
        status['current'] = name
        write_json(OUT / 'status.json', status)
        with (OUT / f'{name}.log').open('w') as f:
            result = subprocess.run(manifest['commands'][name], stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'OMP_NUM_THREADS': '4'})
        if result.returncode:
            status.update(state='failed', returncode=result.returncode)
            write_json(OUT / 'status.json', status)
            raise SystemExit(result.returncode)
        try:
            status['results'][name] = summarize(OUT / name)
        except Exception as exc:
            status.update(state='summary_failed', error=repr(exc))
            write_json(OUT / 'status.json', status)
            raise
        status['completed'].append(name)
        write_json(OUT / 'status.json', status)
    status.update(state='completed', current=None)
    write_json(OUT / 'status.json', status)


if __name__ == '__main__':
    main()
