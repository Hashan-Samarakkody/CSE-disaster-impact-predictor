"""DISSERTATION RELEASE AUDIT — Prof. Z. Rachev, 28 December 2026.

Supplied with the review and committed UNCHANGED (RC-03). Do not edit the manifest
below without documenting why; it records the candidate values from the response, not
values this repository has verified.

Requirements: Python 3.10+, PyMuPDF, pandas, numpy; pyarrow for parquet. Install in a
separate audit environment, not by changing the frozen study environment.

Run:
  python thesis_release_audit.py Samarakkodi_Thesis_v4.pdf
  python thesis_release_audit.py regenerated_thesis.pdf --commit 54491b2
  python thesis_release_audit.py regenerated_thesis.pdf --principal-csv principal_predictions.csv
  python thesis_release_audit.py --self-test
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import fitz

# Candidate values from the Dec 28 response at the reported release.
EXPECTED = {
    'return reference p': '.717',
    'turnover reference p': '.719',
    'best concordance': '0.658',
    'direction adjusted reference p': '.010',
}
STALE = {
    'old return placebo p': r'\bp\s*=\s*\.?890\b',
    'old turnover placebo p': r'\bp\s*=\s*\.?498\b',
    'old survival best C': r'(?:concordance|C\s*=)\s*0?\.566\b',
    'old direction Holm p': r'(?:Holm[^.;]{0,40}p|permutation\s+p)\s*=\s*\.?004\b',
    'old release commit': r'\b5150472\b',
}


def norm(s):
    return re.sub(r'\s+', ' ', s.replace('\u2212', '-'))


def audit_pdf(filename, commit):
    bad = []
    with fitz.open(filename) as doc:
        pages = [norm(p.get_text(sort=True)) for p in doc]
    abstract = next((p for p in pages[:6] if 'Abstract' in p and
                     'matched-date' in p.lower()), '')
    if not abstract:
        bad.append('Abstract not detected; inspect manually')
    else:
        for key, value in EXPECTED.items():
            if value not in abstract:
                bad.append(f'Abstract missing candidate {key}: {value}')
    for label, pat in STALE.items():
        hits = [str(i + 1) for i, p in enumerate(pages) if re.search(pat, p, re.I)]
        if hits:
            # May be legitimate explicitly historical mention; inspect in context.
            bad.append(f'REVIEW {label}: PDF pages {", ".join(hits)}')
    if not any(commit in p for p in pages):
        bad.append(f'Expected release commit {commit} not present')
    print('PDF pages:', len(pages))
    print('Candidate release audit:')
    for msg in bad:
        print('  CHECK:', msg)
    if not bad:
        print('  No flagged candidate mismatch; still inspect tables and figures.')
    return bad


def holm(raw):
    raw = np.asarray(raw, float)
    if raw.ndim != 1 or not len(raw) or not np.isfinite(raw).all() or (
            (raw < 0) | (raw > 1)).any():
        raise ValueError('Invalid raw p-values')
    order = np.argsort(raw, kind='stable')
    adj = np.empty(len(raw))
    adj[order] = np.minimum(1, np.maximum.accumulate(
        raw[order] * np.arange(len(raw), 0, -1)))
    return adj


def paired_rmse(frame, reps=10000, seed=20261228):
    cols = ['event_id', 'episode', 'observed', 'predicted', 'baseline', 'fold']
    if frame[cols].isna().any().any() or frame.event_id.duplicated().any():
        raise ValueError('Missing values or duplicate events')
    v = frame[['observed', 'predicted', 'baseline']].to_numpy(float)
    if not np.isfinite(v).all() or not np.allclose(v[:, 2], 0):
        raise ValueError('Expected finite percent-log returns and zero baseline')
    e1 = (v[:, 0] - v[:, 1]) ** 2
    e0 = (v[:, 0] - v[:, 2]) ** 2
    delta = np.sqrt(e0.mean()) - np.sqrt(e1.mean())
    grouping = frame.groupby('episode', sort=False).indices
    blocks = list(grouping.values())
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        idx = np.concatenate([blocks[k] for k in
                              rng.integers(0, len(blocks), len(blocks))])
        boot.append(np.sqrt(e0[idx].mean()) - np.sqrt(e1[idx].mean()))
    print('N events, episodes:', len(frame), len(blocks))
    print('RMSE model, zero:', np.sqrt(e1.mean()), np.sqrt(e0.mean()))
    print('Delta:', delta, 'conditional percentile interval:',
          np.quantile(boot, [.025, .975]))
    print('Descriptive bootstrap tail share:', np.mean(np.array(boot) <= 0))
    return delta


def principal_check(path):
    f = pd.read_csv(path)
    if len(f) != 40 or f.episode.nunique() != 38 or f.fold.nunique() != 4:
        raise ValueError('Principal expected 40 held-out events, 38 episodes, 4 folds')
    delta = paired_rmse(f)
    if abs(delta - .098) > .0011:
        print('REVIEW: candidate delta +.098 does not match exported rows')
    v = f[['observed', 'predicted', 'baseline']].to_numpy(float)
    model = np.sqrt(np.mean((v[:, 0] - v[:, 1]) ** 2))
    zero = np.sqrt(np.mean(v[:, 0] ** 2))
    if abs(model - 2.771) > .00051 or abs(zero - 2.869) > .00051:
        print('REVIEW: RMSE values do not round to 2.771 and 2.869')
    else:
        print('Principal point estimates agree at printed precision.')


def self_test():
    assert abs(5 / 5001 - .001) < .000001
    assert np.allclose(holm([.001, .02, .04]), [.003, .04, .04])
    f = pd.DataFrame({'event_id': [1, 2, 3, 4], 'episode': [1, 1, 2, 3],
                      'observed': [1., 2., 3., 4.], 'predicted': [1., 2., 2., 3.],
                      'baseline': [0.] * 4, 'fold': [0, 0, 1, 1]})
    assert paired_rmse(f, reps=100) > 0
    print('Synthetic arithmetic and resampling checks passed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('pdf', nargs='?')
    p.add_argument('--commit', default='54491b2')
    p.add_argument('--principal-csv')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
    if a.pdf:
        audit_pdf(a.pdf, a.commit)
    if a.principal_csv:
        principal_check(a.principal_csv)
    if not (a.self_test or a.pdf or a.principal_csv):
        p.error('Provide input')
