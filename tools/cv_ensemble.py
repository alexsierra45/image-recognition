"""Post-hoc adjustments on the out-of-fold probabilities (plan, phase 6), no retraining:

    python tools/cv_ensemble.py EXP-071 <prefix_a> <prefix_b>     # weight w of p = w * p_a + (1 - w) * p_b, w in {0, 0.1, .., 1}
    python tools/cv_ensemble.py EXP-072 <prefix_a> <prefix_b> <w> # logit adjustment log p - tau * log prior, tau in [0, 1]

Both are chosen on the same OOF predictions they are measured on (slightly optimistic; 1 parameter each). With the primary
metric 'acc', tau is only applied if it does not lower the OOF accuracy (ties broken by mean recall); with 'mean_recall',
tau maximises the mean recall. Outputs: experiments/cv/<EXP>.json and the summary / confusion matrix of the result.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_eval as cv  # noqa: E402

W_GRID = np.round(np.linspace(0, 1, 11), 2)
TAU_GRID = np.round(np.linspace(0, 1, 21), 2)


def mix(pa, pb, w):
    return w * pa + (1 - w) * pb


def log_prior(y):
    return np.log(np.bincount(y, minlength=cv.NUM_CLASSES) / len(y))


def adjust(p, tau, lp):
    """Logit adjustment of probabilities (Menon et al. 2021): argmax of log p - tau * log prior (a softmax is returned)."""
    z = np.log(np.clip(p, 1e-12, 1)) - tau * lp
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def weight_search(pa, pb, y):
    rows = [{'w': float(w), **{k: cv.metrics(y, mix(pa, pb, w))[k] for k in cv.METRICS}} for w in W_GRID]
    best = max(rows, key=lambda r: (r[cv.PRIMARY], r['mean_recall' if cv.PRIMARY == 'acc' else 'acc']))
    return best['w'], rows


def tau_search(p, y):
    lp = log_prior(y)
    rows = [{'tau': float(t), **{k: cv.metrics(y, adjust(p, t, lp))[k] for k in cv.METRICS}} for t in TAU_GRID]
    if cv.PRIMARY == 'acc':
        ok = [r for r in rows if r['acc'] >= rows[0]['acc']]
        best = max(ok, key=lambda r: (r['acc'], r['mean_recall']))
    else:
        best = max(rows, key=lambda r: (r['mean_recall'], r['acc']))
    return best['tau'], rows


if __name__ == '__main__':
    exp, a, b = sys.argv[1:4]
    (pa, fold_of, y), (pb, _, _) = cv.load_oof(a), cv.load_oof(b)
    out = {'exp': exp, 'members': [a, b], 'primary': cv.PRIMARY, 'note': 'chosen and measured on the same OOF predictions'}
    if exp == 'EXP-071':
        w, rows = weight_search(pa, pb, y)
        p = mix(pa, pb, w)
        out.update(w=w, grid=rows)
        base = pa
    else:
        w = float(sys.argv[4])
        pe = mix(pa, pb, w)
        tau, rows = tau_search(pe, y)
        p = adjust(pe, tau, log_prior(y))
        out.update(w=w, tau=tau, grid=rows, log_prior=log_prior(y).tolist())
        base = pe
    s = cv.summarize(exp, p, fold_of, y)
    c = cv.compare(a if exp == 'EXP-071' else exp + '_before', base, exp, p, fold_of, y)
    out.update(summary={k: s[k] for k in ('oof', 'ci95', 'per_fold', 'recall')}, compare_vs_base=c)
    os.makedirs(cv.OOF_DIR, exist_ok=True)
    np.save(os.path.join(cv.OOF_DIR, exp + '_probs.npy'), p.astype(np.float32))
    with open(os.path.join(cv.CV_DIR, exp + '_search.json'), 'w') as ofs:
        json.dump(out, ofs, indent=1)
    for r in rows:
        print(' '.join('%s=%.4f' % kv for kv in r.items()))
    print('chosen:', {k: out[k] for k in ('w', 'tau') if k in out})
    cv.print_summary(s)
    cv.print_compare(c)
