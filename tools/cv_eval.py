"""Evaluation of the 5-fold cross-validation (DEC-023) from the out-of-fold (OOF) probabilities of experiment_utils.

    python tools/cv_eval.py summary EXP-066_dinov3_dp            # OOF + per-fold metrics, bootstrap CI, confusion matrix
    python tools/cv_eval.py compare EXP-066_dinov3_dp EXP-067_x  # paired comparison (new vs base) and decision rule
    python tools/cv_eval.py screen 1,2 EXP-067_x EXP-084_a ...   # screening on a subset of folds (EXP-084): paired
                                                                 # difference of each candidate vs the base, no verdict

A CV model is the 5 runs '<prefix>_f1' .. '<prefix>_f5'; its OOF probabilities are experiments/oof/<run>_probs.npy and
_idx.npy. Outputs go to experiments/cv/. The OOF predictions come from the epoch selected on the same fold, so they are
slightly optimistic; the bias is the same for every experiment, so paired comparisons stay fair (DEC-023).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xview_data import CLASS_NAMES, NUM_CLASSES, load_train_annotations  # noqa: E402

OOF_DIR = os.path.join(ROOT, 'experiments', 'oof')
CV_DIR = os.path.join(ROOT, 'experiments', 'cv')
FOLDS = [1, 2, 3, 4, 5]
PRIMARY = 'acc'        # main metric of the decision rule (the challenge metric); 'mean_recall' if the user changes it
METRICS = ('acc', 'mean_recall', 'min_recall')
N_BOOT = 2000


def metrics(y, probs):
    pred = probs.argmax(1)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return {'acc': float((pred == y).mean()), 'mean_recall': float(recall.mean()), 'min_recall': float(recall.min()),
            'recall': recall.tolist(), 'cm': cm.tolist()}


def _fast(y, pred):
    """acc, mean recall and min recall from predicted labels (bootstrap inner loop)."""
    hit = pred == y
    counts = np.bincount(y, minlength=NUM_CLASSES)
    rec = np.bincount(y, weights=hit, minlength=NUM_CLASSES) / np.maximum(counts, 1)
    return np.array([hit.mean(), rec.mean(), rec.min()])


def load_oof(prefix):
    """(probs N x 13 in image order, fold of each image, labels) of the 5 runs of a CV model."""
    _, y = load_train_annotations()
    probs = np.full((len(y), NUM_CLASSES), np.nan, dtype=np.float64)
    fold_of = np.zeros(len(y), dtype=np.int64)
    for k in FOLDS:
        run = '%s_f%d' % (prefix, k)
        idx = np.load(os.path.join(OOF_DIR, run + '_idx.npy'))
        probs[idx] = np.load(os.path.join(OOF_DIR, run + '_probs.npy'))
        fold_of[idx] = k
    assert not np.isnan(probs).any(), '%s: some images have no OOF prediction' % prefix
    return probs, fold_of, y


def load_folds(prefix, folds):
    """(probs, fold of each image, labels) restricted to the validation images of `folds` (screening, EXP-084)."""
    _, y = load_train_annotations()
    idx, probs, fold_of = [], [], []
    for k in folds:
        run = '%s_f%d' % (prefix, k)
        i = np.load(os.path.join(OOF_DIR, run + '_idx.npy'))
        idx.append(i)
        probs.append(np.load(os.path.join(OOF_DIR, run + '_probs.npy')).astype(np.float64))
        fold_of.append(np.full(len(i), k))
    idx = np.concatenate(idx)
    return np.concatenate(probs), np.concatenate(fold_of), y[idx], idx


def screen(folds, base, candidates):
    """Screening (EXP-084): paired difference candidate - base on the images of `folds` only, with a paired bootstrap
    interval. No accept/reject verdict: the promotion rule is fixed in the logbook, and promoted candidates are confirmed
    on the 5 folds with compare()."""
    pb, fold_of, y, idx = load_folds(base, folds)
    rows = []
    for c in candidates:
        pc, _, _, idx_c = load_folds(c, folds)
        assert np.array_equal(idx, idx_c), c
        rng = np.random.default_rng(1)
        a, b, n = pb.argmax(1), pc.argmax(1), len(y)
        d = np.array([_fast(y[i], b[i]) - _fast(y[i], a[i]) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))])
        mb, mc = _fast(y, a), _fast(y, b)
        fd = [_fast(y[fold_of == k], b[fold_of == k])[0] - _fast(y[fold_of == k], a[fold_of == k])[0] for k in folds]
        rows.append({'candidate': c, 'acc': float(mc[0]), 'mean_recall': float(mc[1]), 'min_recall': float(mc[2]),
                     'diff': {q: float(mc[j] - mb[j]) for j, q in enumerate(METRICS)},
                     'ci95_acc': [float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
                     'per_fold_diff_acc': dict(zip(map(str, folds), map(float, fd)))})
        r = rows[-1]
        print('%-28s acc %.4f  d_acc %+.2f pp [%+.2f, %+.2f]  per fold %s | d_mean_recall %+.2f  d_min_recall %+.2f' % (
            c, r['acc'], 100 * r['diff']['acc'], *(100 * np.array(r['ci95_acc'])),
            ' '.join('%+.2f' % (100 * v) for v in fd), 100 * r['diff']['mean_recall'], 100 * r['diff']['min_recall']))
    print('base %s on folds %s: acc %.4f' % (base, folds, _fast(y, pb.argmax(1))[0]))
    os.makedirs(CV_DIR, exist_ok=True)
    with open(os.path.join(CV_DIR, 'screen_%s_folds%s.json' % (base, ''.join(map(str, folds)))), 'w') as ofs:
        json.dump({'base': base, 'folds': folds, 'candidates': rows}, ofs, indent=1)
    return rows


def per_fold(y, probs, fold_of):
    return {k: metrics(y[fold_of == k], probs[fold_of == k]) for k in FOLDS}


def bootstrap(y, pred, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    return np.array([_fast(y[i], pred[i]) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))])


def summarize(name, probs, fold_of, y, save=True):
    """OOF metrics with 95 % bootstrap intervals (resampling images), per-fold metrics and confusion matrix."""
    m = metrics(y, probs)
    boot = bootstrap(y, probs.argmax(1))
    ci = {k: [float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))] for j, k in enumerate(METRICS)}
    pf = per_fold(y, probs, fold_of)
    out = {'name': name, 'oof': {k: m[k] for k in METRICS}, 'ci95': ci, 'recall': dict(zip(CLASS_NAMES, m['recall'])),
           'per_fold': {k: {q: v[q] for q in METRICS} for k, v in pf.items()},
           'fold_std': {q: float(np.std([v[q] for v in pf.values()], ddof=1)) for q in METRICS}, 'cm': m['cm']}
    if save:
        os.makedirs(CV_DIR, exist_ok=True)
        with open(os.path.join(CV_DIR, name + '.json'), 'w') as ofs:
            json.dump(out, ofs, indent=1)
        np.savetxt(os.path.join(CV_DIR, name + '_cm.csv'), np.array(m['cm']), fmt='%d', delimiter=',',
                   header=','.join(CLASS_NAMES), comments='')
        plot_cm(np.array(m['cm']), name)
    return out


def plot_cm(cm, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_theme import RC
    with plt.rc_context(RC):
        rec = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(rec, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7, color='white' if rec[i, j] > 0.5 else 'black')
        ax.set_xticks(range(len(cm)), CLASS_NAMES, rotation=60, ha='right')
        ax.set_yticks(range(len(cm)), CLASS_NAMES)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.grid(False)
        ax.set_title('%s: OOF confusion matrix (counts; colour = row recall)' % name)
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.savefig(os.path.join(CV_DIR, name + '_cm.png'))
        plt.close(fig)


def compare(base_name, base_probs, new_name, new_probs, fold_of, y, save=True):
    """Paired comparison new - base on the same images: per-fold differences, folds improved, and a paired bootstrap
    interval of the OOF difference (same resampled images for both). Decision rule (plan, phase 1): accepted if the
    primary OOF metric improves and (the interval excludes 0 or at least 4 of 5 folds improve)."""
    mb, mn = metrics(y, base_probs), metrics(y, new_probs)
    fb, fn = per_fold(y, base_probs, fold_of), per_fold(y, new_probs, fold_of)
    rng = np.random.default_rng(1)
    pb, pn, n = base_probs.argmax(1), new_probs.argmax(1), len(y)
    diffs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        diffs.append(_fast(y[i], pn[i]) - _fast(y[i], pb[i]))
    diffs = np.array(diffs)
    out = {'base': base_name, 'new': new_name, 'primary': PRIMARY, 'diff': {}, 'ci95': {}, 'per_fold_diff': {},
           'folds_improved': {}}
    for j, q in enumerate(METRICS):
        out['diff'][q] = mn[q] - mb[q]
        out['ci95'][q] = [float(np.percentile(diffs[:, j], 2.5)), float(np.percentile(diffs[:, j], 97.5))]
        out['per_fold_diff'][q] = {k: fn[k][q] - fb[k][q] for k in FOLDS}
        out['folds_improved'][q] = int(sum(v > 0 for v in out['per_fold_diff'][q].values()))
    out['base_oof'] = {q: mb[q] for q in METRICS}
    out['new_oof'] = {q: mn[q] for q in METRICS}
    out['agreement'] = float((pb == pn).mean())
    d, (lo, _), k = out['diff'][PRIMARY], out['ci95'][PRIMARY], out['folds_improved'][PRIMARY]
    out['accepted'] = bool(d > 0 and (lo > 0 or k >= 4))
    out['verdict'] = 'accepted' if out['accepted'] else 'not conclusive (keep the base)'
    if save:
        os.makedirs(CV_DIR, exist_ok=True)
        with open(os.path.join(CV_DIR, 'compare_%s_vs_%s.json' % (new_name, base_name)), 'w') as ofs:
            json.dump(out, ofs, indent=1)
    return out


def print_summary(s):
    print('== %s' % s['name'])
    for q in METRICS:
        print('  %-11s OOF %.4f  CI95 [%.4f, %.4f]  folds %s  (sd %.4f)' % (
            q, s['oof'][q], *s['ci95'][q], ' '.join('%.3f' % s['per_fold'][k][q] for k in FOLDS), s['fold_std'][q]))
    print('  recall: ' + ', '.join('%s %.2f' % kv for kv in s['recall'].items()))


def print_compare(c):
    print('== %s vs %s (primary %s): %s' % (c['new'], c['base'], c['primary'], c['verdict']))
    for q in METRICS:
        print('  %-11s %+.4f  CI95 [%+.4f, %+.4f]  folds improved %d/5  per fold %s' % (
            q, c['diff'][q], *c['ci95'][q], c['folds_improved'][q],
            ' '.join('%+.3f' % c['per_fold_diff'][q][k] for k in FOLDS)))
    print('  agreement of predictions: %.3f' % c['agreement'])


if __name__ == '__main__':
    cmd, names = sys.argv[1], sys.argv[2:]
    if cmd == 'summary':
        for p in names:
            print_summary(summarize(p, *load_oof(p)))
    elif cmd == 'compare':
        (pb, fold_of, y), (pn, _, _) = load_oof(names[0]), load_oof(names[1])
        print_compare(compare(names[0], pb, names[1], pn, fold_of, y))
    elif cmd == 'screen':
        screen([int(k) for k in names[0].split(',')], names[1], names[2:])
    else:
        sys.exit(__doc__)
