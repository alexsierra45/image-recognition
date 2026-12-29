"""Top-k accuracy of a cross-validated model and how it fails when the true class is its second choice (EXP-082).

Reads the out-of-fold probabilities of the 5 runs '<prefix>_f1..f5' (experiments/oof/, via cv_eval.load_oof) and writes
experiments/analysis/EXP-082/topk_<prefix>.json:
  overall:   top-1/2/3 accuracy with a 95 % bootstrap CI (1 000 resamples, seed 0) and top-2 per fold;
  errors:    number of top-1 errors, how many have the true class second, median p(top-1) and margin p1 - p2
             on those errors and on the hits;
  per_class: top-1 recall, top-2 recall and the share of its errors whose true class is the second choice;
  pairs:     the most frequent (annotation -> prediction) pairs among the errors with the true class second.
CPU only (seconds), no GPU. Usage: python tools/topk_analysis.py EXP-066_dinov3_dp
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_eval import load_oof  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'experiments', 'analysis', 'EXP-082')


def ci(hits, rng, n=1000):
    bs = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main(prefix):
    from xview_data import CLASS_NAMES
    probs, fold_of, y = load_oof(prefix)
    order = np.argsort(-probs, axis=1)
    rank = np.argmax(order == y[:, None], axis=1)          # 0 = top-1, 1 = second choice, ...
    rng = np.random.default_rng(0)
    out = {'model': prefix, 'n': int(len(y)), 'overall': {}, 'per_class': {}, 'errors': {}, 'pairs': []}
    for k in (1, 2, 3):
        h = rank < k
        out['overall']['top%d' % k] = float(h.mean())
        out['overall']['top%d_ci' % k] = ci(h, rng)
    out['overall']['top2_per_fold'] = [float((rank[fold_of == f] < 2).mean()) for f in sorted(set(fold_of.tolist()))]
    p_sorted = np.sort(probs, axis=1)
    p1, p2 = p_sorted[:, -1], p_sorted[:, -2]
    err, second, hit = rank > 0, rank == 1, rank == 0
    out['errors'] = {
        'n': int(err.sum()), 'true_second': int(second.sum()), 'true_second_share': float(second.sum() / err.sum()),
        'top2_gain_pp': float(100 * second.mean()),
        'median_p1_errors': float(np.median(p1[err])), 'median_p1_hits': float(np.median(p1[hit])),
        'median_margin_true_second': float(np.median(p1[second] - p2[second])),
        'median_margin_hits': float(np.median(p1[hit] - p2[hit])),
    }
    for c, name in enumerate(CLASS_NAMES):
        s = y == c
        e = s & err
        out['per_class'][name] = {'n': int(s.sum()), 'top1': float(hit[s].mean()), 'top2': float((rank[s] < 2).mean()),
                                  'errors': int(e.sum()),
                                  'true_second_share': float(second[s].sum() / max(e.sum(), 1))}
    pred = order[:, 0]
    pairs = {}
    for t, p in zip(y[second], pred[second]):
        pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    for (t, p), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]:
        out['pairs'].append({'annotation': CLASS_NAMES[t], 'prediction': CLASS_NAMES[p], 'n': n,
                             'share_of_true_second': n / int(second.sum())})
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'topk_%s.json' % prefix)
    with open(path, 'w', encoding='utf-8') as ofs:
        json.dump(out, ofs, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ('overall', 'errors')}, indent=1))
    print('pairs:', [(d['annotation'], d['prediction'], d['n']) for d in out['pairs'][:6]])
    print('->', path)


if __name__ == '__main__':
    main(sys.argv[1])
