"""EXP-078 (IDEA-035): what are the confident vehicle errors of EXP-067? CPU only, from the saved OOF probabilities.

    python tools/error_analysis.py

1. The most confident OOF errors among Small car / Bus / Truck / Dump truck (fixed quota per confusion pair, highest
   p(pred) first) as contact sheets, plus a reference sheet of confident correct images per class, for manual review.
2. Near-duplicate crops among the 8 538 vehicle images (all pairs of the 18 746 is too heavy for the login node): 64-bit difference hash (dHash) on the 8 D4 views; pairs at Hamming
   distance <= MAX_HAMMING in some view, split into same-label and different-label pairs.
Outputs in experiments/analysis/EXP-078/ (review.csv to fill the manual verdict, sheets, duplicates.json).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import cv_eval as cv  # noqa: E402
from xview_data import CLASS_NAMES, load_cache, load_train_annotations  # noqa: E402

PREFIX = 'EXP-067_dinov3_recipe'
OUT = os.path.join(ROOT, 'experiments', 'analysis', 'EXP-078')
VEHICLES = ['Small car', 'Bus', 'Truck', 'Dump truck']
# (true, predicted): quota of confident errors to review (100 in total; the large pairs of the Truck row and column)
QUOTA = {('Truck', 'Small car'): 15, ('Truck', 'Dump truck'): 15, ('Truck', 'Bus'): 15, ('Dump truck', 'Truck'): 15,
         ('Bus', 'Truck'): 15, ('Small car', 'Truck'): 10, ('Bus', 'Small car'): 5, ('Dump truck', 'Bus'): 5,
         ('Bus', 'Dump truck'): 5}
N_REF = 10           # confident correct images per vehicle class on the reference sheet
PER_SHEET = 20       # 4 rows x 5 columns
MAX_HAMMING = 4


def select_errors(p, y):
    pred, conf = p.argmax(1), p.max(1)
    rows = []
    for (t, q), n in QUOTA.items():
        ti, qi = CLASS_NAMES.index(t), CLASS_NAMES.index(q)
        idx = np.flatnonzero((y == ti) & (pred == qi))
        for i in idx[np.argsort(-conf[idx])][:n]:
            rows.append({'idx': int(i), 'true': t, 'pred': q, 'p_pred': float(conf[i]), 'p_true': float(p[i, ti]),
                         'n_pair': int(len(idx))})
    return rows


def sheet(images, titles, path, suptitle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_theme import RC
    with plt.rc_context(RC):
        cols = 5
        rows = int(np.ceil(len(images) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
        for ax in np.ravel(axes):
            ax.axis('off')
        for ax, im, t in zip(np.ravel(axes), images, titles):
            ax.imshow(im)
            ax.set_title(t, fontsize=7)
        fig.suptitle(suptitle, fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


def dhash_views(x, chunk=1024):
    """(N, 8) uint64 dHash of the 8 D4 views of each image (grey 9 x 8, horizontal gradient sign)."""
    out = np.zeros((len(x), 8), dtype=np.uint64)
    weights = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)
    for s in range(0, len(x), chunk):
        g = np.asarray(x[s:s + chunk], dtype=np.float32).mean(-1)                      # (n, 224, 224)
        for v in range(8):
            gv = np.rot90(g, v % 4, axes=(1, 2))
            gv = gv[:, :, ::-1] if v >= 4 else gv
            # block means to 8 rows x 9 columns (224 = 8 * 28; columns: 9 bins of ~24.9 px)
            r = gv.reshape(len(gv), 8, 28, 224).mean(2)
            edges = np.linspace(0, 224, 10).astype(int)
            c = np.stack([r[:, :, a:b].mean(2) for a, b in zip(edges[:-1], edges[1:])], 2)  # (n, 8, 9)
            bits = (c[:, :, 1:] > c[:, :, :-1]).reshape(len(c), 64).astype(np.uint64)
            out[s:s + chunk, v] = (bits * weights).sum(1)
    return out


def _gather(x, idx, chunk=1024):
    return np.concatenate([np.asarray(x[idx[s:s + chunk]]) for s in range(0, len(idx), chunk)])


def popcount64(a):
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
    a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (a * np.uint64(0x0101010101010101)) >> np.uint64(56)


def near_duplicates(h, chunk=128):
    """Pairs (i < j) whose view-0 hash is within MAX_HAMMING of any of the 8 views of j."""
    base = h[:, 0]
    pairs = []
    for s in range(0, len(h), chunk):
        q = base[s:s + chunk, None, None]                                                # (c, 1, 1)
        d = popcount64(q ^ h[None, :, :]).min(2)                                         # (c, N)
        ii, jj = np.nonzero(d <= MAX_HAMMING)
        for a, b in zip(ii + s, jj):
            if a < b:
                pairs.append((int(a), int(b), int(d[a - s, b])))
    return pairs


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    files, y = load_train_annotations()
    p, fold_of, y2 = cv.load_oof(PREFIX)
    assert (y == y2).all()
    x = load_cache('train', 224)
    pred = p.argmax(1)

    # 1. confident errors + references
    rows = select_errors(p, y)
    for r in rows:
        r.update(file=files[r['idx']], fold=int(fold_of[r['idx']]), verdict='')
    with open(os.path.join(OUT, 'review.csv'), 'w') as ofs:
        keys = ['n', 'idx', 'file', 'fold', 'true', 'pred', 'p_pred', 'p_true', 'n_pair', 'verdict']
        ofs.write(','.join(keys) + '\n')
        for n, r in enumerate(rows):
            r['n'] = n
            ofs.write(','.join(('%.3f' % r[k]) if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')
    for s in range(0, len(rows), PER_SHEET):
        part = rows[s:s + PER_SHEET]
        sheet([x[r['idx']] for r in part],
              ['#%d %s -> %s\np=%.2f (true %.2f)' % (r['n'], r['true'], r['pred'], r['p_pred'], r['p_true']) for r in part],
              os.path.join(OUT, 'errors_%02d.png' % (s // PER_SHEET + 1)),
              'EXP-067 OOF: most confident vehicle errors (true -> predicted)')
    ref_imgs, ref_titles = [], []
    for c in VEHICLES:
        ci = CLASS_NAMES.index(c)
        idx = np.flatnonzero((y == ci) & (pred == ci))
        for i in idx[np.argsort(-p[idx, ci])][:N_REF // 2].tolist() + idx[np.argsort(p[idx, ci])][:N_REF // 2].tolist():
            ref_imgs.append(x[i])
            ref_titles.append('%s (correct)\np=%.2f' % (c, p[i, ci]))
    sheet(ref_imgs, ref_titles, os.path.join(OUT, 'reference.png'),
          'Correct vehicles: 5 most and 5 least confident per class')

    # 2. near duplicates
    vidx = np.flatnonzero(np.isin(y, [CLASS_NAMES.index(c) for c in VEHICLES]))
    h = dhash_views(_gather(x, vidx))
    pairs = [(int(vidx[a]), int(vidx[b]), d) for a, b, d in near_duplicates(h)]
    diff = [(a, b, d) for a, b, d in pairs if y[a] != y[b]]
    veh = {CLASS_NAMES.index(c) for c in VEHICLES}
    summary = {
        'max_hamming': MAX_HAMMING, 'pairs': len(pairs), 'same_label': len(pairs) - len(diff), 'different_label': len(diff),
        'images_in_pairs': len({i for a, b, _ in pairs for i in (a, b)}),
        'different_label_by_classes': {},
        'different_label_vehicle_pairs': int(sum(y[a] in veh and y[b] in veh for a, b, _ in diff)),
        'same_fold_pairs': int(sum(fold_of[a] == fold_of[b] for a, b, _ in pairs)),
    }
    for a, b, _ in diff:
        k = ' / '.join(sorted([CLASS_NAMES[y[a]], CLASS_NAMES[y[b]]]))
        summary['different_label_by_classes'][k] = summary['different_label_by_classes'].get(k, 0) + 1
    summary['pairs_list'] = [{'a': files[a], 'b': files[b], 'hamming': d, 'label_a': CLASS_NAMES[y[a]],
                              'label_b': CLASS_NAMES[y[b]]} for a, b, d in pairs]
    json.dump(summary, open(os.path.join(OUT, 'duplicates.json'), 'w'), indent=1)
    show = sorted(diff, key=lambda t: t[2])[:10]
    if show:
        sheet([x[i] for a, b, _ in show for i in (a, b)],
              ['%s\n(pair %d, d=%d)' % (CLASS_NAMES[y[i]], n, d) for n, (a, b, d) in enumerate(show) for i in (a, b)],
              os.path.join(OUT, 'duplicates_different_label.png'),
              'Near-duplicate crops with different labels (consecutive images = one pair)')
    print(json.dumps({k: v for k, v in summary.items() if k != 'pairs_list'}, indent=1))
    print('errors reviewed:', len(rows), '->', OUT)
