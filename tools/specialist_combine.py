"""EXP-050: combine the general ensemble (EXP-048, 13 classes) with the vehicle specialists (EXP-049, 4 vehicles + Other).

Reads the cached probabilities (TTA rot90_shift4) of experiments/ensembles/EXP-048_probs and EXP-049_probs: the general
is the mean of its 12 models, the specialist the mean of its 12. Variants, fixed before running (DEC-020):
  (a) general alone.
  (b) hierarchical (IDEA-022, Yan et al. 2015): P(v) = P_general(vehicle) * P_spec(v | vehicle) for the 4 vehicles, where
      P_general(vehicle) is the sum of the general's 4 vehicle probabilities; the other 9 classes keep the general.
  (c) learned combiner (stacking, Wolpert 1992), 9 parameters with a fixed L2 penalty: on top of the general's log-probs,
      z_v = log p_g(v) + w_v log p_s(v) + b_v for the 4 vehicles and z_c = log p_g(c) + u log p_s(Other) for the other 9,
      then softmax. Only the terms where the specialist has something to say are learned. Its accuracy is measured by
      5-fold stratified cross-validation inside the validation split (each image scored by a combiner that did not see it).
Validation metrics only. With --submission {b,c}, writes submissions/EXP-050_<v>/prediction.zip (for (c), the combiner
refitted on the whole validation split) in the format of the notebook's prediction.json, without reading the predictions.

Usage: python tools/specialist_combine.py [--submission c]
"""
import json
import os
import sys
import zipfile

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xview_data import CLASS_NAMES, list_test_files, load_train_annotations, split_indices  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENS = os.path.join(ROOT, 'experiments', 'ensembles')
SEEDS = ['', '_seed2', '_seed3']
GENERAL = [a + s for a in ('EXP-043_cnn112', 'EXP-045_vgg16_bn', 'EXP-044_resnet50', 'EXP-044_inception_v3') for s in SEEDS]
SPEC = ['EXP-049_spec_%s%s' % (a, s) for a in ('cnn', 'vgg16_bn', 'resnet50', 'inception_v3') for s in SEEDS]
VEH = [CLASS_NAMES.index(c) for c in ('Small car', 'Truck', 'Bus', 'Dump truck')]   # order of the specialist's outputs
OTHER = [i for i in range(len(CLASS_NAMES)) if i not in VEH]
L2 = 1e-2      # fixed, not tuned (DEC-020)
EPS = 1e-7


def mean_probs(runs, folder, key):
    # float64 (ISS-019): the cached probabilities are float32, and L-BFGS-B's finite-difference gradient (steps ~1e-8)
    # is below float32 precision, so on float32 inputs the combiner never moved from its starting point
    return np.mean([np.load(os.path.join(ENS, folder, r + '.npz'))[key].astype(np.float64) for r in runs], 0)


def hierarchical(pg, ps):
    out = pg.copy()
    p_vehicle = pg[:, VEH].sum(1, keepdims=True)
    within = ps[:, :4] / np.maximum(ps[:, :4].sum(1, keepdims=True), EPS)
    out[:, VEH] = p_vehicle * within
    return out


def combiner_probs(theta, lg, ls):
    w, b, u = theta[:4], theta[4:8], theta[8]
    z = lg.copy()
    z[:, VEH] += w * ls[:, :4] + b
    z[:, OTHER] += u * ls[:, [4]]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_combiner(lg, ls, y):
    def loss(theta):
        p = combiner_probs(theta, lg, ls)
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))) + L2 * np.sum(theta ** 2)
    return minimize(loss, np.zeros(9), method='L-BFGS-B').x


def acc(p, y):
    return float(np.mean(p.argmax(1) == y))


def write_submission(name, probs_test):
    base = json.load(open(os.path.join(ROOT, 'prediction.json')))
    pos = {f: i for i, f in enumerate(list_test_files())}
    for a in base['annotations'].values():
        a['category_id'] = CLASS_NAMES[int(np.argmax(probs_test[pos[a['image_id']]]))]
    d = os.path.join(ROOT, 'submissions', 'EXP-050_' + name)
    os.makedirs(d, exist_ok=True)
    json.dump(base, open(os.path.join(d, 'prediction.json'), 'w'))
    with zipfile.ZipFile(os.path.join(d, 'prediction.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(d, 'prediction.json'), arcname='prediction.json')
    print('submission ->', os.path.join(d, 'prediction.zip'))


def main(submission=None):
    _, y = load_train_annotations()
    _, va = split_indices(y, stratify=True)
    yv = y[np.asarray(va)]
    pg, ps = mean_probs(GENERAL, 'EXP-048_probs', 'val_tta'), mean_probs(SPEC, 'EXP-049_probs', 'val_tta')
    lg, ls = np.log(np.clip(pg, EPS, 1)), np.log(np.clip(ps, EPS, 1))
    res = {'a_general': acc(pg, yv), 'b_hierarchical': acc(hierarchical(pg, ps), yv)}
    oof = np.zeros_like(pg)
    folds = StratifiedKFold(5, shuffle=True, random_state=1).split(pg, yv)
    thetas = []
    for k, (fit, held) in enumerate(folds):
        theta = fit_combiner(lg[fit], ls[fit], yv[fit])
        thetas.append(theta.tolist())
        oof[held] = combiner_probs(theta, lg[held], ls[held])
    res['c_combiner_cv'] = acc(oof, yv)
    veh = np.isin(yv, VEH)
    res['within_vehicles'] = {'a_general': acc(pg[veh], yv[veh]), 'b_hierarchical': acc(hierarchical(pg, ps)[veh], yv[veh]),
                              'c_combiner_cv': acc(oof[veh], yv[veh])}
    res['combiner_folds'] = thetas
    res['protocol'] = 'validation only; (c) by 5-fold stratified CV inside validation; L2 %g fixed (DEC-020)' % L2
    json.dump(res, open(os.path.join(ENS, 'EXP-050.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'combiner_folds'}, indent=1))
    if submission:
        tg = mean_probs(GENERAL, 'EXP-048_probs', 'test_tta')
        ts = mean_probs(SPEC, 'EXP-049_probs', 'test_tta')
        if submission == 'b':
            write_submission('b', hierarchical(tg, ts))
        else:
            theta = fit_combiner(lg, ls, yv)   # refitted on the whole validation split
            write_submission('c', combiner_probs(theta, np.log(np.clip(tg, EPS, 1)), np.log(np.clip(ts, EPS, 1))))


if __name__ == '__main__':
    args = sys.argv[1:]
    main(args[1] if args[:1] == ['--submission'] else None)
