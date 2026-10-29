"""DEC-023: one stratified 5-fold partition of the 18 746 labelled images (train + the old validation split), shared by
every experiment from EXP-066 on, so that comparisons are paired. Writes experiments/folds_5.json (versioned)."""
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xview_data import CLASS_NAMES, load_train_annotations  # noqa: E402

SEED = 2026

if __name__ == '__main__':
    files, y = load_train_annotations()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [sorted(int(i) for i in va) for _, va in skf.split(np.zeros(len(y)), y)]
    assert sorted(i for f in folds for i in f) == list(range(len(y)))
    out = {'seed': SEED, 'n_splits': 5, 'n_images': len(y), 'method': 'sklearn StratifiedKFold(shuffle=True)',
           'index': 'position in xview_ann_train.json (load_train_annotations order)', 'folds': folds,
           'class_counts': [np.bincount(y[f], minlength=len(CLASS_NAMES)).tolist() for f in folds]}
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments', 'folds_5.json')
    if os.path.exists(path):
        sys.exit('%s already exists: the partition is fixed (DEC-023)' % path)
    with open(path, 'w') as ofs:
        json.dump(out, ofs)
    for k, c in enumerate(out['class_counts'], 1):
        print('fold %d: %d images, per class %s' % (k, sum(c), c))
