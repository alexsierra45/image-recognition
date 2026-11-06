"""Combine saved test probabilities of earlier submissions into a new one, with no retraining and no GPU (EXP-079):

    python tools/combine_submissions.py EXP-079 EXP-065:test_tta:3 EXP-073:test:5

Each part is <exp_id>:<key in experiments/ensembles/<exp_id>_test_probs.npz>:<number of models averaged in it>. The parts
are weighted by their number of models, so the result is the plain mean of all the models. The weights are fixed before
looking at the test (DEC-020): nothing here reads test labels or scores, and the predicted class distribution is not analysed.
Output: submissions/<exp_id>/prediction.zip (format of EXP-065) and experiments/ensembles/<exp_id>_test_probs.npz.
Prints the agreement with each part and with the earlier submissions, as a check of the zip, not of the model.
"""
import json
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xview_data import CLASS_NAMES, list_test_files  # noqa: E402

ENS_DIR = os.path.join(ROOT, 'experiments', 'ensembles')


def main(exp_id, specs):
    parts, counts = [], []
    for s in specs:
        src, key, n = s.split(':')
        p = np.load(os.path.join(ENS_DIR, src + '_test_probs.npz'))[key].astype(np.float64)
        assert p.shape == (len(list_test_files()), len(CLASS_NAMES)) and np.allclose(p.sum(1), 1, atol=1e-4), s
        parts.append(p)
        counts.append(int(n))
    w = np.array(counts, float) / sum(counts)
    p = sum(wi * pi for wi, pi in zip(w, parts))
    pred = p.argmax(1)

    pos = {f: i for i, f in enumerate(list_test_files())}
    base = json.load(open(os.path.join(ROOT, 'prediction.json')))
    for a in base['annotations'].values():
        a['category_id'] = CLASS_NAMES[int(pred[pos[a['image_id']]])]
    d = os.path.join(ROOT, 'submissions', exp_id)
    os.makedirs(d, exist_ok=True)
    json.dump(base, open(os.path.join(d, 'prediction.json'), 'w'))
    with zipfile.ZipFile(os.path.join(d, 'prediction.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(d, 'prediction.json'), arcname='prediction.json')
    np.savez(os.path.join(ENS_DIR, exp_id + '_test_probs.npz'), test=p, weights=w,
             **{s.split(':')[0]: q for s, q in zip(specs, parts)})

    print('weights:', dict(zip(specs, np.round(w, 4))))
    for s, q in zip(specs, parts):
        print('agreement with %s: %.4f' % (s, (q.argmax(1) == pred).mean()))
    for prev in sorted(os.listdir(os.path.join(ROOT, 'submissions'))):
        f = os.path.join(ROOT, 'submissions', prev, 'prediction.json')
        if prev != exp_id and os.path.exists(f):
            other = json.load(open(f))['annotations']
            same = np.mean([other[k]['category_id'] == v['category_id'] for k, v in base['annotations'].items()])
            print('agreement with submissions/%s: %.4f' % (prev, same))
    print('annotations:', len(base['annotations']), '| classes used:', len({a['category_id'] for a in base['annotations'].values()}))
    print('submission ->', os.path.join(d, 'prediction.zip'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
