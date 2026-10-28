"""EXP-052 (IDEA-024): what part of ImageNet transfers to overhead imagery? Linear probes on frozen features.

No fine-tuning: each backbone is frozen, its feature maps at several depths are reduced by global average pooling, and a
logistic regression (fixed C = 1 on standardised features, not tuned: DEC-020) is fitted on the training split and
scored on validation. Two readings:
  - depth curve (ResNet50, VGG16): accuracy at the end of each stage, ImageNet weights vs the same architecture with
    random weights (the control: what a random projection of the same depth already gives). Yosinski et al. 2014 [R12]
    measure transferability layer by layer; here the probe replaces their retraining, so it is far cheaper.
  - final features of every candidate backbone (CNNs and ViTs): a cheap ranking before fine-tuning any of them
    (Kornblith et al. 2019 use linear probes and fine-tuning as the two transfer measures).
224 px (the resolution of the ImageNet weights), raw pixels with each backbone's own normalisation.
Result: experiments/probes/EXP-052.json. Usage: python tools/layer_probe.py
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import keras  # noqa: E402
from keras import layers  # noqa: E402

import architectures  # noqa: E402
from experiment_utils import EXP_DIR, get_data  # noqa: E402

DEPTH_TAPS = {   # end of each stage
    'resnet50': ['conv1_relu', 'conv2_block3_out', 'conv3_block4_out', 'conv4_block6_out', 'conv5_block3_out'],
    'vgg16': ['block1_pool', 'block2_pool', 'block3_pool', 'block4_pool', 'block5_pool'],
}
FINAL_ONLY = ['inception_v3', 'densenet121', 'efficientnet_v2_s', 'convnext_tiny', 'vit_b16', 'dinov2_b',
              'dinov3_l_web', 'dinov3_l_sat']   # the last two: same ViT-L/16, web vs satellite pre-training (IDEA-027)
RES, BS = 224, 128


def extractor(arch, weights):
    """Model raw [0, 255] image -> list of GAP-pooled features (one per tap; the final feature for FINAL_ONLY)."""
    inp = keras.Input((RES, RES, 3))
    if arch in architectures.HUB:
        return keras.Model(inp, [architectures.hub(arch, inp, RES, 'frozen')])
    x = inp
    if weights and architectures.PREPROCESS[arch]:
        x = architectures.ChannelAffine(*architectures.affine_params(architectures.PREPROCESS[arch]))(x)
    elif not weights:
        x = layers.Rescaling(1 / 255)(x)   # random control: the input scaling of the delivery-3 runs
    base = architectures.KNOWN[arch](include_top=False, weights=weights, input_shape=(RES, RES, 3), pooling='avg')
    if arch not in DEPTH_TAPS:
        return keras.Model(inp, [base(x)])
    taps = keras.Model(base.input, [base.get_layer(n).output for n in DEPTH_TAPS[arch]])
    return keras.Model(inp, [layers.GlobalAveragePooling2D()(t) for t in taps(x)])


def features(model, x, idx):
    """idx must be sorted (memmap reads); the rows come out in that order."""
    outs = None
    for i in range(0, len(idx), BS):
        b = np.asarray(x[idx[i:i + BS]], dtype=np.float32)
        f = model(b, training=False)
        f = [np.asarray(t) for t in (f if isinstance(f, (list, tuple)) else [f])]
        outs = [[a] for a in f] if outs is None else [o + [a] for o, a in zip(outs, f)]
    return [np.concatenate(o) for o in outs]


def probe(ftr, ytr, fva, yva):
    sc = StandardScaler().fit(ftr)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(ftr), ytr)
    p = clf.predict(sc.transform(fva))
    recall = [float(np.mean(p[yva == c] == c)) for c in range(13)]
    return {'acc': float(np.mean(p == yva)), 'mean_recall': float(np.mean(recall)), 'recall': recall, 'dim': ftr.shape[1]}


def main():
    data = get_data(RES)
    x, y, tr, va = data['x'], data['y'], np.sort(data['train']), np.sort(data['valid'])
    res = {'protocol': 'linear probe (logistic regression, C=1, standardised GAP features), train -> validation, %d px' % RES,
           'depth': {}, 'final': {}}
    out = os.path.join(EXP_DIR, 'probes', 'EXP-052.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [(a, w) for a in DEPTH_TAPS for w in ('imagenet', None)] + [(a, 'imagenet') for a in FINAL_ONLY]
    for arch, weights in jobs:
        keras.backend.clear_session()
        keras.utils.set_random_seed(1)
        t0 = time.time()
        m = extractor(arch, weights)
        ftr, fva = features(m, x, tr), features(m, x, va)
        t_feat = time.time() - t0
        rows = [probe(a, y[tr], b, y[va]) for a, b in zip(ftr, fva)]
        tag = 'imagenet' if weights or arch in architectures.HUB else 'random'
        if arch in DEPTH_TAPS:
            res['depth'].setdefault(arch, {})[tag] = [dict(r, tap=n) for r, n in zip(rows, DEPTH_TAPS[arch])]
        else:
            res['final'][arch] = rows[-1]
        print('%-18s %-8s feat %.0fs  acc by tap: %s' % (arch, tag, t_feat, ' '.join('%.3f' % r['acc'] for r in rows)),
              flush=True)
        with open(out, 'w') as ofs:   # after every backbone, so a timeout keeps what is done
            json.dump(res, ofs, indent=1)
    for arch in DEPTH_TAPS:   # final feature of the depth archs also in the ranking
        res['final'][arch] = res['depth'][arch]['imagenet'][-1]
    with open(out, 'w') as ofs:
        json.dump(res, ofs, indent=1)
    print('ranking (final features):', sorted(((round(v['acc'], 4), k) for k, v in res['final'].items()), reverse=True))


if __name__ == '__main__':
    main()
