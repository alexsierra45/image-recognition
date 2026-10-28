"""CHG-040: smoke test of the pre-trained backbones (delivery 4), in a GPU job, before any real run.

For every pre-trained architecture, at 224 px with batch 64:
  1. ChannelAffine reproduces the official preprocess_input of its keras.applications module (max abs difference);
  2. the ImageNet weights are loaded (the features differ from those of the same backbone with weights=None);
  3. a training step works under op determinism, with the backbone frozen and unfrozen, and the frozen one leaves the
     backbone weights unchanged;
  4. the model survives a .keras save / load round trip (same predictions);
  5. time of a training step (unfrozen), to estimate the cost per epoch on the 16 871 training images.
Writes nothing in experiments/ except its log. Usage: python tools/tl_smoke.py [arch ...]
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import keras  # noqa: E402

import architectures  # noqa: E402
from experiment_utils import DEFAULT_CFG, build_model, merge_cfg  # noqa: E402

OFFICIAL = {'vgg16': keras.applications.vgg16.preprocess_input, 'resnet50': keras.applications.resnet50.preprocess_input,
            'inception_v3': keras.applications.inception_v3.preprocess_input,
            'densenet121': keras.applications.densenet.preprocess_input}
N_TRAIN, BS = 16871, 64


def check(arch):
    hub = arch in architectures.HUB
    cfg = merge_cfg(DEFAULT_CFG, arch=arch, res=224, norm='raw', weights=None if hub else 'imagenet')
    rng = np.random.default_rng(0)
    xb = rng.uniform(0, 255, (BS, 224, 224, 3)).astype(np.float32)
    yb = keras.utils.to_categorical(rng.integers(0, 13, BS), 13)
    out = {'arch': arch}
    if arch in OFFICIAL:
        scale, offset, bgr = architectures.affine_params(architectures.PREPROCESS[arch])
        mine = np.asarray(architectures.ChannelAffine(scale, offset, bgr)(xb))
        out['preprocess_maxdiff'] = float(np.abs(mine - OFFICIAL[arch](xb.copy())).max())
    model = build_model(cfg, None)
    base = architectures.backbone_of(model)
    feat = keras.Model(model.inputs, model.layers[-2].output if not cfg['head_dropout'] else model.layers[-3].output)
    f_pre = feat.predict(xb[:8], verbose=0)
    if not hub:
        scratch = build_model(merge_cfg(cfg, weights=None), None)
        f_rand = keras.Model(scratch.inputs, scratch.layers[-2].output).predict(xb[:8], verbose=0)
        out['feat_diff_vs_random'] = float(np.abs(f_pre - f_rand).mean())
    out['params'] = model.count_params()
    # frozen step: backbone weights must not move
    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='categorical_crossentropy')
    w0 = [w.copy() for w in base.get_weights()]
    model.train_on_batch(xb, yb)
    out['frozen_backbone_unchanged'] = all(np.array_equal(a, b) for a, b in zip(w0, base.get_weights()))
    # unfrozen steps: timing (first step excluded: graph tracing)
    base.trainable = True
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='categorical_crossentropy')
    model.train_on_batch(xb, yb)
    t0 = time.time()
    for _ in range(5):
        model.train_on_batch(xb, yb)
    step = (time.time() - t0) / 5
    out['s_per_step_bs64'] = round(step, 3)
    out['est_s_per_epoch'] = round(step * N_TRAIN / BS, 0)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as d:
        p = os.path.join(d, 'm.keras')
        model.save(p)
        again = keras.models.load_model(p)
        out['save_load_maxdiff'] = float(np.abs(again.predict(xb[:8], verbose=0) - model.predict(xb[:8], verbose=0)).max())
    print(out, flush=True)
    keras.backend.clear_session()
    return out


if __name__ == '__main__':
    archs = sys.argv[1:] or ['vgg16', 'resnet50', 'inception_v3', 'densenet121', 'efficientnet_v2_s', 'convnext_tiny',
                             'vit_b16', 'dinov2_b']
    fails = []
    for a in archs:
        try:
            check(a)
        except Exception as e:   # keep testing the others; the log says what failed
            print('FAIL', a, type(e).__name__, str(e)[:500], flush=True)
            fails.append(a)
    print('FAILED:', fails or 'none', flush=True)
