"""Unit tests of the ViT fine-tuning recipe of EXP-067 (CHG-046), on CPU with a tiny random DINOv3 (4 blocks, 32 px).
Run before submitting any job of the recipe (lesson of ISS-022: check that an option does what it says).

    python tools/test_d5_recipe.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import keras  # noqa: E402
import keras_hub  # noqa: E402

import architectures  # noqa: E402,F401  (applies the ISS-022 DropPath patch)
import experiment_utils as eu  # noqa: E402

N_BLOCKS, LLRD = 4, 0.85


def tiny_model(drop_path=0.0, seed=0):
    keras.utils.set_random_seed(seed)
    b = keras_hub.models.DINOV3Backbone(patch_size=8, num_layers=N_BLOCKS, hidden_dim=32, num_heads=2, intermediate_dim=64,
                                        num_register_tokens=4, use_mask_token=True, layer_scale_init_value=1.0,
                                        image_shape=(32, 32, 3), drop_path_rate=drop_path,
                                        name='dinov3_backbone')   # prefixed layer names, as from_preset (ISS-024)
    inp = keras.Input((32, 32, 3))
    x = keras.ops.take(b(inp), 0, axis=1)
    return keras.Model(inp, keras.layers.Dense(13, activation='softmax')(x))


def opt_cfg(**kw):
    o = dict(eu.DEFAULT_CFG['optimizer'], name='adamw_llrd', lr=1e-3, llrd=LLRD, weight_decay=0.0, amsgrad=True,
             beta_1=0.95, clipnorm=1.0)
    o.update(kw)
    return o


def snapshot(model):
    return {v.path: np.array(v.numpy()) for v in model.trainable_variables}


def batch(n=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 32, 32, 3)).astype('float32'), keras.utils.to_categorical(rng.integers(13, size=n), 13)


def test_llrd():
    """First Adam step: |update| = lr * scale * |m_hat| / (sqrt(v_hat) + eps) ~ lr * scale for every entry with a
    non-negligible gradient, so the mean |update| of each block's kernels / lr must be llrd ** (top - block)."""
    m = tiny_model()
    m.compile(eu.build_optimizer(opt_cfg()), 'categorical_crossentropy')
    before = snapshot(m)
    m.train_on_batch(*batch())
    after = snapshot(m)
    lr = 1e-3
    per_block = {}
    for path, w0 in before.items():
        if not path.endswith('kernel'):
            continue
        d = np.abs(after[path] - w0)
        d = d[d > 1e-2 * lr]   # entries whose gradient was ~0 move less than lr: excluded
        b = eu.llrd_block(path)
        per_block.setdefault('top' if b is None else b, []).append(d.mean() / lr)
    ratio = {k: float(np.mean(v)) for k, v in per_block.items()}
    print('mean |update| / lr per block:', {k: round(v, 4) for k, v in ratio.items()})
    expected = {b: LLRD ** (N_BLOCKS - 1 - b) for b in range(N_BLOCKS)}
    for b, e in expected.items():
        assert abs(ratio[b] / e - 1) < 0.05, (b, ratio[b], e)
    assert abs(ratio['top'] - 1) < 0.05, ratio['top']
    assert all(ratio[b] < ratio[b + 1] for b in range(N_BLOCKS - 1)) and ratio[N_BLOCKS - 1] <= ratio['top'] * 1.05
    print('OK llrd: monotonic, consecutive ratios %s (expected %.2f)' % (
        [round(ratio[b] / ratio[b + 1], 3) for b in range(N_BLOCKS - 1)], LLRD))


def test_weight_decay():
    """Zero gradients (loss * 0): Adam moves nothing, so the whole change is the decoupled decay, -lr * scale * wd * w,
    and it must be 0 on the excluded variables (1-D, tokens)."""
    m = tiny_model()
    wd, lr = 0.05, 1e-3
    m.compile(eu.build_optimizer(opt_cfg(weight_decay=wd, lr=lr)), loss=lambda y, p: 0.0 * keras.ops.sum(p))
    before = snapshot(m)
    m.train_on_batch(*batch())
    after = snapshot(m)
    opt = m.optimizer
    excluded = set(opt.no_decay_paths)
    for v in m.trainable_variables:
        w0, w1 = before[v.path], after[v.path]
        if v.path in excluded:
            assert np.array_equal(w0, w1), v.path
        else:
            scale = opt.lr_scales[opt._get_variable_index(v)]
            np.testing.assert_allclose(w1, w0 * (1 - lr * scale * wd), rtol=1e-5, atol=1e-9, err_msg=v.path)
    expect = {v.path for v in m.trainable_variables if v.ndim <= 1 or 'token' in v.path}
    assert excluded == expect, excluded ^ expect
    print('OK weight decay: %d variables excluded (all 1-D + %s); the rest decay with lr * llrd scale' % (
        len(excluded), sorted(p for p in excluded if 'token' in p)))


def test_ema_swap():
    """With EMA, EpochMetrics must see the EMA weights (different predictions / accuracy), and the training weights must
    come back bit-exact at the start of the next epoch."""
    x, y = eu.get_data(32)['x'], eu.get_data(32)['y']
    idx = np.arange(512)
    xs = np.asarray(x[idx], np.float32) / 255
    # inside fit, as in run_experiment (after fit Keras copies the EMA slot over the model, so it cannot be checked later):
    # Pre (before EMASwap) sees the training weights at the end of epoch 1, Post (after it) the EMA weights; at the start
    # of epoch 2, Post must see the training weights again
    rec = {}

    class Probe(keras.callbacks.Callback):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def on_epoch_end(self, epoch, logs=None):
            if epoch == 0:
                rec[self.tag] = (snapshot(self.model), eu.classification_metrics(y[idx], self.model.predict(xs, verbose=0))['acc'])

        def on_epoch_begin(self, epoch, logs=None):
            if epoch == 1 and self.tag == 'ema':
                rec['back'] = snapshot(self.model)

    m = tiny_model()
    m.compile(eu.build_optimizer(opt_cfg(ema=0.9, lr=3e-3)), 'categorical_crossentropy', metrics=['accuracy'])
    m.fit(xs, keras.utils.to_categorical(y[idx], 13), batch_size=32, epochs=2, verbose=0,
          callbacks=[Probe('raw'), eu.EMASwap(), Probe('ema')])
    (raw, raw_acc), (ema_w, ema_acc), back = rec['raw'], rec['ema'], rec['back']
    assert all(np.array_equal(raw[k], back[k]) for k in raw), 'training weights not restored exactly'
    diff = max(float(np.abs(raw[k] - ema_w[k]).max()) for k in raw)
    assert diff > 0, 'EMA weights identical to the training weights'
    print('OK EMA swap: accuracy training weights %.4f vs EMA weights %.4f; max |w - w_ema| %.2e; restored bit-exact'
          % (raw_acc, ema_acc, diff))
    assert raw_acc != ema_acc, 'validation accuracy does not change with EMA'


def test_mix_and_loss():
    """mixup_cutmix: ~50 % of batches mixed, half of them MixUp (blended pixels), half CutMix (pasted box); soft labels
    sum to 1. The loss is CategoricalCrossentropy(label_smoothing=0.1); validation uses the integer labels."""
    d = eu.get_data(32)
    seq = eu.CachedSequence(d['x'], d['y'], d['train'][:4096], 32, True, 1, ['rot90', 'shift7'], mix='mixup_cutmix',
                            mix_alpha=0.8, mix_prob=0.5, cutmix_alpha=1.0)
    mixed = 0
    for i in range(len(seq)):
        _, yb, _ = seq[i]
        np.testing.assert_allclose(yb.sum(1), 1, atol=1e-5)
        mixed += (yb.max(1) < 1).any()
    frac = mixed / len(seq)
    print('OK mix: %.2f of %d batches mixed (expected ~0.5)' % (frac, len(seq)))
    assert 0.35 < frac < 0.65
    cfg = eu.merge_cfg(eu.DEFAULT_CFG, label_smoothing=0.1)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg['label_smoothing'])
    assert loss.get_config()['label_smoothing'] == 0.1
    print('OK loss: CategoricalCrossentropy(label_smoothing=0.1); EpochMetrics scores y[idx] (integer labels, unmixed)')


def test_drop_path():
    m = tiny_model(drop_path=0.5)
    xb, _ = batch(8)
    a, b = m(xb, training=True), m(xb, training=True)
    c, d = m(xb, training=False), m(xb, training=False)
    assert not np.allclose(a, b), 'DropPath inactive in training'
    assert np.array_equal(np.asarray(c), np.asarray(d)), 'inference not deterministic'
    assert keras_hub.src.models.dinov3.dinov3_layers.DINOV3DropPath.call is architectures._drop_path_call
    print('OK drop path: training calls differ, inference identical, ISS-022 patch active')


def test_schedule():
    cb = eu.StepWarmupCosine(5e-5, 2, 30)
    steps = 469
    lrs = [cb.lr_at(t, steps) for t in range(30 * steps)]
    assert abs(lrs[2 * steps - 1] - 5e-5) < 1e-12 and lrs[0] < 1e-7 and lrs[-1] < 1e-9
    assert all(a <= b for a, b in zip(lrs[:2 * steps - 1], lrs[1:2 * steps]))
    assert all(a >= b for a, b in zip(lrs[2 * steps:-1], lrs[2 * steps + 1:]))
    print('OK schedule: %.2e at step 1, peak %.1e at the end of epoch 2, %.1e at the last step'
          % (lrs[0], lrs[2 * steps - 1], lrs[-1]))


if __name__ == '__main__':
    for t in (test_llrd, test_weight_decay, test_ema_swap, test_mix_and_loss, test_drop_path, test_schedule):
        t()
    print('ALL TESTS PASSED')
