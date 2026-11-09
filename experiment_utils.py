"""run_experiment(): one call = one training run (ffNN or CNN: cfg['arch']) on the cached xview data, logged to experiments/.

Outputs per run (id = '<EXP-###>_<variant>'):
  experiments/experiments.csv          one summary row
  experiments/history/<id>.json        per-epoch history, config, per-class recall, confusion matrix
  experiments/models/<id>.keras        best checkpoint (not versioned); <id>.weights.h5 with cfg save='weights' (CHG-045)
  experiments/oof/<id>_probs.npy       with cfg fold (5-fold CV, DEC-023): validation probabilities of the best epoch,
  experiments/oof/<id>_idx.npy         and their image indices (out-of-fold predictions)
"""
import contextlib
import copy
import csv
import json
import math
import os
import re
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
import keras
from keras import layers, regularizers

import architectures

from xview_data import CLASS_NAMES, NUM_CLASSES, ROOT, load_cache, load_train_annotations, split_indices

for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:  # TF already initialised (e.g. imported from a notebook after using the GPU): keep its setting
        pass
tf.config.experimental.enable_op_determinism()  # same seed -> same run, also on GPU (EXP-001)

EXP_DIR = os.path.join(ROOT, 'experiments')
CSV_PATH = os.path.join(EXP_DIR, 'experiments.csv')
HISTORY_DIR = os.path.join(EXP_DIR, 'history')
MODELS_DIR = os.path.join(EXP_DIR, 'models')
OOF_DIR = os.path.join(EXP_DIR, 'oof')
FOLDS_PATH = os.path.join(EXP_DIR, 'folds_5.json')
CSV_FIELDS = ['id', 'exp_id', 'phase', 'change', 'params', 'actual_epochs', 'best_epoch', 'train_acc', 'train_mean_recall',
              'val_acc', 'val_loss', 'mean_recall', 'min_recall', 'time_s', 's_per_epoch', 'notes', 'config']

DEFAULT_CFG = {
    # data
    'res': 224, 'stratify': True, 'seed': 1,
    'fold': None,             # None: the fixed 90/10 split | k in 1..5: fold k of folds_5.json is the validation (DEC-023)
    'save': 'keras',          # 'keras' (whole model + optimizer) | 'weights' (.weights.h5 only, ~4x smaller: CHG-045)
    # model
    'arch': 'mlp',            # 'mlp' (deliveries 1-2) | 'cnn' (own CNN) | 'vgg16_bn' | architectures.KNOWN | architectures.HUB (ViT)
    'norm': 'raw',            # 'raw' (pixels in [0, 255]) | 'scale' (Rescaling 1/255) | 'standardize' (per-channel train mean/std)
    'input_relu': False,      # the original Activation('relu') right after Flatten (ISS-001)
    'pool': 1,                # >1: AveragePooling2D(pool) right after the input scaling (res 32 + pool 2 = area to 16: EXP-027)
    'hidden': [],             # widths of the hidden Dense layers
    'activation': 'relu',     # relu | leaky_relu | elu | gelu | selu | tanh
    'leaky_alpha': 0.1,
    'init': None,             # None -> he_normal (ReLU family), lecun_normal (selu), glorot_uniform (tanh)
    'dropout': 0.0, 'l2': 0.0,
    'label_smoothing': 0.0,   # targets (1 - eps) one-hot + eps / K (EXP-022); 0 -> the plain cross-entropy string loss
    'bn': None,               # None | 'before' (Dense -> BN -> act) | 'after' (Dense -> act -> BN)
    # own CNN (arch 'cnn', architectures.custom_cnn) and head of every CNN
    'conv_blocks': [32, 64, 128], 'convs_per_block': 2, 'kernel': 3,
    'downsample': 'max',      # 'max' | 'avg' | 'stride' (last conv of each block with stride 2)
    'head': 'gap',            # 'gap' (global average pooling) | 'flatten'
    'head_dense': 0,          # units of a hidden Dense layer in the head (0 = none)
    'head_dropout': 0.0,      # Dropout right before the output layer (CNN only)
    # transfer learning (delivery 4, CHG-040): pre-trained backbones take raw pixels (norm 'raw') and normalise inside
    'weights': None,          # None (from scratch) | 'imagenet' (KNOWN archs; HUB archs are always pre-trained)
    'freeze': False,          # True: backbone not trainable, only the head learns (linear probe; stage 1 of LP-FT)
    'bn_mode': 'train',       # 'train' | 'frozen' (backbone in inference mode: BatchNorm keeps the ImageNet statistics)
    'init_from': None,        # run id whose saved weights initialise the model (stage 2 of LP-FT: same architecture)
    'drop_path': 0.0,         # stochastic depth of the HUB transformers (rate of the last block, linear from 0; Huang et al. 2016)
    'loss': 'ce',             # 'ce' | 'logit_adjust' (logits + la_tau * log prior during training: Menon et al. 2021)
    'la_tau': 1.0,
    'precision': 'float32',   # 'float32' | 'mixed_float16' (softmax kept in float32)
    'eval_batch_size': 256,   # batch of the per-epoch validation pass and of the final predictions
    # optimisation
    'optimizer': {'name': 'adam', 'lr': 1e-3, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-8, 'amsgrad': True,
                  'clipnorm': 1.0, 'momentum': 0.0, 'nesterov': False, 'weight_decay': 0.0},
    'batch_size': 16, 'epochs': 20,
    'monitor': 'val_loss',    # val_loss | val_accuracy | val_mean_recall: checkpoint, EarlyStopping and ReduceLROnPlateau
    'es_patience': 10, 'rlr_patience': 4, 'rlr_factor': 0.1,
    'schedule': 'plateau',    # plateau | cosine | exponential | constant
    'exp_decay': 0.9, 'warmup_epochs': 0,
    # imbalance and augmentation
    'class_weight': None,     # None | 'inverse' | 'sqrt'
    'oversample': None,       # None | alpha: sample class c with prob proportional to n_c**(1 - alpha) (1 = balanced)
    'bootstrap': False,       # True: train on a bootstrap sample of the training split (bagging, IDEA-015)
    'class_map': None,        # None | 'vehicles5': the 4 vehicles + 'Other' (specialist, IDEA-021; see CLASS_GROUPS)
    'train_on_all': False,    # True: train on train + validation for a fixed number of epochs, no ES / RLR (IDEA-019)
    'lr_drops': [],           # schedule 'drops': 1-based epochs from which the lr is multiplied by rlr_factor once more
    'augment': [],            # subset of ['flip', 'rot90', 'color', 'shiftK', 'rcrop', 'jitter', 'erase'] (see augment_batch)
    'mix': None,              # None | 'mixup' | 'cutmix': mixes images and labels within the batch
    'mix_alpha': 0.2,         # Beta(alpha, alpha) of the mixing proportion
    # delivery 5 (EXP-067, CHG-046): mix 'mixup_cutmix' = with prob mix_prob one of the two per batch (50/50), MixUp with
    # mix_alpha and CutMix with cutmix_alpha; optimizer 'adamw_llrd' reads optimizer keys llrd (layer-wise lr decay per
    # block), ema (EMA decay of the weights, validation with the EMA weights) and grad_accum; schedule 'warmup_cosine_step'
    # = per-step linear warmup of warmup_epochs, then cosine to 0 at the end of `epochs`
    'mix_prob': 1.0, 'cutmix_alpha': 1.0,
    'vit_pool': 'cls',        # EXP-084: feature of a keras-hub ViT, 'cls' | 'cls_mean' (class token + mean of the patch tokens)
    'cutmix_share': 0.5,      # EXP-080: with 'mixup_cutmix', fraction of the mixed batches that use CutMix (0.5 = EXP-067;
                              # 0 = all MixUp, same random draws per batch)
    'input_res': None,        # EXP-068: the network sees the image bicubic-resized to this size inside the model (the data,
                              # augmentation and cache stay at `res`); None = `res`
}

_DATA = {}


def merge_cfg(base, **changes):
    cfg = copy.deepcopy(base)
    for k, v in changes.items():
        if k == 'optimizer':
            cfg['optimizer'].update(v)
        else:
            cfg[k] = v
    return cfg


def load_folds():
    """Validation indices of each of the 5 stratified folds over the 18 746 images (fold k -> folds[k - 1])."""
    with open(FOLDS_PATH) as ifs:
        return [np.asarray(f) for f in json.load(ifs)['folds']]


def get_data(res, stratify=True, fold=None):
    """Cached arrays and split. res < 224 is loaded into RAM; 224 (2.8 GB) stays memory-mapped.
    fold k (1..5): train on the other 4 folds of folds_5.json, validate on fold k (DEC-023)."""
    key = (res, stratify, fold)
    if key not in _DATA:
        x = load_cache('train', res, mmap=(res >= 224))
        _, y = load_train_annotations()
        if fold is None:
            tr, va = split_indices(y, stratify=stratify)
        else:
            folds = load_folds()
            va = np.sort(folds[fold - 1])
            tr = np.sort(np.concatenate([f for i, f in enumerate(folds) if i != fold - 1]))
        _DATA[key] = {'x': x, 'y': y, 'train': np.asarray(tr), 'valid': np.asarray(va)}
    return _DATA[key]


def channel_stats(data):
    """Per-channel mean and variance over the training split only (no validation information)."""
    if 'stats' not in data:
        s, s2, n = np.zeros(3), np.zeros(3), 0
        idx = np.sort(data['train'])
        for i in range(0, len(idx), 1024):
            b = np.asarray(data['x'][idx[i:i + 1024]], dtype=np.float64).reshape(-1, 3)
            s += b.sum(0); s2 += (b ** 2).sum(0); n += len(b)
        mean = s / n
        data['stats'] = (mean, s2 / n - mean ** 2)
    return data['stats']


def augment_batch(x, rng, ops):
    """Label-preserving transforms for overhead imagery (no canonical 'up'): D4 group + mild photometric jitter."""
    if 'rot90' in ops or 'flip' in ops:
        for i in range(len(x)):
            if 'rot90' in ops:
                x[i] = np.rot90(x[i], k=rng.integers(4))
            if 'flip' in ops:
                if rng.random() < 0.5:
                    x[i] = x[i, :, ::-1]
                if rng.random() < 0.5:
                    x[i] = x[i, ::-1, :]
    shift = max([int(o[5:]) for o in ops if o.startswith('shift')] or [0])
    if shift:   # random translation by up to `shift` pixels in each axis, reflecting at the border (EXP-025)
        h, w = x.shape[1:3]
        pad = np.pad(x, ((0, 0), (shift, shift), (shift, shift), (0, 0)), mode='reflect')
        for i in range(len(x)):
            dy, dx = rng.integers(-shift, shift + 1, size=2)
            x[i] = pad[i, shift + dy:shift + dy + h, shift + dx:shift + dx + w]
    if 'color' in ops:
        c = rng.uniform(0.8, 1.2, size=(len(x), 1, 1, 1)).astype(np.float32)      # contrast
        b = rng.uniform(-20, 20, size=(len(x), 1, 1, 1)).astype(np.float32)       # brightness (uint8 units)
        m = x.mean(axis=(1, 2, 3), keepdims=True)
        x = np.clip((x - m) * c + m + b, 0, 255)
    # delivery 3 (D3-6); each op only draws random numbers when present, so the older ops are unchanged
    if 'rcrop' in ops:   # random crop of 80-100 % of the side, resized back (scale jitter + translation)
        n, h = len(x), x.shape[1]
        side = rng.uniform(0.8, 1.0, size=n)
        y0 = rng.uniform(0, 1, size=n) * (1 - side)
        x0 = rng.uniform(0, 1, size=n) * (1 - side)
        boxes = np.stack([y0, x0, y0 + side, x0 + side], axis=1).astype(np.float32)
        x = tf.image.crop_and_resize(x, boxes, np.arange(n, dtype=np.int32), (h, h), method='bilinear').numpy()
    if 'jitter' in ops:  # mild photometric jitter: brightness, contrast, saturation and per-channel gain
        n = len(x)
        b = rng.uniform(-10, 10, size=(n, 1, 1, 1)).astype(np.float32)
        c = rng.uniform(0.9, 1.1, size=(n, 1, 1, 1)).astype(np.float32)
        s = rng.uniform(0.9, 1.1, size=(n, 1, 1, 1)).astype(np.float32)
        g = rng.uniform(0.95, 1.05, size=(n, 1, 1, 3)).astype(np.float32)
        gray = x.mean(axis=3, keepdims=True)
        x = gray + (x - gray) * s
        m = x.mean(axis=(1, 2, 3), keepdims=True)
        x = np.clip(((x - m) * c + m + b) * g, 0, 255)
    if 'erase' in ops:   # Random Erasing (Zhong et al. 2020): p 0.5, 2-10 % of the area, aspect 0.3-3.3, random values
        h, w = x.shape[1:3]
        for i in range(len(x)):
            if rng.random() < 0.5:
                area = rng.uniform(0.02, 0.10) * h * w
                ratio = np.exp(rng.uniform(np.log(0.3), np.log(1 / 0.3)))
                eh = min(h, max(1, int(round(np.sqrt(area * ratio)))))
                ew = min(w, max(1, int(round(np.sqrt(area / ratio)))))
                top, left = rng.integers(0, h - eh + 1), rng.integers(0, w - ew + 1)
                x[i, top:top + eh, left:left + ew] = rng.uniform(0, 255, size=(eh, ew, x.shape[3]))
    return x


def mix_batch(x, y, w, rng, kind, alpha):
    """MixUp (Zhang et al. 2018) or CutMix (Yun et al. 2019) within the batch: images, one-hot labels and sample
    weights are mixed with the same proportion lam ~ Beta(alpha, alpha) (one lam per batch)."""
    lam = float(rng.beta(alpha, alpha))
    perm = rng.permutation(len(x))
    if kind == 'mixup':
        x = lam * x + (1 - lam) * x[perm]
    else:   # cutmix: paste a box of area (1 - lam) from the permuted batch; lam = exact kept area
        h, wd = x.shape[1:3]
        ch, cw = int(round(h * np.sqrt(1 - lam))), int(round(wd * np.sqrt(1 - lam)))
        cy, cx = rng.integers(h), rng.integers(wd)
        y0, y1 = np.clip(cy - ch // 2, 0, h), np.clip(cy + ch - ch // 2, 0, h)
        x0, x1 = np.clip(cx - cw // 2, 0, wd), np.clip(cx + cw - cw // 2, 0, wd)
        x = x.copy()
        x[:, y0:y1, x0:x1] = x[perm, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * wd)
    return x, lam * y + (1 - lam) * y[perm], lam * w + (1 - lam) * w[perm]


class CachedSequence(keras.utils.PyDataset):
    """Batches from the uint8 cache, converted to float32 per batch. Returns (x, one_hot, sample_weight)."""

    def __init__(self, x, y, idx, batch_size, shuffle, seed, augment=(), sample_w=None, oversample=None, mix=None,
                 mix_alpha=0.2, n_classes=NUM_CLASSES, mix_prob=1.0, cutmix_alpha=1.0, cutmix_share=0.5):
        super().__init__()
        self.mix, self.mix_alpha, self.nc = mix, mix_alpha, n_classes
        self.mix_prob, self.cutmix_alpha, self.cutmix_share = mix_prob, cutmix_alpha, cutmix_share
        self.x, self.y, self.idx, self.bs = x, y, np.asarray(idx), batch_size
        self.shuffle, self.augment, self.sample_w = shuffle, list(augment), sample_w
        self.rng = np.random.default_rng(seed)
        self.p = None
        if oversample is not None:
            counts = np.bincount(y[self.idx], minlength=self.nc).astype(float)
            w = counts[y[self.idx]] ** (-float(oversample))   # per-sample prob ∝ n_c^-alpha -> class prob ∝ n_c^(1-alpha)
            self.p = w / w.sum()
        self.order = self.idx
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.idx) / self.bs)

    def on_epoch_end(self):
        if self.p is not None:
            self.order = self.rng.choice(self.idx, size=len(self.idx), replace=True, p=self.p)
        elif self.shuffle:
            self.order = self.rng.permutation(self.idx)

    def __getitem__(self, i):
        b = np.sort(self.order[i * self.bs:(i + 1) * self.bs])  # sorted reads are faster on the memmap
        xb = np.asarray(self.x[b], dtype=np.float32)
        if self.augment:
            xb = augment_batch(xb, self.rng, self.augment)
        yb = keras.utils.to_categorical(self.y[b], self.nc).astype(np.float32)
        wb = self.sample_w[self.y[b]].astype(np.float32) if self.sample_w is not None else np.ones(len(b), np.float32)
        if self.mix == 'mixup_cutmix':   # EXP-067: per batch, with prob mix_prob, MixUp or CutMix (cutmix_share CutMix)
            if self.rng.random() < self.mix_prob:
                kind = 'mixup' if self.rng.random() < 1 - self.cutmix_share else 'cutmix'
                xb, yb, wb = mix_batch(xb, yb, wb, self.rng, kind, self.mix_alpha if kind == 'mixup' else self.cutmix_alpha)
        elif self.mix:
            xb, yb, wb = mix_batch(xb, yb, wb, self.rng, self.mix, self.mix_alpha)
        return xb, yb, wb


def predict_probs(model, x, idx, batch_size=256):
    """Batched prediction (replaces the one-image-at-a-time model.predict of the notebook)."""
    idx = np.asarray(idx)
    out = []
    for i in range(0, len(idx), batch_size):
        out.append(model.predict_on_batch(np.asarray(x[idx[i:i + batch_size]], dtype=np.float32)))
    return np.concatenate(out)


def shifted(xs, dy, dx):
    """xs translated by (dy, dx) pixels with reflection at the border, as the 'shiftK' training augmentation."""
    if dy == dx == 0:
        return xs
    s = max(abs(dy), abs(dx))
    h, w = xs.shape[1:3]
    pad = np.pad(xs, ((0, 0), (s, s), (s, s), (0, 0)), mode='reflect')
    return pad[:, s + dy:s + dy + h, s + dx:s + dx + w]


def predict_tta(model, x, idx, tta, batch_size=256):
    """Test-time augmentation (EXP-026, EXP-046): mean softmax over 'rot90' (4 rotations) or 'rot90_shiftK'
    (4 rotations x 5 positions: the centre and shifts of K px in each axis); tta=None is predict_probs."""
    if not tta:
        return predict_probs(model, x, idx, batch_size)
    xs = np.asarray(x[idx], dtype=np.float32)
    if tta == 'rot90':
        offsets = [(0, 0)]
    else:
        assert tta.startswith('rot90_shift'), tta
        k = int(tta[len('rot90_shift'):])
        offsets = [(0, 0), (k, 0), (-k, 0), (0, k), (0, -k)]
    views = [shifted(np.rot90(xs, r, axes=(1, 2)), dy, dx) for r in range(4) for dy, dx in offsets]
    return np.mean([model.predict(v, batch_size=batch_size, verbose=0) for v in views], 0)


def inactive_units(model, x, idx):
    """Fraction of units of the first hidden Dense layer whose pre-activation is <= 0 for every validation image
    (for ReLU: dead units, which get no gradient). None if the model has no hidden layer."""
    dense = [l for l in model.layers if isinstance(l, layers.Dense)]
    if len(dense) < 2:
        return None
    sub = keras.Model(model.inputs, dense[0].output)
    pre = predict_probs(sub, x, np.sort(idx))
    return float((pre.max(0) <= 0).mean())


def classification_metrics(y_true, probs):
    y_pred = probs.argmax(1)
    n = probs.shape[1]   # 13, or the grouped classes of a specialist (class_map)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0))))
    return {'acc': float(np.mean(y_pred == y_true)), 'mean_recall': float(recall.mean()), 'min_recall': float(recall.min()),
            'recall': recall.tolist(), 'cm': cm.tolist(), 'loss': loss}


def class_weights(y_train, mode, n_classes=NUM_CLASSES):
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    w = len(y_train) / (n_classes * counts)          # inverse frequency: n_total / (n_classes * n_c)
    if mode == 'sqrt':
        w = np.sqrt(w)
    elif mode != 'inverse':
        raise ValueError(mode)
    return w / np.sum(w * counts / len(y_train))      # mean weight over the training samples = 1 (same loss scale)


@keras.saving.register_keras_serializable(package='xview')
class LogitAdjustedCE(keras.losses.Loss):
    """Logit-adjusted cross-entropy (Menon et al. 2021) on a softmax output: CE(softmax(log p + tau * log prior)),
    with log p the log-probabilities of the model. Only training changes; at prediction the model outputs softmax(z).
    It targets the balanced error, i.e. the mean recall."""

    def __init__(self, log_prior, tau=1.0, label_smoothing=0.0, name='logit_adjusted_ce', **kw):
        super().__init__(name=name, **kw)
        self.log_prior = [float(v) for v in log_prior]
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true, y_pred):
        logp = keras.ops.log(keras.ops.clip(keras.ops.cast(y_pred, 'float32'), 1e-7, 1.0))
        z = logp + self.tau * keras.ops.convert_to_tensor(self.log_prior, dtype='float32')
        if self.label_smoothing:   # targets (1 - eps) one-hot + eps / K, as in CategoricalCrossentropy
            y_true = y_true * (1 - self.label_smoothing) + self.label_smoothing / len(self.log_prior)
        return -keras.ops.sum(y_true * keras.ops.log_softmax(z, axis=-1), axis=-1)

    def get_config(self):
        return {**super().get_config(), 'log_prior': self.log_prior, 'tau': self.tau, 'label_smoothing': self.label_smoothing}


def build_model(cfg, data, n_classes=NUM_CLASSES):
    """Dispatch on cfg['arch']: the dense network of deliveries 1-2 (unchanged) or a CNN (delivery 3)."""
    if cfg['arch'] == 'mlp':
        return _build_mlp(cfg, data)
    r = cfg['res']
    inp = keras.Input(shape=(r, r, 3))
    x = inp
    if cfg['norm'] == 'scale':
        x = layers.Rescaling(1.0 / 255)(x)
    elif cfg['norm'] == 'standardize':
        mean, var = channel_stats(data)
        x = layers.Normalization(mean=mean.tolist(), variance=var.tolist())(x)
    if cfg['pool'] > 1:
        x = layers.AveragePooling2D(cfg['pool'])(x)
    if cfg['arch'] == 'cnn':
        x = architectures.custom_cnn(x, cfg)
    elif cfg['arch'] == 'vgg16_bn':
        x = architectures.vgg16_bn(x, cfg)
    elif cfg['arch'] in architectures.HUB:
        if cfg['input_res'] and cfg['input_res'] != r:   # EXP-068: bicubic upsampling on the GPU, clipped to the pixel range
            x = layers.Resizing(cfg['input_res'], cfg['input_res'], interpolation='bicubic')(x)
            x = layers.Lambda(lambda t: keras.ops.clip(t, 0.0, 255.0))(x)
        x = architectures.hub(cfg['arch'], x, cfg['input_res'] or r, cfg['bn_mode'], cfg['drop_path'], cfg['vit_pool'])
    else:
        x = architectures.known(cfg['arch'], x, r // cfg['pool'] if cfg['pool'] > 1 else r, cfg['weights'], cfg['bn_mode'])
    if cfg['head_dropout']:
        x = layers.Dropout(cfg['head_dropout'])(x)
    reg = regularizers.l2(cfg['l2']) if cfg['l2'] else None
    out = layers.Dense(n_classes, activation='softmax', kernel_regularizer=reg, dtype='float32')(x)
    return keras.Model(inp, out)


def _build_mlp(cfg, data):
    r = cfg['res']
    act = cfg['activation']
    init = cfg['init'] or {'selu': 'lecun_normal', 'tanh': 'glorot_uniform'}.get(act, 'he_normal')
    reg = regularizers.l2(cfg['l2']) if cfg['l2'] else None
    inp = keras.Input(shape=(r, r, 3))
    x = inp
    if cfg['norm'] == 'scale':
        x = layers.Rescaling(1.0 / 255)(x)
    elif cfg['norm'] == 'standardize':
        mean, var = channel_stats(data)
        x = layers.Normalization(mean=mean.tolist(), variance=var.tolist())(x)
    if cfg['pool'] > 1:
        x = layers.AveragePooling2D(cfg['pool'])(x)
    x = layers.Flatten()(x)
    if cfg['input_relu']:
        x = layers.Activation('relu')(x)
    for h in cfg['hidden']:
        x = layers.Dense(h, kernel_initializer=init, kernel_regularizer=reg, use_bias=cfg['bn'] != 'before')(x)
        if cfg['bn'] == 'before':
            x = layers.BatchNormalization()(x)
        if act == 'leaky_relu':
            x = layers.LeakyReLU(negative_slope=cfg['leaky_alpha'])(x)
        else:
            x = layers.Activation(act)(x)
        if cfg['bn'] == 'after':
            x = layers.BatchNormalization()(x)
        if cfg['dropout']:
            x = (layers.AlphaDropout if act == 'selu' else layers.Dropout)(cfg['dropout'])(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax', kernel_regularizer=reg)(x)
    return keras.Model(inp, out)


# Variables without weight decay in the ViT recipe (EXP-067): every 1-D variable (biases, LayerNorm gamma / beta, LayerScale)
# and the tokens / position embeddings, whose shape is (1, n, d)
NO_DECAY_TOKENS = ('cls_token', 'register_tokens', 'mask_token', 'position_embedding')


def no_decay(path, shape):
    return len(shape) <= 1 or any(t in path for t in NO_DECAY_TOKENS)


def llrd_block(path):
    """Block of a variable for layer-wise lr decay: 'encoder/layers_i/' -> i; the embeddings (patch embedding, class /
    register / mask tokens, position embedding) -> 0, as the first block; None for the rest (final norm, head) = the top."""
    # keras-hub prefixes the layer names with the backbone name ('dinov3_backbone_encoder/layers_3/...': ISS-024)
    m = re.search(r'(?:^|/|_)encoder/layers?_(\d+)/', path)
    if m:
        return int(m.group(1))
    return 0 if re.search(r'(?:^|/|_)embeddings/', path) else None


class LayerwiseAdamW(keras.optimizers.AdamW):
    """AdamW with layer-wise lr decay (Clark et al. 2020; Bao et al. 2022): variable of block i gets lr * llrd ** (top - i),
    the last block and the head the full lr. Adam is invariant to the gradient scale, so the lr itself is scaled, inside
    update_step. The decoupled weight decay uses the same per-variable lr (as torch param groups) and skips no_decay()."""

    def __init__(self, llrd=1.0, **kwargs):
        super().__init__(**kwargs)
        self.llrd = float(llrd)

    def build(self, var_list):
        excluded = [v for v in var_list if no_decay(v.path, v.shape)]
        self.exclude_from_weight_decay(var_list=excluded)   # must precede build
        super().build(var_list)
        blocks = [llrd_block(v.path) for v in var_list]
        top = max([b for b in blocks if b is not None], default=0)
        assert self.llrd == 1.0 or top > 0, 'layer-wise lr decay: no encoder blocks found in the variable paths'
        self.lr_scales = [1.0 if b is None else self.llrd ** (top - b) for b in blocks]
        self.no_decay_paths = [v.path for v in excluded]
        groups = {}
        for b, sc in zip(blocks, self.lr_scales):
            groups.setdefault('top' if b is None else b, sc)
        print('LayerwiseAdamW: %d variables, %d blocks, llrd %.3g, lr scale per block %s' % (
            len(var_list), top + 1, self.llrd, {k: round(v, 5) for k, v in groups.items()}), flush=True)
        print('LayerwiseAdamW: no weight decay on %d variables: %s' % (len(excluded), self.no_decay_paths), flush=True)

    def _scale(self, variable):
        return self.lr_scales[self._get_variable_index(variable)]

    def update_step(self, gradient, variable, learning_rate):
        return super().update_step(gradient, variable, learning_rate * self._scale(variable))

    def _apply_weight_decay(self, variables):
        if self.weight_decay is None:
            return
        for v in variables:
            if self._use_weight_decay(v):
                lr = keras.ops.cast(self.learning_rate, v.dtype) * self._scale(v)
                v.assign(v - v * keras.ops.cast(self.weight_decay, v.dtype) * lr)

    def get_config(self):
        return {**super().get_config(), 'llrd': self.llrd}


def build_optimizer(o):
    clip = o.get('clipnorm') or None
    name = o['name']
    if name == 'adamw_llrd':   # EXP-067
        ema = o.get('ema') or 0.0
        if ema and o.get('grad_accum'):   # Keras updates the EMA at every micro-step: same horizon in real updates (EXP-068)
            ema = ema ** (1.0 / o['grad_accum'])
        return LayerwiseAdamW(llrd=o.get('llrd', 1.0), learning_rate=o['lr'], weight_decay=o['weight_decay'],
                              beta_1=o['beta_1'], beta_2=o['beta_2'], epsilon=o['epsilon'], amsgrad=o['amsgrad'],
                              clipnorm=clip, use_ema=bool(ema), ema_momentum=ema or 0.99,
                              gradient_accumulation_steps=o.get('grad_accum') or None)
    if name == 'adam':
        return keras.optimizers.Adam(o['lr'], beta_1=o['beta_1'], beta_2=o['beta_2'], epsilon=o['epsilon'],
                                     amsgrad=o['amsgrad'], clipnorm=clip)
    if name == 'adamw':
        return keras.optimizers.AdamW(o['lr'], weight_decay=o['weight_decay'], beta_1=o['beta_1'], beta_2=o['beta_2'],
                                      epsilon=o['epsilon'], amsgrad=o['amsgrad'], clipnorm=clip)
    if name == 'sgd':
        return keras.optimizers.SGD(o['lr'], momentum=o['momentum'], nesterov=o['nesterov'], clipnorm=clip)
    if name == 'rmsprop':
        return keras.optimizers.RMSprop(o['lr'], momentum=o['momentum'], clipnorm=clip)
    raise ValueError(name)


class EpochMetrics(keras.callbacks.Callback):
    """Validation in one batched pass: adds val_loss, val_accuracy, val_mean_recall, learning_rate and epoch_time
    to the logs. Must be the first callback, so that ModelCheckpoint / EarlyStopping / ReduceLROnPlateau see them."""

    def __init__(self, x, y, idx, batch_size=256):
        super().__init__()
        self.x, self.y, self.idx, self.bs = x, y, idx, batch_size

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        m = classification_metrics(self.y[self.idx], predict_probs(self.model, self.x, self.idx, self.bs))
        logs['val_loss'], logs['val_accuracy'], logs['val_mean_recall'] = m['loss'], m['acc'], m['mean_recall']
        logs['learning_rate'] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        logs['epoch_time'] = time.time() - self.t0


class EMASwap(keras.callbacks.Callback):
    """Validation and checkpoint with the EMA weights (EXP-067): first callback, so at the end of each epoch it puts the EMA
    weights in the model before EpochMetrics and ModelCheckpoint, and puts the training weights back at the start of the
    next epoch. Exact swap through a copy (keras.callbacks.SwapEMAWeights swaps with additions, which loses low bits).
    After fit, Keras overwrites the model with the EMA slot; run_experiment reloads the best checkpoint anyway."""

    def __init__(self):
        super().__init__()
        self.swapped = False

    def swap(self):
        opt = self.model.optimizer
        for var, avg in zip(self.model.trainable_variables, opt._model_variables_moving_average):
            tmp = tf.identity(var.value)
            var.assign(avg)
            avg.assign(tmp)
        self.swapped = not self.swapped

    def on_epoch_end(self, epoch, logs=None):
        if not self.swapped:
            self.swap()

    def on_epoch_begin(self, epoch, logs=None):
        if self.swapped:
            self.swap()


class StepWarmupCosine(keras.callbacks.Callback):
    """schedule 'warmup_cosine_step': per-step linear warmup to the peak lr over warmup_epochs, then cosine to 0 at the
    last step of `epochs` (EXP-067; Loshchilov & Hutter 2017, Goyal et al. 2017)."""

    def __init__(self, peak, warmup_epochs, epochs):
        super().__init__()
        self.peak, self.warmup_epochs, self.epochs, self.epoch = peak, warmup_epochs, epochs, 0

    def lr_at(self, t, steps):
        warm, total = self.warmup_epochs * steps, self.epochs * steps
        if t < warm:
            return self.peak * (t + 1) / warm
        return self.peak * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch

    def on_train_batch_begin(self, batch, logs=None):
        self.model.optimizer.learning_rate.assign(self.lr_at(self.epoch * self.params['steps'] + batch, self.params['steps']))


class EpochLR(keras.callbacks.Callback):
    """Per-epoch learning rate: linear warmup, then cosine / exponential decay (or untouched for plateau/constant)."""

    def __init__(self, cfg):
        super().__init__()
        self.base, self.cfg = cfg['optimizer']['lr'], cfg

    def on_epoch_begin(self, epoch, logs=None):
        c, w = self.cfg, self.cfg['warmup_epochs']
        if c['schedule'] == 'warmup_cosine_step':   # per step, StepWarmupCosine
            return
        if epoch < w:
            lr = self.base * (epoch + 1) / (w + 1)
        elif c['schedule'] == 'cosine':
            t = (epoch - w) / max(1, c['epochs'] - w)
            lr = self.base * 0.5 * (1 + math.cos(math.pi * t))
        elif c['schedule'] == 'exponential':
            lr = self.base * c['exp_decay'] ** (epoch - w)
        elif c['schedule'] == 'drops':   # the ReduceLROnPlateau steps of a reference run, at fixed epochs (IDEA-019)
            lr = self.base * c['rlr_factor'] ** sum(d <= epoch + 1 for d in c['lr_drops'])
        elif epoch == w and w > 0:
            lr = self.base
        else:
            return
        self.model.optimizer.learning_rate.assign(lr)


@contextlib.contextmanager
def csv_lock(timeout=600):
    """Exclusive lock on experiments.csv across processes and nodes: mkdir is atomic on POSIX file systems (BeeGFS too),
    unlike flock, which BeeGFS only honours cluster-wide if the server enables it. A lock older than `timeout` is stale."""
    lock = CSV_PATH + '.lock'
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            try:   # the holder may release it between mkdir and stat
                if time.time() - os.path.getmtime(lock) > timeout:
                    os.rmdir(lock)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(0.2)
    try:
        yield
    finally:
        os.rmdir(lock)


# Grouped labels for specialists (IDEA-021): the listed classes keep their own label, every other class becomes `other`
CLASS_GROUPS = {'vehicles5': (['Small car', 'Truck', 'Bus', 'Dump truck'], 'Other')}


def group_labels(y, class_map):
    """y (13-class indices) -> labels of CLASS_GROUPS[class_map], and the new class names."""
    keep, other = CLASS_GROUPS[class_map]
    m = np.full(NUM_CLASSES, len(keep))
    for i, c in enumerate(keep):
        m[CLASS_NAMES.index(c)] = i
    return m[np.asarray(y)], keep + [other]


def slurm_info():
    """SLURM job id and GPU of this run (evidence for the logbook; None outside SLURM / without GPU)."""
    gpus = tf.config.list_physical_devices('GPU')
    name = tf.config.experimental.get_device_details(gpus[0]).get('device_name') if gpus else None
    return {'job_id': os.environ.get('SLURM_JOB_ID'), 'node': os.environ.get('SLURMD_NODENAME'), 'gpu': name}


def run_experiment(run_id, exp_id, phase, change, cfg, notes='', verbose=0):
    """Train one configuration, select the best epoch on validation (cfg['monitor']), log everything."""
    cfg = merge_cfg(DEFAULT_CFG, **cfg)
    for d in (HISTORY_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy(cfg['precision'])
    keras.utils.set_random_seed(cfg['seed'])  # python, numpy and TF seeds
    data = get_data(cfg['res'], cfg['stratify'], cfg['fold'])
    x, y, tr, va = data['x'], data['y'], data['train'], data['valid']
    class_names = CLASS_NAMES
    if cfg['class_map']:   # specialist: grouped labels, same images and split (IDEA-021)
        y, class_names = group_labels(y, cfg['class_map'])
    nc = len(class_names)
    if cfg['train_on_all']:   # IDEA-019: validation joins training; its metrics below are on seen images (not a measure)
        tr = np.concatenate([tr, va])
    if cfg['bootstrap']:   # N draws with replacement (~63.2 % unique images); own RNG stream, the rest of the run is unchanged
        tr = np.random.default_rng([cfg['seed'], 2]).choice(tr, size=len(tr), replace=True)

    model = build_model(cfg, data, nc)
    if cfg['init_from']:
        model.load_weights(os.path.join(MODELS_DIR, cfg['init_from'] + '.keras'))
    if cfg['freeze']:
        architectures.backbone_of(model).trainable = False   # before compile, so only the head is optimised
    if cfg['loss'] == 'logit_adjust':
        prior = np.bincount(y[tr], minlength=nc) / len(tr)
        loss = LogitAdjustedCE(np.log(prior), cfg['la_tau'], cfg['label_smoothing'])
    elif cfg['label_smoothing']:
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg['label_smoothing'])
    else:
        loss = 'categorical_crossentropy'
    model.compile(optimizer=build_optimizer(cfg['optimizer']), loss=loss, metrics=['accuracy'])
    sw = class_weights(y[tr], cfg['class_weight'], nc) if cfg['class_weight'] else None
    train_seq = CachedSequence(x, y, tr, cfg['batch_size'], True, cfg['seed'], cfg['augment'], sw, cfg['oversample'],
                               cfg['mix'], cfg['mix_alpha'], n_classes=nc, mix_prob=cfg['mix_prob'],
                               cutmix_alpha=cfg['cutmix_alpha'], cutmix_share=cfg['cutmix_share'])

    mon = cfg['monitor']
    mode = 'min' if mon == 'val_loss' else 'max'
    weights_only = cfg['save'] == 'weights'
    model_path = os.path.join(MODELS_DIR, run_id + ('.weights.h5' if weights_only else '.keras'))
    callbacks = [EpochMetrics(x, y, va, cfg['eval_batch_size']), EpochLR(cfg),
                 keras.callbacks.ModelCheckpoint(model_path, monitor=mon, mode=mode, save_best_only=not cfg['train_on_all'],
                                                 save_weights_only=weights_only),
                 keras.callbacks.TerminateOnNaN()]
    if not cfg['train_on_all']:   # with train_on_all there is no held-out data: fixed epochs, the last one is kept
        callbacks.insert(3, keras.callbacks.EarlyStopping(mon, mode=mode, patience=cfg['es_patience']))
    if cfg['schedule'] == 'plateau' and not cfg['train_on_all']:
        callbacks.insert(3, keras.callbacks.ReduceLROnPlateau(mon, mode=mode, factor=cfg['rlr_factor'],
                                                              patience=cfg['rlr_patience']))
    if cfg['schedule'] == 'warmup_cosine_step':
        callbacks.insert(2, StepWarmupCosine(cfg['optimizer']['lr'], cfg['warmup_epochs'], cfg['epochs']))
    if cfg['optimizer'].get('ema'):   # first: EMA weights in the model before EpochMetrics and ModelCheckpoint
        callbacks.insert(0, EMASwap())
    t0 = time.time()
    h = model.fit(train_seq, epochs=cfg['epochs'], callbacks=callbacks, verbose=verbose)
    elapsed = time.time() - t0
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    vals = np.array(hist[mon])
    best = int(np.nanargmin(vals) if mode == 'min' else np.nanargmax(vals)) if np.isfinite(vals).any() else len(vals) - 1
    if cfg['train_on_all']:
        best = len(vals) - 1

    if os.path.exists(model_path):
        model.load_weights(model_path)
    val_probs = predict_probs(model, x, va, cfg['eval_batch_size'])
    val = classification_metrics(y[va], val_probs)
    if cfg['fold'] is not None:   # out-of-fold predictions of the selected epoch (tools/cv_eval.py)
        os.makedirs(OOF_DIR, exist_ok=True)
        np.save(os.path.join(OOF_DIR, run_id + '_probs.npy'), val_probs.astype(np.float32))
        np.save(os.path.join(OOF_DIR, run_id + '_idx.npy'), np.asarray(va))
    full_tr = data['train']   # the whole training split, also with bootstrap (the gap stays comparable)
    trn = classification_metrics(y[full_tr], predict_probs(model, x, full_tr, cfg['eval_batch_size']))
    val['inactive_units'] = inactive_units(model, x, va)

    row = {'id': run_id, 'exp_id': exp_id, 'phase': phase, 'change': change, 'params': model.count_params(),
           'actual_epochs': len(vals), 'best_epoch': best + 1, 'train_acc': round(trn['acc'], 4),
           'train_mean_recall': round(trn['mean_recall'], 4), 'val_acc': round(val['acc'], 4),
           'val_loss': round(val['loss'], 4), 'mean_recall': round(val['mean_recall'], 4),
           'min_recall': round(val['min_recall'], 4), 'time_s': round(elapsed, 1),
           's_per_epoch': round(float(np.mean(hist['epoch_time'])), 2), 'notes': notes,
           'config': json.dumps(cfg, sort_keys=True)}
    with open(os.path.join(HISTORY_DIR, run_id + '.json'), 'w') as ofs:
        json.dump({'id': run_id, 'exp_id': exp_id, 'phase': phase, 'change': change, 'config': cfg, 'history': hist,
                   'best_epoch': best + 1, 'val': val, 'train': {k: trn[k] for k in ('acc', 'mean_recall', 'recall', 'loss')},
                   'class_names': class_names, 'slurm': slurm_info()}, ofs, indent=1)
    with csv_lock():   # ISS-016: several SLURM jobs may finish at once; the read-modify-write must not interleave
        rows = []
        if os.path.exists(CSV_PATH):
            with open(CSV_PATH, newline='') as ifs:
                rows = [r for r in csv.DictReader(ifs) if r['id'] != run_id]   # re-running an id replaces its row
        rows.append(row)
        tmp = CSV_PATH + '.tmp'
        with open(tmp, 'w', newline='') as ofs:
            w = csv.DictWriter(ofs, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, CSV_PATH)
    print('%-28s %-40s params=%-9d ep=%2d/%2d train_acc=%.3f val_acc=%.3f mean_recall=%.3f min_rec=%.3f %.0fs'
          % (run_id, change[:40], row['params'], best + 1, len(vals), trn['acc'], val['acc'], val['mean_recall'],
             val['min_recall'], elapsed), flush=True)
    return row
