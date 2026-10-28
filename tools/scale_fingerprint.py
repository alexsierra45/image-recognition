"""EXP-053 (IDEA-025): can the lost object scale be recovered from the resampling fingerprint of each crop?

Every crop is 224 x 224 whatever the size of its object (no georeference or original bbox survives in the .tif files),
so a small object was enlarged more than a large one. Enlarging by a factor s leaves almost no energy above 1/s of the
Nyquist frequency, so the radial power spectrum of a crop should carry its enlargement factor, i.e. an indirect clue
of the real object size, which is what separates Small car / Truck / Bus / Dump truck. Own heuristic (not from a
paper): this script only measures whether the clue exists, with no model training on images.

Per image (224 px cache, grayscale, Hann window): fraction of spectral energy in 8 radial bands of the normalised
frequency (log10). Then, on the stratified split:
  - per class: median high-frequency fraction (bands above 0.5 of Nyquist);
  - separability: logistic regression (C = 1, fixed) on the 8 band features alone, train -> validation, for the 13
    classes and within the 4 vehicles, against the majority-class baseline;
  - rotation check: the 4 rotations of 90 degrees must give the same features (the spectrum is isotropic in radius).
CPU only (numpy FFT). Result: experiments/probes/EXP-053.json. Usage: python tools/scale_fingerprint.py
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment_utils import EXP_DIR, get_data  # noqa: E402
from xview_data import CLASS_NAMES  # noqa: E402

N_BANDS, RES, BS = 8, 224, 512
VEH = [CLASS_NAMES.index(c) for c in ('Small car', 'Truck', 'Bus', 'Dump truck')]


def band_index(res=RES):
    f = np.fft.fftfreq(res)   # cycles / pixel, Nyquist = 0.5
    r = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2) / 0.5
    return np.minimum((r * N_BANDS).astype(int), N_BANDS)   # band N_BANDS = corners beyond Nyquist (dropped)


def band_features(xb, bands, window):
    g = xb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)   # luminance
    g = (g - g.mean((1, 2), keepdims=True)) * window
    p = np.abs(np.fft.fft2(g)) ** 2
    e = np.stack([p[:, bands == k].sum(1) for k in range(N_BANDS)], 1)
    # flat crops (no intensity variation: zero energy) get equal fractions instead of 0 / 0; counted in the result
    return np.log10(np.where(e.sum(1, keepdims=True) > 0, e / np.maximum(e.sum(1, keepdims=True), 1e-30), 1 / N_BANDS) + 1e-12)


def main():
    data = get_data(RES)
    x, y, tr, va = data['x'], data['y'], np.sort(data['train']), np.sort(data['valid'])
    bands, w = band_index(), np.outer(np.hanning(RES), np.hanning(RES)).astype(np.float32)
    idx = np.arange(len(y))
    feats = np.concatenate([band_features(np.asarray(x[i:i + BS]), bands, w) for i in range(0, len(idx), BS)])
    rot = band_features(np.rot90(np.asarray(x[:64]), 1, axes=(1, 2)), bands, w)
    flat = np.concatenate([np.ptp(np.asarray(x[i:i + BS]).reshape(len(x[i:i + BS]), -1), 1) == 0
                           for i in range(0, len(idx), BS)])
    res = {'bands': N_BANDS, 'rotation_maxdiff': float(np.abs(rot - feats[:64]).max()),
           'flat_crops': {CLASS_NAMES[c]: int(flat[y == c].sum()) for c in range(13) if flat[y == c].any()}}
    hf = np.log10(np.sum(10 ** feats[:, N_BANDS // 2:], 1))
    res['median_log10_hf_fraction'] = {CLASS_NAMES[c]: float(np.median(hf[tr][y[tr] == c])) for c in range(13)}

    def separability(cls):
        mtr, mva = np.isin(y[tr], cls), np.isin(y[va], cls)
        ftr, fva, ytr, yva = feats[tr][mtr], feats[va][mva], y[tr][mtr], y[va][mva]
        sc = StandardScaler().fit(ftr)
        p = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(ftr), ytr).predict(sc.transform(fva))
        majority = np.bincount(ytr).argmax()
        return {'acc': float(np.mean(p == yva)), 'majority_baseline': float(np.mean(yva == majority)),
                'recall': {CLASS_NAMES[c]: float(np.mean(p[yva == c] == c)) for c in cls}}

    res['all13'] = separability(list(range(13)))
    res['vehicles4'] = separability(VEH)
    out = os.path.join(EXP_DIR, 'probes', 'EXP-053.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as ofs:
        json.dump(res, ofs, indent=1)
    np.save(os.path.join(EXP_DIR, 'probes', 'EXP-053_band_features.npy'), feats.astype(np.float32))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
