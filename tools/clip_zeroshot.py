"""EXP-054 (IDEA-026): the zero-training end of the transfer spectrum. CLIP ViT-B/16 (Radford et al. 2021) on validation.

  - zero-shot: each crop is assigned the class whose text embedding is closest (cosine) to its image embedding. No
    xView label is used. Prompts fixed before running (not tuned on validation, DEC-020): 3 overhead-imagery templates,
    each reported alone, and their average embedding per class (Radford et al.'s prompt ensembling).
  - linear probe on the same image embeddings (logistic regression, C = 1, fixed), train -> validation: what a frozen
    vision-language model gives with the labels, comparable with EXP-052.
224 px, CLIP's own image normalisation (its image converter). Result: experiments/probes/EXP-054.json.
Usage: python tools/clip_zeroshot.py
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import keras_hub  # noqa: E402

from experiment_utils import EXP_DIR, get_data  # noqa: E402
from xview_data import CLASS_NAMES  # noqa: E402

PRESET = 'clip_vit_base_patch16'
TEMPLATES = ['a satellite image of a {}.', 'an aerial photo of a {}.', 'a top-down view of a {} seen from above.']
BS = 128


def preset_path():
    root = os.path.join(os.environ.get('KAGGLEHUB_CACHE', '/home/y404/SCRATCH/y404034/kagglehub'), 'models', 'keras',
                        'clip', 'keras', PRESET)
    return os.path.join(root, max(os.listdir(root), key=int))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main():
    path = preset_path()
    backbone = keras_hub.models.CLIPBackbone.from_preset(path)
    pre = keras_hub.models.CLIPPreprocessor.from_preset(path)
    data = get_data(224)
    x, y, tr, va = data['x'], data['y'], np.sort(data['train']), np.sort(data['valid'])

    def image_emb(idx):
        out = []
        for i in range(0, len(idx), BS):
            b = np.asarray(x[idx[i:i + BS]], dtype=np.float32)
            out.append(np.asarray(backbone.get_vision_embeddings(pre.image_converter(b))))
        return np.concatenate(out)

    def text_emb(template):
        prompts = [template.format(c.lower()) for c in CLASS_NAMES]
        tok = pre({'images': None, 'prompts': prompts})['token_ids']
        return unit(np.asarray(backbone.get_text_embeddings(tok)))

    eva = image_emb(va)
    res = {'preset': PRESET, 'templates': TEMPLATES, 'zero_shot': {}}
    texts = {t: text_emb(t) for t in TEMPLATES}
    texts['ensemble'] = unit(np.mean([texts[t] for t in TEMPLATES], 0))
    yva = y[va]
    for name, t in texts.items():
        pred = (unit(eva) @ t.T).argmax(1)
        cm = np.zeros((13, 13), int)
        np.add.at(cm, (yva, pred), 1)
        res['zero_shot'][name] = {'acc': float(np.mean(pred == yva)),
                                  'recall': {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASS_NAMES)},
                                  'confusion': cm.tolist()}
        print('zero-shot %-45s acc %.4f' % (name, res['zero_shot'][name]['acc']), flush=True)
    etr = image_emb(tr)
    sc = StandardScaler().fit(etr)
    p = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(etr), y[tr]).predict(sc.transform(eva))
    res['linear_probe'] = {'acc': float(np.mean(p == yva)),
                           'recall': {c: float(np.mean(p[yva == i] == i)) for i, c in enumerate(CLASS_NAMES)}}
    print('linear probe on CLIP image embeddings: acc %.4f' % res['linear_probe']['acc'], flush=True)
    out = os.path.join(EXP_DIR, 'probes', 'EXP-054.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as ofs:
        json.dump(res, ofs, indent=1)


if __name__ == '__main__':
    main()
