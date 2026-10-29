"""EXP-068 preparation: does DINOv3-L train at 448 px, with which batch, and how fast? One subprocess per batch size (an
out-of-memory error must not poison the next one). Random inputs: only memory and time are measured.

    sbatch --partition=debug-gpu --gres=gpu:a100:1 --time=00:20:00 slurm/run.sbatch tools/probe_448.py
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def probe(bs, res):
    import numpy as np
    import keras
    import tensorflow as tf
    import architectures
    import experiment_utils as eu
    from sweep import D5_VIT, merge_cfg
    accum = max(1, 32 // bs)
    cfg = merge_cfg(eu.DEFAULT_CFG, **merge_cfg(D5_VIT, input_res=res, batch_size=bs,
                                                 optimizer={**D5_VIT['optimizer'], 'grad_accum': accum if accum > 1 else 0}))
    model = eu.build_model(cfg, None)
    tokens = architectures.backbone_of(model).output_shape
    model.compile(eu.build_optimizer(cfg['optimizer']), keras.losses.CategoricalCrossentropy(label_smoothing=0.1))
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 255, size=(bs, 224, 224, 3)).astype('float32')
    y = keras.utils.to_categorical(rng.integers(13, size=bs), 13)
    times = []
    for i in range(4 * accum + 8):
        t0 = time.time()
        model.train_on_batch(x, y)
        times.append(time.time() - t0)
    s_step = float(np.median(times[-8:]))
    t0 = time.time()
    model.predict(np.repeat(x, 128 // bs, 0), batch_size=32, verbose=0)
    peak = tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2 ** 30
    return {'res': res, 'batch': bs, 'grad_accum': accum, 'backbone_output': list(tokens), 'peak_gib': round(peak, 2),
            's_per_micro_step': round(s_step, 4), 's_per_epoch_train_15k': round(s_step * 14997 / bs, 1),
            's_predict_128_bs32': round(time.time() - t0, 3)}


if __name__ == '__main__':
    if len(sys.argv) == 3:
        print('RESULT ' + json.dumps(probe(int(sys.argv[1]), int(sys.argv[2]))), flush=True)
        sys.exit(0)
    # first run (job 1351939): 448 px with batch 32, 16 and 8 runs out of memory on an A100 40 GB (float32)
    for res, bs in [(224, 32), (448, 4), (448, 2)]:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), str(bs), str(res)], capture_output=True, text=True)
        out = [l for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        if out:
            print(out[0][7:], flush=True)
        else:
            err = [l for l in r.stderr.splitlines() if 'Error' in l or 'OOM' in l or 'exhausted' in l.lower()]
            print(json.dumps({'res': res, 'batch': bs, 'failed': err[-3:]}), flush=True)
