"""Convolutional architectures for delivery 3 (DEC-015..DEC-017), used by experiment_utils.build_model.

- custom_cnn: our own CNN, built from cfg keys (conv_blocks, convs_per_block, kernel, downsample, head, head_dense).
- known: popular architectures from keras.applications, from scratch (weights=None, delivery 3) or with ImageNet
  weights (delivery 4), with the same head for all of them (global average pooling -> the Dense(13) added by
  build_model), so "from scratch vs pre-trained" is a direct comparison (DEC-015).
- hub: Vision Transformers from keras-hub presets (ViT, DINOv2), pre-trained only; the class token is the feature.
Pre-trained backbones get the input normalisation they were trained with (ChannelAffine, ISS-020): the pipeline feeds
them raw pixels in [0, 255] (cfg norm='raw').
"""
import json
import os

import keras
import keras_hub   # noqa: F401  (registers the keras-hub classes, also needed to load saved ViT models)
from keras import layers, ops, regularizers

KNOWN = {
    'vgg16': keras.applications.VGG16,              # Simonyan & Zisserman (2015)
    'resnet50': keras.applications.ResNet50,        # He et al. (2016)
    'inception_v3': keras.applications.InceptionV3,  # Szegedy et al. (2016), GoogLeNet family; needs >= 75 px
    'mobilenet_v2': keras.applications.MobileNetV2,  # Sandler et al. (2018), lightweight reference
    'densenet121': keras.applications.DenseNet121,  # Huang et al. (2017)
    'efficientnet_v2_s': keras.applications.EfficientNetV2S,  # Tan & Le (2021)
    'convnext_tiny': keras.applications.ConvNeXtTiny,  # Liu et al. (2022)
}

# Input normalisation of each ImageNet checkpoint, on pixels in [0, 255] (the preprocess_input of its keras.applications
# module): 'caffe' = RGB -> BGR and the ImageNet BGR mean subtracted; 'tf' = [-1, 1]; 'torch' = /255 then ImageNet
# mean/std. EfficientNetV2 and ConvNeXt carry their own preprocessing layers inside the model (None).
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PREPROCESS = {'vgg16': 'caffe', 'resnet50': 'caffe', 'inception_v3': 'tf', 'mobilenet_v2': 'tf', 'densenet121': 'torch',
              'efficientnet_v2_s': None, 'convnext_tiny': None}

# keras-hub presets (pre-trained only), resolved in KAGGLEHUB_CACHE (downloaded on the login node: no internet is assumed
# on the compute nodes). The input normalisation is read from each preset's image_converter.json (scale, offset on [0, 255]).
# The two DINOv3 ViT-L/16 share the architecture and differ only in the pre-training data: 1 689 M web images (LVD) or
# 493 M satellite images (SAT-493M), each with its own normalisation (IDEA-027).
HUB = {
    'vit_b16': {'cls': 'ViTBackbone', 'preset': 'vit_base_patch16_224_imagenet'},     # Dosovitskiy et al. (2021), ImageNet-21k + 1k
    'dinov2_b': {'cls': 'DINOV2Backbone', 'preset': 'dinov2_base'},                   # Oquab et al. (2024), LVD-142M
    'dinov3_l_web': {'cls': 'DINOV3Backbone', 'preset': 'dinov3_vit_large_lvd1689m'},  # Siméoni et al. (2025), LVD-1689M
    'dinov3_l_sat': {'cls': 'DINOV3Backbone', 'preset': 'dinov3_vit_large_sat493m'},   # Siméoni et al. (2025), SAT-493M
}


def affine_params(mode):
    """(scale, offset, bgr) such that x' = flip(x) * scale + offset reproduces each normalisation on [0, 255] pixels."""
    if mode == 'caffe':
        return [1.0, 1.0, 1.0], [-103.939, -116.779, -123.68], True
    if mode == 'tf':
        return [1 / 127.5] * 3, [-1.0] * 3, False
    if mode == 'torch':
        return [1 / (255 * s) for s in IMAGENET_STD], [-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)], False
    raise ValueError(mode)


@keras.saving.register_keras_serializable(package='xview')
class ChannelAffine(layers.Layer):
    """Per-channel x * scale + offset, optionally after RGB -> BGR (the 'caffe' mode of VGG16 / ResNet50)."""

    def __init__(self, scale, offset, bgr=False, **kwargs):
        super().__init__(**kwargs)
        self.scale, self.offset, self.bgr = list(scale), list(offset), bool(bgr)

    def call(self, x):
        if self.bgr:
            x = ops.flip(x, axis=-1)
        return x * ops.convert_to_tensor(self.scale, x.dtype) + ops.convert_to_tensor(self.offset, x.dtype)

    def get_config(self):
        return {**super().get_config(), 'scale': self.scale, 'offset': self.offset, 'bgr': self.bgr}


def _activation(x, cfg):
    if cfg['activation'] == 'leaky_relu':
        return layers.LeakyReLU(negative_slope=cfg['leaky_alpha'])(x)
    return layers.Activation(cfg['activation'])(x)


def custom_cnn(x, cfg):
    """Blocks of [Conv(k x k, 'same') -> BatchNorm -> activation] x convs_per_block, each block followed by a 2x
    spatial reduction (max pooling, average pooling or a stride-2 last convolution), then the head: global average
    pooling (no parameters) or Flatten, optionally followed by one hidden Dense layer."""
    reg = regularizers.l2(cfg['l2']) if cfg['l2'] else None
    size = cfg['res'] // cfg['pool'] if cfg['pool'] > 1 else cfg['res']
    for w in cfg['conv_blocks']:
        for j in range(cfg['convs_per_block']):
            last = j == cfg['convs_per_block'] - 1
            stride = 2 if (cfg['downsample'] == 'stride' and last and size >= 2) else 1
            x = layers.Conv2D(w, cfg['kernel'], strides=stride, padding='same', use_bias=False,
                              kernel_initializer='he_normal', kernel_regularizer=reg)(x)
            x = layers.BatchNormalization()(x)
            x = _activation(x, cfg)
        if size >= 2:   # no reduction once the feature map is 1 x 1 (e.g. 5 blocks on a 16 x 16 input)
            if cfg['downsample'] == 'max':
                x = layers.MaxPooling2D(2)(x)
            elif cfg['downsample'] == 'avg':
                x = layers.AveragePooling2D(2)(x)
            size //= 2
    if cfg['head'] == 'gap':
        x = layers.GlobalAveragePooling2D()(x)
    else:
        x = layers.Flatten()(x)
    if cfg['head_dense']:
        x = layers.Dense(cfg['head_dense'], use_bias=False, kernel_initializer='he_normal', kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = _activation(x, cfg)
    return x


VGG16_BLOCKS = [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]   # (filters, convs) of configuration D, Simonyan & Zisserman


def vgg16_bn(x, cfg):
    """VGG16 (the 13 convolutions of keras.applications.VGG16: same widths, 3x3 'same', ReLU, default glorot init, 2x2 max
    pooling after each block) with BatchNorm after every convolution, the "vgg16_bn" variant (ISS-014: plain VGG16 only
    trains from scratch in a narrow lr window). Conv bias dropped, as BN's beta replaces it. Global average pooling head."""
    for filters, convs in VGG16_BLOCKS:
        for _ in range(convs):
            x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(2)(x)
    return layers.GlobalAveragePooling2D()(x)


def _call_backbone(base, x, bn_mode):
    # bn_mode 'frozen': the BatchNorm layers keep the ImageNet statistics (and their gamma / beta) while the rest of the
    # backbone is fine-tuned (Keras transfer-learning guide); 'train': they adapt to the new domain. ISS-021: in Keras 3
    # a training=False given when building a functional model is overridden by the training=True of fit, so it is done
    # with trainable=False, which puts a Keras 3 BatchNormalization in inference mode.
    if bn_mode == 'frozen':
        for layer in base._flatten_layers(include_self=False):
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
    return base(x, training=False) if bn_mode == 'frozen' else base(x)


def known(name, x, res, weights=None, bn_mode='train'):
    """keras.applications backbone without its ImageNet classifier, with global average pooling. weights=None: from
    scratch (delivery 3, input already normalised by build_model); 'imagenet': pre-trained, raw [0, 255] input."""
    if weights and PREPROCESS[name]:
        scale, offset, bgr = affine_params(PREPROCESS[name])
        x = ChannelAffine(scale, offset, bgr, name='imagenet_preprocess')(x)
    base = KNOWN[name](include_top=False, weights=weights, input_shape=(res, res, 3), pooling='avg')
    return _call_backbone(base, x, bn_mode)


def preset_path(preset):
    """Local folder of a keras-hub preset downloaded with kagglehub (latest version; the 'N.complete' files are markers)."""
    cache = os.environ.get('KAGGLEHUB_CACHE', '/home/y404/SCRATCH/y404034/kagglehub')
    root = os.path.join(cache, 'models', 'keras', preset.split('_')[0], 'keras', preset)   # vit / dinov2 / dinov3 / clip
    return os.path.join(root, max((v for v in os.listdir(root) if v.isdigit()), key=int))


def _drop_path_build(self, input_shape):
    self.seed_generator = keras.random.SeedGenerator()   # seeded by keras.utils.set_random_seed (python RNG)


def _drop_path_call(self, inputs, training=None):
    """Stochastic depth (Huang et al. 2016): each sample skips the residual branch with probability rate; kept ones are
    scaled by 1 / keep. ISS-022: keras-hub 0.25.1 fixes the noise shape at build time (fails with an unknown batch) and has
    no floor, so it multiplied by noise in [1, 1 / keep] instead of dropping anything."""
    if not training or self.rate == 0.0:
        return inputs
    keep = 1.0 - self.rate
    shape = (ops.shape(inputs)[0],) + (1,) * (len(inputs.shape) - 1)
    mask = ops.floor(keep + keras.random.uniform(shape, dtype=inputs.dtype, seed=self.seed_generator))
    return inputs / keep * mask


from keras_hub.src.models.dinov2.dinov2_layers import DINOV2DropPath  # noqa: E402
from keras_hub.src.models.dinov3.dinov3_layers import DINOV3DropPath  # noqa: E402

for _cls in (DINOV2DropPath, DINOV3DropPath):   # the layers only exist when drop_path_rate > 0: no effect on other runs
    _cls.build, _cls.call = _drop_path_build, _drop_path_call


def hub(name, x, res, bn_mode='train', drop_path=0.0, pool='cls'):
    """keras-hub Vision Transformer with its pre-trained weights; the feature is the class token of the last layer.
    drop_path > 0: stochastic depth, passed to the backbone config (DINOv2 / DINOv3 grow it linearly with depth).
    pool 'cls_mean' (EXP-084): the class token concatenated with the mean of the patch tokens (register tokens excluded),
    as in the DINOv2 / DINOv3 linear evaluations; 'cls' (default) is the class token alone."""
    spec = HUB[name]
    path = preset_path(spec['preset'])
    with open(os.path.join(path, 'image_converter.json')) as ifs:
        conv = json.load(ifs)['config']
    x = ChannelAffine(conv['scale'], conv['offset'], False, name='hub_preprocess')(x)
    extra = {'drop_path_rate': drop_path} if drop_path else {}
    base = getattr(keras_hub.models, spec['cls']).from_preset(path, image_shape=(res, res, 3), **extra)
    tokens = _call_backbone(base, x, bn_mode)
    cls = ops.take(tokens, 0, axis=1)
    if pool == 'cls':
        return cls
    assert pool == 'cls_mean', pool
    first_patch = 1 + int(getattr(base, 'num_register_tokens', 0))
    return ops.concatenate([cls, ops.mean(tokens[:, first_patch:, :], axis=1)], axis=-1)


def backbone_of(model):
    """The nested pre-trained (or known) backbone model inside a model built by experiment_utils.build_model."""
    nested = [l for l in model.layers if isinstance(l, keras.Model)]
    assert len(nested) == 1, [l.name for l in nested]
    return nested[0]
