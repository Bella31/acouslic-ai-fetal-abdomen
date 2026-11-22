"""
FetalCLIP image encoder used as a frozen feature extractor, and the linear head trained on its
embeddings.

FetalCLIP (Maani et al., npj Digital Medicine 9, 767, 2026) is an open_clip ViT-L/14 image-text model
for fetal ultrasound with a 224x224 input and a 768-dimensional image embedding. Weights:
https://huggingface.co/numansaeed/fetalclip-model (CC BY-NC 4.0). Only the image encoder is used, in
evaluation mode and without gradients.

Preprocessing of one grayscale frame (8-bit, as stored in the .mha scans and the extracted .jpg frames):
  1. zero-pad to a square, centred, so the whole field of view is kept without distortion
  2. resize to 224x224 (bicubic)
  3. copy the gray channel to three channels
  4. normalize with the mean and standard deviation of the model's own open_clip transform
"""

import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

EMBED_DIM = 768
HF_REPO = 'numansaeed/fetalclip-model'
HF_WEIGHTS_FILE = 'FetalCLIP_weights.pt'
MODEL_KEY = 'FetalCLIP'
PREPROCESSING = ('zero-pad to square (centred), resize to {size}x{size} bicubic, gray to 3 channels, '
                 'normalize with the open_clip transform mean and std')


class PadToSquare(object):
    """Centre a grayscale PIL image on a black square canvas whose side is the longer image side."""

    def __call__(self, img):
        w, h = img.size
        side = max(w, h)
        if w == h:
            return img
        canvas = Image.new(img.mode, (side, side), 0)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas


class ToThreeChannels(object):
    def __call__(self, img):
        return img.convert('RGB')


def make_preprocess(mean, std, size=224):
    """Transform from a grayscale PIL frame to the encoder input tensor [3, size, size]."""
    return transforms.Compose([
        PadToSquare(),
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        ToThreeChannels(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def frame_to_pil(frame):
    """One frame of a scan (2-D array) as a grayscale PIL image, as the evaluation reads it."""
    return Image.fromarray(frame).convert('L')


def download_weights():
    """Path of the official weights, downloaded once into the Hugging Face cache (1.71 GB)."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO, filename=HF_WEIGHTS_FILE)


def load_encoder(config_path, weights_path, device):
    """The frozen FetalCLIP image encoder and its normalization.

    Returns (encoder, mean, std, image_size)."""
    import open_clip
    with open(config_path) as fh:
        config = json.load(fh)
    open_clip.factory._MODEL_CONFIGS[MODEL_KEY] = config
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_KEY, pretrained=weights_path, device='cpu')
    normalize = [t for t in preprocess.transforms if isinstance(t, transforms.Normalize)]
    if len(normalize) != 1:
        raise RuntimeError('expected one Normalize step in the open_clip transform, found %d' % len(normalize))
    mean = [float(v) for v in normalize[0].mean]
    std = [float(v) for v in normalize[0].std]
    encoder = model.visual
    del model
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.to(device)
    size = config['vision_cfg']['image_size']
    return encoder, mean, std, int(size if isinstance(size, int) else size[0])


def encode(encoder, images, device, batch_size=64):
    """Embeddings [N, EMBED_DIM] (float32 numpy) of a tensor of preprocessed images [N, 3, H, W]."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            out.append(encoder(images[i:i + batch_size].to(device)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, EMBED_DIM), dtype=np.float32)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


class FetalCLIPHead(nn.Module):
    """Linear classifier on a FetalCLIP image embedding; its input is the embedding, not the image."""

    def __init__(self, num_classes, embed_dim=EMBED_DIM):
        super(FetalCLIPHead, self).__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


# ------------------------------------------------------------------------- embedding cache ----
# <cache>/metadata.json            encoder weights and checksum, preprocessing, versions
# <cache>/frames_embeddings.npy    [M, 768] one row per distinct training/validation .jpg content
# <cache>/frames_index.csv         path (relative to the frames root), md5, row
# <cache>/scans/<scan>.npy         [frames, 768] every frame of an evaluated scan
# <cache>/scans/<scan>.json        frames, encoder_seconds

def scan_embedding_paths(cache, scan_id):
    base = os.path.join(cache, 'scans', scan_id.replace('.mha', ''))
    return base + '.npy', base + '.json'


def load_scan_embeddings(cache, scan_id):
    """(embeddings tensor [frames, 768], encoder seconds) of one scan from the cache."""
    npy, info = scan_embedding_paths(cache, scan_id)
    if not (os.path.exists(npy) and os.path.exists(info)):
        raise FileNotFoundError('no cached FetalCLIP embeddings for scan %s in %s' % (scan_id, cache))
    with open(info) as fh:
        meta = json.load(fh)
    emb = np.load(npy)
    if emb.shape[0] != int(meta['frames']):
        raise RuntimeError('cached embeddings of %s have %d rows, expected %d frames'
                           % (scan_id, emb.shape[0], meta['frames']))
    return torch.from_numpy(emb.astype(np.float32)), float(meta['encoder_seconds'])


def read_metadata(cache):
    path = os.path.join(cache, 'metadata.json')
    if not os.path.exists(path):
        raise FileNotFoundError('no metadata.json in the FetalCLIP embedding cache %s' % cache)
    with open(path) as fh:
        return json.load(fh)


# the metadata fields that determine the embeddings; caches that agree on all of them are interchangeable
CACHE_KEYS = ('weights_sha256', 'config', 'embed_dim', 'image_size', 'mean', 'std', 'preprocessing', 'dtype')


def cache_identity(meta):
    return {k: meta.get(k) for k in CACHE_KEYS}


def head_cache_mismatch(run_dir, cache):
    """Empty string if the head in run_dir was trained on embeddings with the same identity as the cache,
    otherwise the reason it was not."""
    path = os.path.join(run_dir, 'fetalclip.json')
    if not os.path.exists(path):
        return 'no fetalclip.json in %s' % run_dir
    with open(path) as fh:
        trained = json.load(fh).get('cache_identity')
    if trained is None:
        return '%s records no cache_identity' % path
    current = cache_identity(read_metadata(cache))
    differ = [k for k in CACHE_KEYS if trained.get(k) != current.get(k)]
    if differ:
        return ('the head in %s was trained on embeddings with a different %s than those in %s'
                % (run_dir, ', '.join(differ), cache))
    return ''
