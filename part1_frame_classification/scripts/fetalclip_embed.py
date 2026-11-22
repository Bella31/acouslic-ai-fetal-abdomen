"""
Compute FetalCLIP image embeddings once, for training the linear heads and for evaluation.

  frames   every training and validation frame (.jpg) in the subject-disjoint frame folders of both
           split families, the images the CNN backbones were trained on. A file content that appears in
           several folds or families is embedded once (files are matched by MD5, not by name).
  scans    every frame of every scan that is evaluated: the test scans of all folds and the
           Suboptimal-only scans, read from the .mha files as the evaluation reads them. The encoder
           time of each scan is recorded with the same convention as the evaluation's inference_time:
           from the preprocessed frames in memory to the embeddings, including the transfer to the GPU.

The encoder is frozen (evaluation mode, no gradients, float32). The cache layout and the preprocessing
are described in part1_frame_classification/src/fetalclip.py; metadata.json records the weights file and
its SHA-256, the preprocessing and the library versions. Re-running continues where it stopped (scans
already in the cache are skipped); a cache made with different weights or preprocessing is refused.

--smoke runs a short benchmark and consistency check in <cache>_smoke instead:
  - two scans embedded in full: frames per second, peak GPU memory, and the estimated time of the
    full run
  - the same 64 frames encoded again directly and compared with the cached embeddings
  - 20 training frames embedded from the .jpg file and from the .mha scan: cosine similarity (the
    effect of JPEG compression)
It writes smoke_report.json there.

Usage, from the repository root:
  python -m part1_frame_classification.scripts.fetalclip_embed --smoke
  python -m part1_frame_classification.scripts.fetalclip_embed
Default paths are set in part1_frame_classification/scripts/paper_evaluation/common.py.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image

if __package__ in (None, ''):
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     os.pardir, os.pardir)))
from part1_frame_classification.src import fetalclip as F
from part1_frame_classification.scripts.paper_evaluation import common as C

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
FAMILIES = ('opt_using_subopt', 'opt_no_subopt')
FRAME_SPLITS = ('train', 'val')


def say(text=''):
    print(text, flush=True)


def family_root(out, family):
    return os.path.join(out, 'cross_valid_folds_%s_subjdisjoint' % family)


def fold_dirs(root):
    return sorted((d for d in os.listdir(root) if d.isdigit() and os.path.isdir(os.path.join(root, d))), key=int)


def frame_files(out):
    """Relative paths (with '/') of every training and validation .jpg of both families."""
    files = []
    for family in FAMILIES:
        root = family_root(out, family)
        if not os.path.isdir(root):
            raise SystemExit('frame folder not found: %s' % root)
        for fold in fold_dirs(root):
            for split in FRAME_SPLITS:
                split_dir = os.path.join(root, fold, split)
                if not os.path.isdir(split_dir):
                    raise SystemExit('no %s frames in %s' % (split, os.path.join(root, fold)))
                for cls in sorted(os.listdir(split_dir)):
                    cls_dir = os.path.join(split_dir, cls)
                    if not os.path.isdir(cls_dir):
                        continue
                    for name in sorted(os.listdir(cls_dir)):
                        if name.lower().endswith('.jpg'):
                            files.append(os.path.relpath(os.path.join(cls_dir, name), out).replace(os.sep, '/'))
    return files


def read_ids(path):
    with open(path) as fh:
        return [ln.strip().replace('.mha', '') for ln in fh if ln.strip()]


def evaluated_scans(out, subopt_list):
    """Test scans of every fold of both families, plus the Suboptimal-only scans."""
    scans = set(read_ids(subopt_list))
    for family in FAMILIES:
        root = family_root(out, family)
        for fold in fold_dirs(root):
            scans.update(read_ids(os.path.join(root, fold, 'data_split', 'test_ids.txt')))
    return sorted(scans)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        h.update(fh.read())
    return h.hexdigest()


def read_scan(scan_dir, scan_id):
    path = os.path.join(scan_dir, scan_id + '.mha')
    if not os.path.exists(path):
        raise SystemExit('scan not found: %s' % path)
    return sitk.GetArrayFromImage(sitk.ReadImage(path))          # [frames, H, W]


def preprocess_scan(volume, preprocess):
    return torch.stack([preprocess(F.frame_to_pil(frame)) for frame in volume])


def timed_encode(encoder, images, device, batch_size):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    emb = F.encode(encoder, images, device, batch_size)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return emb, time.perf_counter() - t0


# --------------------------------------------------------------------------------- metadata ----

def build_metadata(args, weights, weights_sha, mean, std, size, device):
    import open_clip
    with open(args.config) as fh:
        config = json.load(fh)
    return {
        'created': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'weights_file': os.path.abspath(weights),
        'weights_sha256': weights_sha,
        'config': config,
        'embed_dim': F.EMBED_DIM,
        'image_size': size,
        'mean': mean,
        'std': std,
        'preprocessing': F.PREPROCESSING.format(size=size),
        'dtype': 'float32',
        'encoder_mode': 'eval, no gradients, float32',
        'frames_root': os.path.abspath(args.out),
        'scan_dir': os.path.abspath(args.scan_dir),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'versions': {'torch': torch.__version__, 'open_clip': getattr(open_clip, '__version__', 'unknown')},
    }


def check_or_write_metadata(cache, meta):
    """Refuse to add to a cache made with other weights, model config or preprocessing."""
    path = os.path.join(cache, 'metadata.json')
    if os.path.exists(path):
        with open(path) as fh:
            old = json.load(fh)
        differ = [k for k in F.CACHE_KEYS if old.get(k) != meta.get(k)]
        if differ:
            raise SystemExit('the cache %s was made with a different %s; use a new --cache folder'
                             % (cache, ', '.join(differ)))
        return old
    os.makedirs(cache, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(meta, fh, indent=2)
    return meta


# ----------------------------------------------------------------------------------- frames ----

def embed_frames(args, cache, encoder, preprocess, device):
    files = frame_files(args.out)
    index_path = os.path.join(cache, 'frames_index.csv')
    emb_path = os.path.join(cache, 'frames_embeddings.npy')
    if os.path.exists(index_path) and os.path.exists(emb_path):
        with open(index_path, newline='') as fh:
            have = {r['path'] for r in csv.DictReader(fh)}
        if set(files) <= have:
            say('frames: all %d files are already in the cache' % len(files))
            return
        say('frames: the cache lacks %d of the %d files; embedding all frames again' % (len(set(files) - have), len(files)))

    say('frames: %d training/validation files; computing MD5 checksums ...' % len(files))
    digests = [md5(os.path.join(args.out, f)) for f in files]
    first_path = {}
    for f, d in zip(files, digests):
        first_path.setdefault(d, f)
    unique = sorted(first_path)
    by_name = {}
    for f, d in zip(files, digests):
        by_name.setdefault(os.path.basename(f), set()).add(d)
    differing = sum(1 for v in by_name.values() if len(v) > 1)
    say('frames: %d distinct contents among %d files; %d file names with more than one content'
        % (len(unique), len(files), differing))

    row_of = {d: i for i, d in enumerate(unique)}
    out = np.zeros((len(unique), F.EMBED_DIM), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(unique), args.batch_size):
        chunk = unique[start:start + args.batch_size]
        images = []
        for d in chunk:
            with Image.open(os.path.join(args.out, first_path[d])) as im:
                images.append(preprocess(im.convert('L')))
        out[start:start + len(chunk)] = F.encode(encoder, torch.stack(images), device, args.batch_size)
        done = start + len(chunk)
        if done % (20 * args.batch_size) < args.batch_size or done == len(unique):
            rate = done / max(time.time() - t0, 1e-9)
            say('  %d/%d frames, %.1f frames/s, about %.0f min left'
                % (done, len(unique), rate, (len(unique) - done) / rate / 60.0))
    np.save(emb_path, out)
    with open(index_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['path', 'md5', 'row'])
        for f, d in zip(files, digests):
            w.writerow([f, d, row_of[d]])
    say('frames: wrote %s and %s' % (emb_path, index_path))


# ------------------------------------------------------------------------------------ scans ----

def embed_scans(args, cache, encoder, preprocess, device, scans):
    os.makedirs(os.path.join(cache, 'scans'), exist_ok=True)
    todo = [s for s in scans if not all(os.path.exists(p) for p in F.scan_embedding_paths(cache, s))]
    say('scans: %d to embed, %d already in the cache' % (len(todo), len(scans) - len(todo)))
    t0 = time.time()
    for i, scan in enumerate(todo, start=1):
        images = preprocess_scan(read_scan(args.scan_dir, scan), preprocess)
        emb, seconds = timed_encode(encoder, images, device, args.batch_size)
        npy, info = F.scan_embedding_paths(cache, scan)
        np.save(npy, emb)
        with open(info, 'w') as fh:
            json.dump({'scan': scan, 'frames': int(emb.shape[0]), 'encoder_seconds': seconds}, fh)
        per_scan = (time.time() - t0) / i
        say('  [%d/%d] %s: %d frames, encoder %.1f s; about %.0f min left'
            % (i, len(todo), scan, emb.shape[0], seconds, per_scan * (len(todo) - i) / 60.0))
    rows = []
    for scan in scans:
        with open(F.scan_embedding_paths(cache, scan)[1]) as fh:
            rows.append(json.load(fh))
    with open(os.path.join(cache, 'scans_index.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['scan', 'frames', 'encoder_seconds'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ('scan', 'frames', 'encoder_seconds')})
    say('scans: %d scans in %s' % (len(rows), os.path.join(cache, 'scans')))


# ------------------------------------------------------------------------------------ smoke ----

def smoke(args, cache, encoder, preprocess, device, scans):
    report = {}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    # 1. two scans in full: speed, and the estimate of the full run
    test_scans = scans[:2]
    embed_scans(args, cache, encoder, preprocess, device, test_scans)
    frames = seconds = 0
    for s in test_scans:
        emb, sec = F.load_scan_embeddings(cache, s)
        frames += emb.shape[0]
        seconds += sec
    fps = frames / seconds
    report['scans_benchmarked'] = test_scans
    report['encoder_frames_per_second'] = fps
    report['encoder_seconds_per_scan'] = seconds / len(test_scans)
    if device.type == 'cuda':
        report['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated(device) / 1024.0 ** 3
    files = frame_files(args.out)
    frames_per_scan = frames / len(test_scans)
    report['full_run_estimate_hours'] = {
        'scans (%d, encoder only)' % len(scans): len(scans) * frames_per_scan / fps / 3600.0,
        'training/validation frames (%d files, at most this many distinct)' % len(files): len(files) / fps / 3600.0,
    }

    # 2. cached embeddings against encoding the same frames again
    volume = read_scan(args.scan_dir, test_scans[0])
    direct = F.encode(encoder, preprocess_scan(volume[:64], preprocess), device, args.batch_size)
    cached = F.load_scan_embeddings(cache, test_scans[0])[0].numpy()[:64]
    report['cached_vs_direct_max_abs_difference'] = float(np.abs(direct - cached).max())

    # 3. the same frame from the .jpg and from the .mha
    pairs = []
    for f in files:
        name = os.path.basename(f)[:-4]
        scan, frame = name.rsplit('_', 1)
        if os.path.exists(os.path.join(args.scan_dir, scan + '.mha')):
            pairs.append((f, scan, int(frame)))
        if len(pairs) == 20:
            break
    jpg_images, mha_images = [], []
    for f, scan, frame in pairs:
        with Image.open(os.path.join(args.out, f)) as im:
            jpg_images.append(preprocess(im.convert('L')))
        mha_images.append(preprocess(F.frame_to_pil(read_scan(args.scan_dir, scan)[frame])))
    a = F.encode(encoder, torch.stack(jpg_images), device, args.batch_size)
    b = F.encode(encoder, torch.stack(mha_images), device, args.batch_size)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    report['jpg_vs_mha_cosine'] = {'frames': len(pairs), 'min': float(cos.min()), 'mean': float(cos.mean())}

    with open(os.path.join(cache, 'smoke_report.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    say('\nsmoke test report (%s):' % os.path.join(cache, 'smoke_report.json'))
    say(json.dumps(report, indent=2))


# ------------------------------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser(description='Compute FetalCLIP embeddings of the frames and scans.')
    ap.add_argument('--out', default=C.GPU_OUT, help='folder with the frame folders and lists (default: %(default)s)')
    ap.add_argument('--cache', help='embedding cache folder (default: <out>/fetalclip_embeddings)')
    ap.add_argument('--scan_dir', default=C.DEFAULT_SCAN_DIR, help='the .mha scans (default: %(default)s)')
    ap.add_argument('--subopt_list', help='Suboptimal-only scan list (default: <out>/subopt_cases.txt)')
    ap.add_argument('--weights', help='FetalCLIP_weights.pt (default: downloaded once from Hugging Face)')
    ap.add_argument('--config', default=os.path.join(REPO_ROOT, 'FetalCLIP_config.json'),
                    help='FetalCLIP model configuration (default: %(default)s)')
    ap.add_argument('--part', choices=['frames', 'scans', 'all'], default='all')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true',
                    help='short benchmark and consistency checks in <cache>_smoke (see the description)')
    args = ap.parse_args()

    cache = args.cache or os.path.join(args.out, 'fetalclip_embeddings')
    if args.smoke:
        cache = cache.rstrip('/\\') + '_smoke'
    args.subopt_list = args.subopt_list or os.path.join(args.out, 'subopt_cases.txt')
    device = torch.device(args.device)
    weights = args.weights or F.download_weights()
    say('weights: %s' % weights)
    weights_sha = F.sha256(weights)

    encoder, mean, std, size = F.load_encoder(args.config, weights, device)
    preprocess = F.make_preprocess(mean, std, size)
    meta = check_or_write_metadata(cache, build_metadata(args, weights, weights_sha, mean, std, size, device))
    say('cache: %s  (weights sha256 %s..., %s)' % (cache, meta['weights_sha256'][:12], meta['preprocessing']))
    scans = evaluated_scans(args.out, args.subopt_list)

    if args.smoke:
        smoke(args, cache, encoder, preprocess, device, scans)
        return
    if args.part in ('frames', 'all'):
        embed_frames(args, cache, encoder, preprocess, device)
    if args.part in ('scans', 'all'):
        embed_scans(args, cache, encoder, preprocess, device, scans)
    say('done')


if __name__ == '__main__':
    main()
