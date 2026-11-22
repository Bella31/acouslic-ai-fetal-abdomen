"""
Train the FetalCLIP linear heads (RelNet, OptNet and Opt-only, five folds) on cached embeddings.

Each head sees exactly the frames, labels and splits of the CNN network it corresponds to: the dataset
is built by make_binary_dataset from the same fold folder, with the same class mapping, and trained by
the same train() function with the settings of train_subject_disjoint.py (SETTINGS: AdamW, learning rate,
weight decay, batch size, epochs, early stopping on validation accuracy from min_epoch on). The input of
each image is its cached FetalCLIP embedding (fetalclip_embed.py), so there is no image augmentation.

Every head gets a numbered run folder in --log_dir, with the files of a CNN run: config.json
(model_name "fetalclip"), class_counts.csv, train_metrics.csv and model.pt (the head only). fetalclip.json
records the embedding cache it was trained on. Finished heads are listed in their own manifest,
fetalclip_manifest.csv in --log_dir, with the columns of the CNN manifest; heads already listed are
skipped. The CNN run folders and manifest are not touched.

Usage, from the repository root (default paths are set in paper_evaluation/common.py):
  python -m part1_frame_classification.scripts.fetalclip_train_heads
  python -m part1_frame_classification.scripts.fetalclip_train_heads --nets relnet --folds 0 1
"""

import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ''):
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     os.pardir, os.pardir)))
from part1_frame_classification.src import fetalclip as F
from part1_frame_classification.src.utils import ParamsReadWrite, get_create_model_dir, evaluate
from part1_frame_classification.scripts.paper_evaluation import common as C
from part1_frame_classification.scripts.train_classification import (
    NAME_TO_NEW, NAME_TO_NEW_OPT, NAME_TO_NEW_POS, make_binary_dataset, write_class_counts, train)
from part1_frame_classification.scripts.train_subject_disjoint import SETTINGS, NETWORKS, MANIFEST_COLUMNS

ARCH = 'fetalclip'
MANIFEST_NAME = 'fetalclip_manifest.csv'


def say(text=''):
    print(text, flush=True)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def class_mapping(spec):
    """The label mapping train_classification.get_binary_dataloaders uses for this network."""
    if spec['opt_only']:
        return NAME_TO_NEW_OPT
    if spec['pos_only']:
        return NAME_TO_NEW_POS
    return NAME_TO_NEW


def load_frame_cache(cache):
    index = {}
    with open(os.path.join(cache, 'frames_index.csv'), newline='') as fh:
        for r in csv.DictReader(fh):
            index[r['path']] = int(r['row'])
    return index, np.load(os.path.join(cache, 'frames_embeddings.npy'))


def embedding_dataset(ds, frames_root, index, embeddings):
    """(embeddings, labels) of an ImageFolder-style dataset, in its sample order."""
    rows, labels, missing = [], [], []
    for path, target in ds.samples:
        rel = os.path.relpath(path, frames_root).replace(os.sep, '/')
        if rel not in index:
            missing.append(rel)
            continue
        rows.append(index[rel])
        labels.append(ds.target_transform(target) if ds.target_transform is not None else target)
    if missing:
        raise SystemExit('%d frames have no cached embedding, e.g. %s; run fetalclip_embed.py first'
                         % (len(missing), missing[:3]))
    x = torch.from_numpy(embeddings[np.asarray(rows, dtype=np.int64)].astype(np.float32))
    y = torch.as_tensor(labels, dtype=torch.long)
    return TensorDataset(x, y)


def train_head(args, net, fold, index, embeddings, cache_meta, device):
    spec = NETWORKS[net]
    data_dir = os.path.join(args.out, 'cross_valid_folds_%s_subjdisjoint' % spec['family'], str(fold))
    mapping = class_mapping(spec)
    image_sets = {split: make_binary_dataset(data_dir, split, None, mapping, spec['pos_only'])
                  for split in ('train', 'val', 'test') if os.path.isdir(os.path.join(data_dir, split))}
    train_set = embedding_dataset(image_sets['train'], args.out, index, embeddings)
    val_set = embedding_dataset(image_sets['val'], args.out, index, embeddings)

    run_dir = get_create_model_dir(args.log_dir)
    ParamsReadWrite.write_config(
        os.path.join(run_dir, 'config.json'), data_dir, SETTINGS['epochs'], SETTINGS['batch_size'], SETTINGS['lr'],
        SETTINGS['weight_decay'], SETTINGS['patience'], SETTINGS['min_epoch'], False, spec['num_classes'],
        SETTINGS['loss'], spec['pos_only'], spec['opt_only'], ARCH, exclude_irrelevant=False)
    write_class_counts([(s, SimpleNamespace(dataset=d)) for s, d in image_sets.items()],
                       os.path.join(run_dir, 'class_counts.csv'))
    with open(os.path.join(run_dir, 'fetalclip.json'), 'w') as fh:
        json.dump({'embedding_cache': os.path.abspath(args.cache), 'cache_identity': F.cache_identity(cache_meta),
                   'input': 'cached embeddings, no image augmentation',
                   'seed': args.seed + 100 * fold + sorted(NETWORKS).index(net),
                   'train_frames': len(train_set), 'val_frames': len(val_set)}, fh, indent=2)

    torch.manual_seed(args.seed + 100 * fold + sorted(NETWORKS).index(net))
    train_loader = DataLoader(train_set, batch_size=SETTINGS['batch_size'], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=SETTINGS['batch_size'], shuffle=False)
    model = F.FetalCLIPHead(spec['num_classes'], int(cache_meta['embed_dim'])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'], weight_decay=SETTINGS['weight_decay'])
    if SETTINGS['loss'] != 'CE':
        raise SystemExit('only the CE loss of the CNN settings is implemented here, not %s' % SETTINGS['loss'])
    model_path = os.path.join(run_dir, 'model.pt')
    train(model, train_loader, val_loader, optimizer, CrossEntropyLoss(), epochs=SETTINGS['epochs'], device=device,
          model_save_path=model_path, metrics_path=os.path.join(run_dir, 'train_metrics.csv'),
          patience=SETTINGS['patience'], min_epoch=SETTINGS['min_epoch'], apply_mixup=False)
    if not os.path.exists(model_path):
        raise SystemExit('no model.pt was saved in %s' % run_dir)
    model.load_state_dict(torch.load(model_path, map_location=device))
    return run_dir, data_dir, evaluate(model, val_loader, device), len(train_set), len(val_set)


def main():
    ap = argparse.ArgumentParser(description='Train the FetalCLIP linear heads on cached embeddings.')
    ap.add_argument('--out', default=C.GPU_OUT, help='folder with the frame folders (default: %(default)s)')
    ap.add_argument('--cache', help='embedding cache (default: <out>/fetalclip_embeddings)')
    ap.add_argument('--log_dir', help='run folders of the heads (default: <out>/network_fetalclip)')
    ap.add_argument('--nets', nargs='+', default=['relnet', 'optnet', 'optonly'], choices=['relnet', 'optnet', 'optonly'])
    ap.add_argument('--folds', nargs='+', type=int, default=list(C.FOLDS))
    ap.add_argument('--seed', type=int, default=20261122)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    args.cache = args.cache or os.path.join(args.out, 'fetalclip_embeddings')
    args.log_dir = args.log_dir or os.path.join(args.out, 'network_fetalclip')
    os.makedirs(args.log_dir, exist_ok=True)
    manifest = os.path.join(args.log_dir, MANIFEST_NAME)
    if not os.path.exists(manifest):
        with open(manifest, 'w', newline='') as fh:
            csv.writer(fh).writerow(MANIFEST_COLUMNS)
    with open(manifest, newline='') as fh:
        listed = list(csv.DictReader(fh))
    # a head already listed counts as done only if it was trained on embeddings identical to this cache's
    for r in listed:
        reason = F.head_cache_mismatch(os.path.join(args.log_dir, r['run_dir']), args.cache)
        if reason:
            raise SystemExit('%s; train the heads for this cache in a new --log_dir' % reason)
    done = {(r['network'], r['fold']) for r in listed}

    cache_meta = F.read_metadata(args.cache)
    index, embeddings = load_frame_cache(args.cache)
    device = torch.device(args.device)
    say('embedding cache %s: %d frame files, %d distinct embeddings; weights sha256 %s...'
        % (args.cache, len(index), len(embeddings), cache_meta['weights_sha256'][:12]))

    todo = [(n, f) for n in args.nets for f in args.folds if (n, str(f)) not in done]
    say('%d heads to train, %d already in %s' % (len(todo), len(args.nets) * len(args.folds) - len(todo), manifest))
    for net, fold in todo:
        say('\n=== fetalclip / %s / fold %d  (%s) ===' % (net, fold, now()))
        started, t0 = now(), time.time()
        run_dir, data_dir, val_acc, n_train, n_val = train_head(args, net, fold, index, embeddings, cache_meta, device)
        seconds = int(time.time() - t0)
        run = os.path.basename(run_dir)
        with open(manifest, 'a', newline='') as fh:
            csv.writer(fh).writerow([run, ARCH, net, fold, data_dir, started, now(), seconds])
        say('    %d training / %d validation frames; validation accuracy %.4f; %d s -> run folder %s'
            % (n_train, n_val, val_acc, seconds, run))
    say('\nheads are listed in %s' % manifest)


if __name__ == '__main__':
    main()
