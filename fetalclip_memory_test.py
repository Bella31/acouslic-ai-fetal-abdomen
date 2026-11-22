#!/usr/bin/env python3
"""Synthetic FetalCLIP-CLS training smoke test; no research data needed."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, help='Original FetalCLIP_weights.pt; otherwise download official weights')
    p.add_argument('--config', type=Path, default=HERE / 'FetalCLIP_config.json')
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[1])
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--checkpointing', choices=['both', 'off', 'on'], default='both')
    p.add_argument('--precision', choices=['auto', 'fp16', 'bf16'], default='auto')
    p.add_argument('--output', type=Path)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--result-file', type=Path, help=argparse.SUPPRESS)
    return p


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def worker(args):
    r = {'status': 'error', 'batch_size': args.batch_sizes[0],
         'checkpointing': args.checkpointing == 'on', 'requested_steps': args.steps}
    torch = None
    try:
        import gc
        import importlib.metadata
        import torch
        import open_clip
        from peft import LoraConfig, get_peft_model
        r['versions'] = {k: importlib.metadata.version(k) for k in
                         ['torch', 'torchvision', 'open-clip-torch', 'peft', 'transformers']}
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available. Run on the NVIDIA GPU machine with CUDA-enabled PyTorch.')
        device = torch.device('cuda:0')
        props = torch.cuda.get_device_properties(device)
        r.update(gpu=props.name, total_gpu_gib=props.total_memory / GIB,
                 torch_cuda=torch.version.cuda, python=sys.version, weights=str(args.weights))
        free, total = torch.cuda.mem_get_info(device)
        r['initial_free_gpu_gib'] = free / GIB
        dtype = torch.bfloat16 if (args.precision == 'bf16' or
                 (args.precision == 'auto' and torch.cuda.is_bf16_supported())) else torch.float16
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 unsupported on this GPU; use --precision fp16.')
        r['precision'] = str(dtype)
        torch.manual_seed(20261122)
        torch.cuda.manual_seed_all(20261122)
        config = json.loads(args.config.read_text())
        open_clip.factory._MODEL_CONFIGS['FetalCLIP'] = config
        print('Loading original pretrained weights on CPU...', flush=True)
        full, _, _ = open_clip.create_model_and_transforms(
            'FetalCLIP', pretrained=str(args.weights), device='cpu', precision='fp32')
        encoder = full.visual
        input_dim = encoder.proj.shape[1]
        del full
        gc.collect()
        for param in encoder.parameters():
            param.requires_grad = False
        lora_config = LoraConfig(r=8, lora_alpha=16,
            target_modules=['c_fc', 'c_proj', 'out_proj'], lora_dropout=0.1, bias='none')
        encoder = get_peft_model(encoder, lora_config)
        if r['checkpointing']:
            encoder.get_base_model().set_grad_checkpointing(True)
        model = torch.nn.ModuleDict({'encoder': encoder,
                                    'classifier': torch.nn.Linear(input_dim, 1)})
        model.train()
        model.to(device)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        r['total_parameters'] = sum(p.numel() for p in model.parameters())
        r['trainable_parameters'] = sum(p.numel() for _, p in trainable)
        r['lora_targets'] = ['c_fc', 'c_proj', 'out_proj']
        r['lora_rank'] = 8
        # Explicitly avoid foreach optimizer temporaries on a small GPU.
        optimizer = torch.optim.AdamW([p for _, p in trainable], lr=3e-4, foreach=False)
        scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
        image_size = config['vision_cfg']['image_size']
        if isinstance(image_size, int):
            image_size = [image_size, image_size]
        x = torch.randn(args.batch_sizes[0], 3, *image_size, device=device)
        # Also supports checkpoint implementations that require a differentiable input.
        x.requires_grad_(r['checkpointing'])
        y = torch.zeros(args.batch_sizes[0], 1, device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        r['steps'] = []
        r['parameters_without_gradients'] = []
        r['successful_optimizer_steps'] = 0
        active_lora = False
        active_head = False
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            x.grad = None
            y.fill_(float(step % 2))
            start = time.perf_counter()
            with torch.autocast(device_type='cuda', dtype=dtype):
                logits = model['classifier'](model['encoder'](x))
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite loss.')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite_grads = all(torch.isfinite(p.grad).all().item()
                               for _, p in trainable if p.grad is not None)
            for name, param in trainable:
                if param.grad is not None and finite_grads and torch.count_nonzero(param.grad).item():
                    active_lora |= 'lora_' in name
                    active_head |= name.startswith('classifier.')
            r['parameters_without_gradients'] = [n for n, p in trainable if p.grad is None]
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            if not skipped:
                if not finite_grads:
                    raise RuntimeError('Non-finite gradients without a skipped optimizer step.')
                r['successful_optimizer_steps'] += 1
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info(device)
            row = {'step': step + 1, 'loss': loss.item(),
                   'seconds': time.perf_counter() - start,
                   'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / GIB,
                   'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / GIB,
                   'free_gpu_gib_after_step': free / GIB, 'optimizer_step_skipped': skipped}
            r['steps'].append(row)
            print(json.dumps(row), flush=True)
        r['active_lora_gradients'] = active_lora
        r['active_classifier_gradients'] = active_head
        if not active_lora or not active_head or r['successful_optimizer_steps'] == 0:
            raise RuntimeError('Training not verified: missing nonzero gradients or no successful optimizer step. Try --steps 6 for FP16 scaling.')
        r['status'] = 'pass'
        r['warnings'] = []
        if r['parameters_without_gradients']:
            r['warnings'].append('Some trainable parameters received no gradients. Inspect their names before full training; attention out_proj LoRA may be bypassed by MultiheadAttention internals.')
        if r['steps'][-1]['free_gpu_gib_after_step'] < 1.0:
            r['warnings'].append('Less than 1 GiB free after the last step: limited headroom for a real training pipeline.')
    except Exception as exc:
        r['status'] = 'oom' if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError) else 'error'
        r['error'] = str(exc)
        r['traceback'] = traceback.format_exc()
        print(r['traceback'], flush=True)
    finally:
        if torch is not None and torch.cuda.is_available():
            try:
                r['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / GIB
                r['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / GIB
            except Exception:
                pass
        save(args.result_file, r)
    return 0 if r['status'] == 'pass' else 1


def main():
    args = parser().parse_args()
    if args.steps < 2 or any(b < 1 for b in args.batch_sizes):
        raise SystemExit('Use at least two steps and positive batch sizes.')
    if args.worker:
        return worker(args)
    # Check CUDA before downloading a large checkpoint.
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available; run this on the GPU machine.')
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc) + ' See README.md for setup.')
    output = args.output or HERE / ('results_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.weights is None:
        from huggingface_hub import hf_hub_download
        print('Downloading/caching the official checkpoint (~1.71 GB).', flush=True)
        args.weights = Path(hf_hub_download(repo_id='numansaeed/fetalclip-model',
                                           filename='FetalCLIP_weights.pt'))
    args.weights = args.weights.expanduser().resolve()
    if not args.weights.is_file():
        raise SystemExit('Weights file does not exist: ' + str(args.weights))
    modes = ['off', 'on'] if args.checkpointing == 'both' else [args.checkpointing]
    results = []
    for batch in args.batch_sizes:
        for mode in modes:
            name = f'batch{batch}_checkpoint_{mode}'
            print('\n=== ' + name + ' ===', flush=True)
            result_file = output / (name + '.json')
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
                   '--weights', str(args.weights), '--config', str(args.config.resolve()),
                   '--batch-sizes', str(batch), '--steps', str(args.steps),
                   '--checkpointing', mode, '--precision', args.precision,
                   '--result-file', str(result_file)]
            with (output / (name + '.log')).open('w') as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            r = json.loads(result_file.read_text()) if result_file.exists() else {
                'status': 'error', 'batch_size': batch, 'checkpointing': mode == 'on',
                'error': 'Worker exited without a report. Check its log (possible host RAM exhaustion).'}
            r['return_code'] = proc.returncode
            results.append(r)
            print(f"{r['status'].upper()}: peak allocated {r.get('peak_allocated_gib', 0):.2f} GiB; "
                  f"peak reserved {r.get('peak_reserved_gib', 0):.2f} GiB", flush=True)
            for warning in r.get('warnings', []):
                print('WARNING: ' + warning, flush=True)
            if r.get('error'):
                print(r['error'], flush=True)
    save(output / 'summary.json', {'synthetic_training_only': True, 'results': results})
    print('\nSend back this entire results folder: ' + str(output), flush=True)
    return 0 if any(r['status'] == 'pass' for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
