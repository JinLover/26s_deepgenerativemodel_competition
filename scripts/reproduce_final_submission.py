#!/usr/bin/env python3
"""Reproduce the final 1,000-image DGM face-challenge submission.

Exact reproduction path:
  1. Generate the full source pool seeds 0..9999 with batch=16, trunc=1.0,
     noise_mode=const, and STYLEGAN_FORCE_REF_OPS=1.
  2. Apply seeds/selection.json to remap the chosen source files to
     submission root names img_0000.png .. img_0999.png.
  3. Write submission.zip and a verification manifest.

This intentionally regenerates the full 10k pool because StyleGAN fp16 output
can be bitwise-sensitive to batch/chunk composition. The submitted ZIP was made
from a full 0..9999 single-GPU pool generated in batch chunks of 16.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def setup_determinism() -> None:
    os.environ.setdefault('STYLEGAN_FORCE_REF_OPS', '1')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def load_generator(package_root: Path, network: Path, device: torch.device):
    sys.path.insert(0, str(package_root / 'code' / 'stylegan3'))
    import legacy  # noqa: PLC0415

    with network.open('rb') as f:
        return legacy.load_network_pkl(f)['G_ema'].to(device).eval()


def generate_pool(package_root: Path, network: Path, outdir: Path, batch: int) -> dict:
    setup_determinism()
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    G = load_generator(package_root, network, device)
    label = torch.zeros([1, G.c_dim], device=device)
    records = []
    seeds = list(range(10000))
    with torch.no_grad():
        for i in range(0, len(seeds), batch):
            chunk = seeds[i:i + batch]
            z_np = np.stack([np.random.RandomState(seed).randn(G.z_dim) for seed in chunk]).astype(np.float32)
            z = torch.from_numpy(z_np).to(device)
            c = label.repeat(len(chunk), 1)
            imgs = G(z, c, truncation_psi=1.0, noise_mode='const')
            imgs = (imgs.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
            for seed, arr in zip(chunk, imgs):
                path = outdir / f'img_{seed:04d}.png'
                Image.fromarray(arr, 'RGB').save(path)
                records.append({'seed': seed, 'file': path.name, 'sha256': sha256_file(path)})
            print(json.dumps({'event': 'progress', 'done': i + len(chunk), 'total': len(seeds)}), flush=True)
    manifest = {
        'network': str(network.resolve()),
        'network_sha256': sha256_file(network),
        'outdir': str(outdir.resolve()),
        'visible_cuda_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        'seed_start': 0,
        'seed_end': 9999,
        'count': 10000,
        'batch': batch,
        'truncation_psi': 1.0,
        'noise_mode': 'const',
        'stylegan_force_ref_ops': os.environ.get('STYLEGAN_FORCE_REF_OPS'),
        'records': records,
    }
    (outdir.parent / 'pool_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def write_submission_zip(pool_dir: Path, selection_json: Path, zip_path: Path) -> dict:
    selection = json.loads(selection_json.read_text(encoding='utf-8'))
    records = selection['records']
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    out_records = []
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as z:
        for rec in records:
            src = pool_dir / f"img_{rec['source_seed']:04d}.png"
            arc = rec['submission_file']
            data = src.read_bytes()
            got = hashlib.sha256(data).hexdigest()
            expected = rec.get('source_sha256')
            if expected and got != expected:
                raise RuntimeError(f"hash mismatch for source seed {rec['source_seed']}: {got} != {expected}")
            z.writestr(arc, data)
            out_records.append({'submission_file': arc, 'source_seed': rec['source_seed'], 'sha256': got})
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = z.testzip()
    expected_names = [f'img_{i:04d}.png' for i in range(1000)]
    if names != expected_names:
        raise RuntimeError('zip entry names/order mismatch')
    if bad is not None:
        raise RuntimeError(f'zip corrupt entry: {bad}')
    result = {
        'zip': str(zip_path),
        'zip_bytes': zip_path.stat().st_size,
        'zip_sha256': sha256_file(zip_path),
        'image_count': len(names),
        'records': out_records,
    }
    (zip_path.parent / 'reproduced_submission_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--package-root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--network', default='weights/network-snapshot-000500.pkl')
    ap.add_argument('--selection', default='seeds/selection.json')
    ap.add_argument('--workdir', default='reproduce_work')
    ap.add_argument('--zip-out', default='reproduced_submission/submission.zip')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--skip-generate-if-complete', action='store_true')
    args = ap.parse_args()

    package_root = Path(args.package_root).resolve()
    network = (package_root / args.network).resolve()
    selection = (package_root / args.selection).resolve()
    workdir = (package_root / args.workdir).resolve()
    pool_dir = workdir / 'generated_0_9999'
    zip_out = (package_root / args.zip_out).resolve()

    existing = len(list(pool_dir.glob('img_*.png')))
    if args.skip_generate_if_complete and existing == 10000:
        print(json.dumps({'event': 'skip_generate', 'existing': existing}), flush=True)
    else:
        generate_pool(package_root, network, pool_dir, args.batch)
    result = write_submission_zip(pool_dir, selection, zip_out)
    print(json.dumps({'event': 'complete', **result}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
