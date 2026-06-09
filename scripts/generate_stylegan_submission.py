#!/usr/bin/env python3
import argparse, os, sys, json, hashlib
from pathlib import Path
import numpy as np
import torch
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STYLEGAN_ROOT = PACKAGE_ROOT / "code" / "stylegan3"
if not STYLEGAN_ROOT.exists():
    STYLEGAN_ROOT = PACKAGE_ROOT / "third_party" / "stylegan3"
sys.path.insert(0, str(STYLEGAN_ROOT))
import legacy  # noqa: E402

def parse_range(s):
    if "-" in s:
        a,b = s.split("-",1)
        return list(range(int(a), int(b)+1))
    return [int(x) for x in s.split(",") if x.strip()]

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--trunc", type=float, default=1.0)
    ap.add_argument("--noise-mode", default="const")
    ap.add_argument("--manifest", required=True)
    args=ap.parse_args()

    outdir=Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    seeds=parse_range(args.seeds)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(json.dumps({"event":"start","visible":visible,"device":str(device),"cuda_count":torch.cuda.device_count(),"seeds":[seeds[0],seeds[-1]],"count":len(seeds)}, ensure_ascii=False), flush=True)

    with open(args.network, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(device).eval()
    label = torch.zeros([1, G.c_dim], device=device)
    records=[]
    with torch.no_grad():
        for i in range(0, len(seeds), args.batch):
            chunk=seeds[i:i+args.batch]
            z_np=np.stack([np.random.RandomState(seed).randn(G.z_dim) for seed in chunk]).astype(np.float32)
            z=torch.from_numpy(z_np).to(device)
            c=label.repeat(len(chunk), 1)
            imgs=G(z, c, truncation_psi=args.trunc, noise_mode=args.noise_mode)
            imgs=(imgs.permute(0,2,3,1) * 127.5 + 128).clamp(0,255).to(torch.uint8).cpu().numpy()
            for seed, arr in zip(chunk, imgs):
                path=outdir / f"img_{seed:04d}.png"
                Image.fromarray(arr, "RGB").save(path)
                records.append({"seed": seed, "file": path.name, "sha256": sha256_file(path)})
            print(json.dumps({"event":"progress","visible":visible,"done":i+len(chunk),"total":len(seeds)}, ensure_ascii=False), flush=True)
    manifest={
        "network": str(Path(args.network).resolve()),
        "network_sha256": sha256_file(args.network),
        "outdir": str(outdir.resolve()),
        "visible_cuda_devices": visible,
        "seed_start": seeds[0],
        "seed_end": seeds[-1],
        "count": len(seeds),
        "batch": args.batch,
        "truncation_psi": args.trunc,
        "noise_mode": args.noise_mode,
        "stylegan_force_ref_ops": os.environ.get("STYLEGAN_FORCE_REF_OPS"),
        "records": records,
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"event":"complete","manifest":args.manifest,"count":len(records)}, ensure_ascii=False), flush=True)
if __name__ == "__main__":
    main()
