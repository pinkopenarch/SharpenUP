#!/usr/bin/env python3
"""
Peak Enhance: local AI image upscaler (Real-ESRGAN family).

Examples:
  python enhance.py photo.jpg
  python enhance.py photo.jpg --scale 4 --model photo
  python enhance.py art.png --model anime --scale 2
  python enhance.py ./my_folder --scale 4 --natural 0.15
  python enhance.py photo.jpg --scale 2 --grade film --grain 0.4 --texture paper --bg blur
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageOps
from spandrel import ModelLoader

from colorgrade import LOOKS, add_effect_args, color_grade, finish, make_mask

GH = "https://github.com/xinntao/Real-ESRGAN/releases/download"
MODELS = {
    # name: (url, file, description)
    "photo": (f"{GH}/v0.1.0/RealESRGAN_x4plus.pth", "RealESRGAN_x4plus.pth",
              "Best for real photos (highest quality, slower)"),
    "anime": (f"{GH}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", "RealESRGAN_x4plus_anime_6B.pth",
              "Best for anime, drawings, illustrations"),
    "fast": (f"{GH}/v0.2.5.0/realesr-general-x4v3.pth", "realesr-general-x4v3.pth",
             "Small and fast, good general purpose and for noisy images"),
    "x2": (f"{GH}/v0.2.1/RealESRGAN_x2plus.pth", "RealESRGAN_x2plus.pth",
           "Native 2x photo model, gentle and natural"),
}
CACHE = Path.home() / ".cache" / "peak_enhance"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")

    def hook(blocks, bsize, total):
        if total > 0:
            pct = min(100, blocks * bsize * 100 // total)
            print(f"\r  downloading model... {pct}%", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(dest)
    print()


def load_model(name, device, fp32):
    url, fname, _ = MODELS[name]
    path = CACHE / fname
    if not path.exists():
        print(f"Model '{name}' not found locally.")
        download(url, path)
    model = ModelLoader().load_from_file(path).eval()
    use_half = device.type == "cuda" and not fp32 and model.supports_half
    model = model.half() if use_half else model
    model = model.to(device)
    return model, (torch.float16 if use_half else torch.float32)


@torch.inference_mode()
def run_pass(model, arr, device, dtype, tile, pad):
    """Upscale a uint8 HxWx3 array by the model's native scale, tile by tile."""
    s = model.scale
    h, w, _ = arr.shape
    core = max(64, tile - 2 * pad)
    out = np.zeros((h * s, w * s, 3), dtype=np.uint8)
    ny, nx = -(-h // core), -(-w // core)
    done = 0
    for y in range(0, h, core):
        for x in range(0, w, core):
            y0, y1 = max(y - pad, 0), min(y + core + pad, h)
            x0, x1 = max(x - pad, 0), min(x + core + pad, w)
            t = torch.from_numpy(arr[y0:y1, x0:x1]).permute(2, 0, 1)[None]
            t = (t.float() / 255.0).to(device=device, dtype=dtype)
            r = model(t)
            hh, ww = min(y + core, h) - y, min(x + core, w) - x
            oy, ox = (y - y0) * s, (x - x0) * s
            r = r[:, :, oy:oy + hh * s, ox:ox + ww * s]
            r = (r.float().clamp(0, 1) * 255.0).round().byte()[0].permute(1, 2, 0).cpu().numpy()
            out[y * s:(y + hh) * s, x * s:(x + ww) * s] = r
            done += 1
            print(f"\r  tile {done}/{nx * ny}", end="", flush=True)
    print()
    return out


def enhance_array(model, arr, device, dtype, tile, pad, target_scale):
    """Run as many passes as needed to reach target_scale, retrying with smaller tiles on OOM."""
    h, w, _ = arr.shape
    cur, factor = arr, 1.0
    while factor < target_scale - 1e-6:
        t = tile
        while True:
            try:
                cur = run_pass(model, cur, device, dtype, t, pad)
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower() or t <= 128:
                    raise
                t //= 2
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"\n  out of memory, retrying with tile {t}")
        factor *= model.scale
    return cur


def process(path, outdir, model, device, dtype, args):
    img = ImageOps.exif_transpose(Image.open(path))
    alpha = img.getchannel("A") if img.mode in ("RGBA", "LA", "PA") else None
    rgb = img.convert("RGB")
    if args.grade != "none":
        rgb = color_grade(rgb, args.grade, args.grade_strength)
    bgmask = make_mask(rgb, args)
    w, h = rgb.size
    tw, th = round(w * args.scale), round(h * args.scale)
    print(f"{path.name}: {w}x{h} -> {tw}x{th}")

    arr = np.asarray(rgb)
    sr = arr if args.scale <= 1 else enhance_array(model, arr, device, dtype, args.tile, args.overlap, args.scale)
    result = Image.fromarray(sr)
    if result.size != (tw, th):
        result = result.resize((tw, th), Image.LANCZOS)

    if args.natural > 0:  # blend a little classical resize back in to avoid a plastic look
        classic = rgb.resize((tw, th), Image.LANCZOS)
        result = Image.blend(result, classic, args.natural)

    result = finish(result, bgmask, args)  # background first, grain and texture last
    if alpha is not None:
        result = result.convert("RGBA")
        result.putalpha(ImageChops.multiply(result.getchannel("A"), alpha.resize((tw, th), Image.LANCZOS)))

    ext = ".png" if result.mode == "RGBA" or args.format == "png" else ".jpg"
    dest = outdir / f"{path.stem}_x{args.scale:g}{'' if args.grade == 'none' else '_' + args.grade}{ext}"
    if ext == ".jpg":
        result.save(dest, quality=98, subsampling=0)
    else:
        result.save(dest, optimize=False)
    print(f"  saved: {dest}")


def collect(inputs):
    files = []
    for p in map(Path, inputs):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            files.append(p)
        else:
            print(f"skipping {p} (not an image)")
    return files


def main():
    ap = argparse.ArgumentParser(description="Local AI image upscaler (Real-ESRGAN)")
    ap.add_argument("inputs", nargs="*", help="image files or folders")
    ap.add_argument("--model", choices=MODELS, default="photo")
    ap.add_argument("--scale", type=float, default=4.0, help="output scale, e.g. 2, 3, 4, 8 (default 4). 1 = colour grade only")
    ap.add_argument("--natural", type=float, default=0.0,
                    help="0 to 0.5: blend in plain resize for a more natural look (try 0.15)")
    ap.add_argument("--tile", type=int, default=0, help="tile size (0 = auto). Lower it if memory runs out")
    ap.add_argument("--overlap", type=int, default=24, help="tile padding in pixels")
    ap.add_argument("--grade", choices=["none"] + list(LOOKS), default="none",
                    help="auto colour grade: auto, cinematic, warm, cool, vivid, film, bw")
    ap.add_argument("--grade-strength", type=float, default=0.8, help="0 to 1 (default 0.8)")
    add_effect_args(ap)
    ap.add_argument("--format", choices=["png", "jpg"], default="png")
    ap.add_argument("--out", default="enhanced", help="output folder")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--fp32", action="store_true", help="disable half precision on GPU")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        for k, (_, _, d) in MODELS.items():
            print(f"{k:6} {d}")
        return
    if not args.inputs:
        ap.error("give at least one image or folder")
    if not 0 <= args.natural <= 0.5:
        ap.error("--natural must be between 0 and 0.5")

    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if args.tile == 0:
        args.tile = 512 if device.type == "cuda" else 256
    print(f"Device: {device}  |  model: {args.model}")
    if device.type == "cpu":
        print("No GPU found. CPU works but is slow; large images can take many minutes.")

    files = collect(args.inputs)
    if not files:
        sys.exit("No images found.")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    model, dtype = load_model(args.model, device, args.fp32) if args.scale > 1 else (None, None)
    for f in files:
        try:
            process(f, outdir, model, device, dtype, args)
        except Exception as e:  # keep going on batch jobs
            print(f"  failed on {f.name}: {e}")


if __name__ == "__main__":
    main()
