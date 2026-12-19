#!/usr/bin/env python3
"""
Colour grading, grain, textures and background tools. No AI model needed.

  python colorgrade.py photo.jpg --look cinematic
  python colorgrade.py photo.jpg --look film --grain 0.5 --texture paper
  python colorgrade.py photo.jpg --look none --bg blur --bg-blur 60
  python colorgrade.py photo.jpg --look none --bg color --bg-color "#ff8800"
  python colorgrade.py photo.jpg --look none --bg remove
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

W = np.array([.2126, .7152, .0722], np.float32)


def _look(**k):
    d = dict(wb=1.0, con=.25, vib=.3, sat=1.0, matte=0.0, tgt=.47, temp=0.0,
             sh=(0, 0, 0), hi=(0, 0, 0), mono=False)
    d.update(k)
    return d


# wb: auto white balance amount, con: S-curve, vib: vibrance, sat: saturation,
# matte: lifted blacks, tgt: target brightness, temp: warm(+)/cool(-),
# sh/hi: shadow/highlight tint (RGB offsets)
LOOKS = {
    "auto": _look(),
    "cinematic": _look(wb=.6, con=.45, vib=.15, sat=.95, matte=.03, tgt=.42, sh=(-12, 3, 12), hi=(14, 5, -12)),
    "warm": _look(wb=.8, sat=1.05, temp=.06, sh=(4, 0, -4), hi=(10, 3, -8)),
    "cool": _look(wb=.8, temp=-.06, sh=(-4, 0, 6), hi=(-6, 0, 10)),
    "vivid": _look(con=.35, vib=.6, sat=1.15),
    "film": _look(wb=.7, con=.2, vib=.1, sat=.88, matte=.05, tgt=.46, sh=(-5, 5, 3), hi=(10, 4, -6)),
    "bw": _look(wb=0, con=.5, tgt=.45, mono=True),
}


def _build_luts(a, L):
    """Look at the image and build one 256-entry curve per colour channel."""
    step = max(1, int((a.shape[0] * a.shape[1] / 3e5) ** .5))
    s = a[::step, ::step].reshape(-1, 3).astype(np.float32)
    Y = s @ W
    mx, mn = s.max(1), s.min(1)
    m = (Y > 25) & (Y < 230) & ((mx - mn) / np.maximum(mx, 1) < .6)
    gain = np.ones(3, np.float32)
    if L["wb"] > 0 and m.sum() > 100:  # gray-world on mid-tones, limited and partial
        avg = s[m].mean(0)
        gain = 1 + (np.clip(avg.mean() / np.maximum(avg, 1), .75, 1.33) - 1) * .75 * L["wb"]
    gain = gain * np.array([1 + L["temp"], 1, 1 - L["temp"]], np.float32)
    gain /= gain @ W
    yb = np.clip((s * gain) @ W, 0, 255)
    lo, hi = np.percentile(yb, [.5, 99.5])
    lo, hi = min(lo, 38), max(hi, 205)  # auto levels, never too aggressive
    ly = np.clip((yb - lo) / (hi - lo), 0, 1)
    mean = float(np.clip(ly.mean(), .02, .98))
    gam = float(np.clip(1 + (np.log(L["tgt"]) / np.log(mean) - 1) * .8, .78, 1.3))  # auto exposure
    sl = float(np.clip((.14 - np.percentile(ly, 10)) * 3.5, 0, .6))  # shadow lift
    x = np.arange(256, dtype=np.float32) / 255
    luts = []
    for c in range(3):
        v = np.clip((x * 255 * gain[c] - lo) / (hi - lo), 0, 1) ** gam
        v = np.clip(v * (1 + sl * (1 - v) ** 2), 0, 1)
        v = v + L["con"] * (v * v * (3 - 2 * v) - v)
        v = L["matte"] + v * (1 - L["matte"])
        luts.append(v * 255)
    return luts


def color_grade(img, look="auto", strength=.8):
    """Return a graded copy of a PIL image. strength 0..1 blends with the original."""
    L = LOOKS[look]
    a = np.asarray(img.convert("RGB"))
    luts = _build_luts(a, L)
    sh, hi = np.array(L["sh"], np.float32), np.array(L["hi"], np.float32)
    out = np.empty_like(a)
    for y in range(0, a.shape[0], 512):  # row chunks keep memory low
        c = a[y:y + 512]
        o = c.astype(np.float32)
        g = np.stack([luts[i][c[..., i]] for i in range(3)], -1)
        Y = g @ W
        mx, mn = g.max(-1), g.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1)
        skin = (g[..., 0] == mx) & (g[..., 1] >= g[..., 2]) & ((g[..., 1] - g[..., 2]) < .83 * (mx - mn))
        sm = L["sat"] * (1 + L["vib"] * (1 - sat) * np.where(skin, .5, 1))
        if L["mono"]:
            g = np.repeat(Y[..., None], 3, -1)
        else:
            g = Y[..., None] + (g - Y[..., None]) * sm[..., None]
            t = (Y / 255)[..., None]
            g = g + (1 - t) ** 2 * sh + t ** 2 * hi
        out[y:y + 512] = np.clip(o + (g - o) * strength + .5, 0, 255).astype(np.uint8)
    return Image.fromarray(out)



# ---------------- grain and textures ----------------
TEXTURES = ["none", "paper", "canvas", "dust", "leak", "vignette"]


def _noise(w, h, cell, seed, gauss=True):
    """Smooth noise field of size w x h, returned as a function that gives rows y0..y1."""
    rng = np.random.default_rng(seed)
    shape = (int(h / cell) + 3, int(w / cell) + 3)
    g = (rng.standard_normal(shape) * .55 if gauss else rng.uniform(-1, 1, shape)).astype(np.float32)
    im = Image.fromarray(g)
    return lambda y0, y1: np.asarray(
        im.resize((w, y1 - y0), Image.BILINEAR, box=(0, y0 / cell, w / cell, y1 / cell)))


def add_texture(img, grain=0.0, grain_size=1.5, texture="none", strength=.5):
    """Film grain (0..1, midtone weighted) and one texture overlay. Sizes scale with the image."""
    if grain <= 0 and texture == "none":
        return img
    alpha = img.getchannel("A") if img.mode == "RGBA" else None
    a = np.asarray(img.convert("RGB"))
    h, w, _ = a.shape
    s = max(w, h) / 1000
    ng = _noise(w, h, max(1, round(grain_size * s)), 7) if grain > 0 else None
    p1 = _noise(w, h, max(1, round(2 * s)), 11) if texture == "paper" else None
    p2 = _noise(w, h, max(2, round(9 * s)), 13, False) if texture == "paper" else None
    k2 = 2 * np.pi / max(3, 6 * s)
    xs = np.arange(w, dtype=np.float32)
    out = np.empty_like(a)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        c = a[y0:y1].astype(np.float32)
        v = np.zeros((y1 - y0, w), np.float32)
        m = np.ones_like(v)
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        if ng:
            t = (c @ W) / 255
            v += ng(y0, y1) * grain * 38 * (.35 + 2.6 * t * (1 - t))
        if texture == "paper":
            v += (.6 * p1(y0, y1) + .5 * p2(y0, y1)) * strength * 30
        elif texture == "canvas":
            v += (np.sin(xs * k2)[None] * np.sin(ys * k2) * .7 + np.sin((xs[None] + ys) * k2 * .5) * .3) * strength * 26
        elif texture == "vignette":
            dx, dy = (xs / w - .5) * 2, (ys / h - .5) * 2
            m = 1 - strength * .75 * ((dx ** 2 + dy ** 2) / 2) ** 1.25
        elif texture == "leak":
            q = np.maximum(0, 1 - np.sqrt((1 - xs / w)[None] ** 2 + (ys / h) ** 2) / 1.05)
            c = c + (255 - c) * (q * q * strength * .9)[..., None] * np.array([1, .43, .2], np.float32)
        out[y0:y1] = np.clip((c + v[..., None]) * m[..., None] + .5, 0, 255).astype(np.uint8)
    if texture == "dust":
        rng = np.random.default_rng(5)
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        for _ in range(int(w * h / 4e4 * strength * .6)):
            cx, cy, r = rng.random() * w, rng.random() * h, (.7 + rng.random() * 1.8) * s
            lt = 235 if rng.random() < .6 else 15
            dr.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(lt, lt, lt, int(255 * (.4 + rng.random() * .5))))
        for _ in range(int(w / 500 * strength * 2)):
            x0, y0, ln, sl = rng.random() * w, rng.random() * h, h * (.1 + rng.random() * .35), (rng.random() - .5) * .08
            dr.line((x0, y0, x0 + ln * sl, y0 + ln), fill=(240, 240, 240, int(255 * (.25 + rng.random() * .3))),
                    width=max(1, round(s * .7)))
        ov = ov.filter(ImageFilter.GaussianBlur(.4 * s))
        out = np.asarray(Image.alpha_composite(Image.fromarray(out).convert("RGBA"), ov).convert("RGB"))
    res = Image.fromarray(out)
    if alpha is not None:
        res.putalpha(alpha)
    return res


# ---------------- background: blur / colour / remove ----------------
def bg_mask(img, tol=45, soft=3):
    """Subject mask (1 = keep) from the colours along the image border. Works best on plain backgrounds."""
    from scipy import ndimage as ndi
    im = img.convert("RGB")
    k = min(1, 600 / max(im.size))
    if k < 1:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    s = ndi.uniform_filter(np.asarray(im, np.float32), size=(3, 3, 1))
    b = np.concatenate([s[0], s[-1], s[:, 0], s[:, -1]])
    C = b[[0, len(b) // 2, len(b) // 4]].copy()
    for _ in range(8):  # tiny k-means on the border colours
        lab = ((b[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for i in range(3):
            if (lab == i).any():
                C[i] = b[lab == i].mean(0)
    keep = [C[i] for i in range(3) if (lab == i).sum() >= .08 * len(b)] or [C[0]]
    cand = np.zeros(s.shape[:2], bool)
    for col in keep:
        cand |= ((s - col) ** 2).sum(-1) < tol * tol
    lbl, _ = ndi.label(cand)  # background = similar colour AND connected to the border
    ids = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    m = (~np.isin(lbl, ids[ids > 0])).astype(np.float32)
    return ndi.gaussian_filter(m, soft) if soft > 0 else m


def change_background(img, mode, mask, color=(255, 255, 255), blur=50):
    """mode: blur, color or remove (transparent). mask comes from bg_mask()."""
    img = img.convert("RGB")
    w, h = img.size
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    if mode == "remove":
        out = img.convert("RGBA")
        out.putalpha(m)
        return out
    if mode == "blur":
        bg = img.filter(ImageFilter.GaussianBlur(max(1, blur / 100 * .04 * max(w, h))))
    else:
        bg = Image.new("RGB", (w, h), tuple(color))
    return Image.composite(img, bg, m)


# ---------------- shared command line options ----------------
def parse_color(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def add_effect_args(ap):
    ap.add_argument("--grain", type=float, default=0.0, help="film grain, 0 to 1")
    ap.add_argument("--grain-size", type=float, default=1.5, help="grain size, 1 to 4")
    ap.add_argument("--texture", choices=TEXTURES, default="none", help="texture overlay")
    ap.add_argument("--texture-strength", type=float, default=.5, help="0 to 1")
    ap.add_argument("--bg", choices=["none", "blur", "color", "remove"], default="none", help="background mode")
    ap.add_argument("--bg-color", default="#ffffff", help="background colour for --bg color, e.g. #ff8800")
    ap.add_argument("--bg-blur", type=float, default=50, help="blur amount 0 to 100")
    ap.add_argument("--bg-tolerance", type=float, default=45, help="background detection tolerance (10 to 120)")
    ap.add_argument("--bg-soft", type=float, default=3, help="edge softness")


def make_mask(img, args):
    return bg_mask(img, args.bg_tolerance, args.bg_soft) if args.bg != "none" else None


def finish(img, mask, args):
    """Background change first, then grain and texture last."""
    if mask is not None:
        img = change_background(img, args.bg, mask, parse_color(args.bg_color), args.bg_blur)
    return add_texture(img, args.grain, args.grain_size, args.texture, args.texture_strength)


def main():
    ap = argparse.ArgumentParser(description="Colour grading, grain, textures and background tools")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--look", choices=["none"] + list(LOOKS), default="auto")
    ap.add_argument("--strength", type=float, default=.8, help="grade strength 0 to 1 (default 0.8)")
    ap.add_argument("--out", default="graded")
    ap.add_argument("--format", choices=["png", "jpg"], default="png")
    add_effect_args(ap)
    args = ap.parse_args()
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    files = []
    for p in map(Path, args.inputs):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in exts) if p.is_dir() else [p]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = ImageOps.exif_transpose(Image.open(f))
        alpha = img.getchannel("A") if img.mode in ("RGBA", "LA", "PA") else None
        res = img.convert("RGB")
        if args.look != "none":
            res = color_grade(res, args.look, args.strength)
        res = finish(res, make_mask(res, args), args)
        if alpha is not None:
            res = res.convert("RGBA")
            res.putalpha(ImageChops.multiply(res.getchannel("A"), alpha))
        ext = ".png" if res.mode == "RGBA" or args.format == "png" else ".jpg"
        dest = out / f"{f.stem}_{args.look}{ext}"
        res.save(dest, quality=98, subsampling=0) if ext == ".jpg" else res.save(dest)
        print(f"saved: {dest}")


if __name__ == "__main__":
    main()
