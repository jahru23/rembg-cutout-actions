import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rembg

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def crop_pad(rgba: Image.Image, pad: int = 16, max_dim: int = 960) -> Image.Image:
    arr = np.array(rgba)
    ys, xs = np.where(arr[:, :, 3] > 12)
    if len(xs) == 0:
        raise ValueError("Empty alpha mask!")
    crop = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    if max_dim > 0 and max(crop.width, crop.height) > max_dim:
        scale = max_dim / max(crop.width, crop.height)
        crop = crop.resize(
            (max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    out = Image.new("RGBA", (crop.width + pad * 2, crop.height + pad * 2), (0, 0, 0, 0))
    out.paste(crop, (pad, pad), crop)
    return out


def alpha_stats(rgba: Image.Image):
    a = np.array(rgba.convert("RGBA"))[:, :, 3]
    fg = a > 12
    mid = (a >= 30) & (a <= 220)
    return round(float(mid.sum()) / max(1, int(fg.sum())) * 100.0, 2), int(np.median(a[fg]))


def make_checkerboard(w: int, h: int, sq: int = 22, c1=(24, 27, 34), c2=(38, 42, 52)) -> Image.Image:
    yy = np.arange(h)[:, None] // sq
    xx = np.arange(w)[None, :] // sq
    mask = ((xx + yy) % 2) == 0
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[mask] = c1
    arr[~mask] = c2
    return Image.fromarray(arr, mode="RGB")


def load_font(size: int = 15):
    for c in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def build_qa_preview(results, out_path: Path, model: str, peak_rss_mb: float):
    cols = min(3, max(1, len(results)))
    rows = (len(results) + cols - 1) // cols
    tile_w = 992 if len(results) == 1 else 460
    tile_h = 440
    title_h = 40
    pad = 16
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + title_h) + (rows + 1) * pad), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    font = load_font(15)

    for idx, r in enumerate(results):
        row, col = divmod(idx, cols)
        x = pad + col * (tile_w + pad)
        y = pad + row * (tile_h + title_h + pad)
        draw.rectangle([x, y, x + tile_w, y + title_h], fill=(28, 32, 42))
        label = (
            f"{r['file']}  |  {model}  |  infer={r['infer_seconds']}s  |  "
            f"peak={peak_rss_mb:.0f} MB  |  mid_alpha={r['mid_alpha_pct']}%  med_fg={r['med_fg']}"
        )
        draw.text((x + 12, y + 11), label[:110], fill=(235, 240, 248), font=font)
        checker = make_checkerboard(tile_w, tile_h, sq=22)
        with Image.open(r["output_path"]) as im:
            rgba = im.convert("RGBA")
            scale = min((tile_w - 24) / rgba.width, (tile_h - 24) / rgba.height)
            nw = max(1, int(round(rgba.width * scale)))
            nh = max(1, int(round(rgba.height * scale)))
            thumb = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
            checker.paste(thumb, ((tile_w - nw) // 2, (tile_h - nh) // 2), thumb)
        sheet.paste(checker, (x, y + title_h))
        draw.rectangle([x, y, x + tile_w, y + title_h + tile_h], outline=(62, 70, 88), width=1)

    sheet.save(out_path, "JPEG", quality=93)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="input")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model", default="birefnet-general")
    ap.add_argument("--decontaminate", default="true")
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--max-dim", type=int, default=960)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decontam = parse_bool(args.decontaminate)

    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {in_dir}")

    t0 = time.time()
    print(f"Loading model '{args.model}' (decontaminate={decontam})...", flush=True)
    session = rembg.new_session(args.model)
    load_seconds = round(time.time() - t0, 2)
    print(f"Loaded in {load_seconds}s", flush=True)

    results = []
    for idx, src in enumerate(files, 1):
        ts = time.time()
        with Image.open(src) as im:
            im_rgb = im.convert("RGB")
            raw_rgba = rembg.remove(im_rgb, session=session, decontaminate=decontam)
        infer_seconds = round(time.time() - ts, 2)
        if not isinstance(raw_rgba, Image.Image):
            raw_rgba = Image.fromarray(raw_rgba)
        out_im = crop_pad(raw_rgba.convert("RGBA"), pad=args.pad, max_dim=args.max_dim)
        dst = out_dir / f"{src.stem}.png"
        out_im.save(dst, "PNG")
        mid_pct, med_fg = alpha_stats(out_im)
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        print(
            f"[{idx}/{len(files)}] {dst.name}: size={out_im.size}, infer={infer_seconds}s, "
            f"mid_alpha={mid_pct}%, med_fg={med_fg}, peak_rss={peak_rss_mb} MB",
            flush=True,
        )
        results.append(
            {
                "file": dst.name,
                "output_path": str(dst),
                "size": list(out_im.size),
                "infer_seconds": infer_seconds,
                "mid_alpha_pct": mid_pct,
                "med_fg": med_fg,
                "peak_rss_mb": peak_rss_mb,
            }
        )
        del raw_rgba, out_im
        gc.collect()

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    metrics = {
        "model": args.model,
        "decontaminate": decontam,
        "load_seconds": load_seconds,
        "peak_rss_mb": peak_rss_mb,
        "images": [{k: v for k, v in r.items() if k != "output_path"} for r in results],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    build_qa_preview(results, out_dir / "qa_preview.jpg", args.model, peak_rss_mb)
    print(f"Metrics saved: {out_dir / 'metrics.json'}", flush=True)
    print(f"QA preview saved: {out_dir / 'qa_preview.jpg'}", flush=True)


if __name__ == "__main__":
    main()
