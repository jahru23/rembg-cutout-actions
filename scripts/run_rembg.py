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


def align_actor(rgba: Image.Image, canvas_w: int = 720, canvas_h: int = 960, foot_y: int = 945, fit_frac: float = 0.92) -> Image.Image:
    arr = np.array(rgba)
    ys, xs = np.where(arr[:, :, 3] > 12)
    if len(xs) == 0:
        raise ValueError("Empty alpha mask for actor!")
    crop = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    scale = min((canvas_w * fit_frac) / crop.width, (canvas_h * fit_frac) / crop.height)
    nw = max(1, int(round(crop.width * scale)))
    nh = max(1, int(round(crop.height * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    canvas.paste(resized, ((canvas_w - nw) // 2, foot_y - nh), resized)
    return canvas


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
    fg = a >= 16
    mid = (a >= 16) & (a <= 239)
    return round(float(mid.sum()) / max(1, int(fg.sum())) * 100.0, 2), int(np.median(a[fg]))


def make_checkerboard(w: int, h: int, sq: int = 20, c1=(24, 27, 34), c2=(38, 42, 52)) -> Image.Image:
    yy = np.arange(h)[:, None] // sq
    xx = np.arange(w)[None, :] // sq
    mask = ((xx + yy) % 2) == 0
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[mask] = c1
    arr[~mask] = c2
    return Image.fromarray(arr, mode="RGB")


def load_font(size: int = 14):
    for c in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def build_qa_sheet(items, out_path: Path, cols: int, tile_w: int = 360, tile_h: int = 400, title_h: int = 34):
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    pad = 12
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + title_h) + (rows + 1) * pad), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    font = load_font(13)

    for idx, r in enumerate(items):
        row, col = divmod(idx, cols)
        x = pad + col * (tile_w + pad)
        y = pad + row * (tile_h + title_h + pad)
        draw.rectangle([x, y, x + tile_w, y + title_h], fill=(28, 32, 42))
        label = f"{Path(r['rel_path']).stem[:24]} ({r['infer_seconds']}s | m={r['mid_alpha_pct']}%)"
        draw.text((x + 8, y + 9), label, fill=(235, 240, 248), font=font)
        checker = make_checkerboard(tile_w, tile_h, sq=20)
        with Image.open(r["output_path"]) as im:
            rgba = im.convert("RGBA")
            scale = min((tile_w - 20) / rgba.width, (tile_h - 20) / rgba.height)
            nw = max(1, int(round(rgba.width * scale)))
            nh = max(1, int(round(rgba.height * scale)))
            thumb = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
            checker.paste(thumb, ((tile_w - nw) // 2, (tile_h - nh) // 2), thumb)
        sheet.paste(checker, (x, y + title_h))
        draw.rectangle([x, y, x + tile_w, y + title_h + tile_h], outline=(62, 70, 88), width=1)

    sheet.save(out_path, "JPEG", quality=92)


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

    files = sorted(
        p for p in in_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS
    )
    if not files:
        raise SystemExit(f"No images found in {in_dir}")

    t0 = time.time()
    print(f"Found {len(files)} images. Loading model '{args.model}' (decontaminate={decontam})...", flush=True)
    session = rembg.new_session(args.model)
    load_seconds = round(time.time() - t0, 2)
    print(f"Loaded in {load_seconds}s", flush=True)

    results = []
    for idx, src in enumerate(files, 1):
        rel = src.relative_to(in_dir)
        top_folder = rel.parts[0].lower() if len(rel.parts) > 1 else "props"
        is_actor = top_folder in {"host", "actors"}

        ts = time.time()
        with Image.open(src) as im:
            im_rgb = im.convert("RGB")
            raw_rgba = rembg.remove(im_rgb, session=session, decontaminate=decontam)
        infer_seconds = round(time.time() - ts, 2)
        if not isinstance(raw_rgba, Image.Image):
            raw_rgba = Image.fromarray(raw_rgba)
        raw_rgba = raw_rgba.convert("RGBA")

        if is_actor:
            if (raw_rgba.height / max(1, raw_rgba.width)) > 1.45:
                out_im = align_actor(raw_rgba, canvas_w=760, canvas_h=1350, foot_y=1295, fit_frac=0.92)
            else:
                out_im = align_actor(raw_rgba, canvas_w=720, canvas_h=960, foot_y=945, fit_frac=0.92)
        else:
            out_im = crop_pad(raw_rgba, pad=args.pad, max_dim=args.max_dim)

        dst_rel = rel.with_suffix(".png")
        dst = out_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(dst, "PNG")

        mid_pct, med_fg = alpha_stats(out_im)
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        print(
            f"[{idx}/{len(files)}] {dst_rel}: kind={'actor' if is_actor else 'prop'}, size={out_im.size}, "
            f"infer={infer_seconds}s, mid_alpha={mid_pct}%, med_fg={med_fg}, peak_rss={peak_rss_mb} MB",
            flush=True,
        )
        results.append(
            {
                "file": dst.name,
                "rel_path": str(dst_rel),
                "kind": "actor" if is_actor else "prop",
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
        "total_images": len(results),
        "peak_rss_mb": peak_rss_mb,
        "images": [{k: v for k, v in r.items() if k != "output_path"} for r in results],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    actors_r = [r for r in results if r["kind"] == "actor"]
    props_r = [r for r in results if r["kind"] == "prop"]
    if actors_r:
        build_qa_sheet(actors_r, out_dir / "qa_actors.jpg", cols=5, tile_w=360, tile_h=480)
    if props_r:
        build_qa_sheet(props_r, out_dir / "qa_props.jpg", cols=4, tile_w=380, tile_h=380)
    print(f"Done. Metrics saved: {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
