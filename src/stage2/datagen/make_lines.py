r"""make_lines.py: stage 2, step S2: equation images as fixed-height lines for the sequential model.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE step S2 (~2 min on CPU); also a helper: normalize_line, load_lines (reader of its output)
READS     fonts/, data/meta.json, data/equations/{val,test}.jsonl + images (make_equations.py)
WRITES    data/lines/{train,val,test}.npz, data/lines/summary.json
USED BY   models/crnn.py (LINE_H), training/train_crnn.py
RUN       python src/stage2/datagen/make_lines.py [--n-train 20000 --seed 360 --workers 8]
------------------------------------------------------------------------------

The sequential model (CRNN) reads a whole equation and outputs its token sequence; it needs
no symbol boxes, only (image, labels) pairs, and far more of them than the 2,000 training
equations of make_equations.py. So:

  train  --n-train NEW equations from the same grammar and renderer (make_equations.Grammar,
         render_equation; training fonts only; own seed), drawn at twice the font size and
         augmented as whole lines with the stage-1 augmentation functions (augment.py):
         stroke weight, slant, a small rotation, pen-line redraw / binarize, blur, noise;
         P_CLEAN of them are left clean.
  val    the SAME 500 / 500 equations the baseline is scored on (data/equations/), clean,
  test   so the two stage-2 methods are compared on identical images.

Line normalization (normalize_line, used for every split): crop to the ink box, resize to an
ink height of INK_H px keeping the aspect ratio (area filter when shrinking), centre in a
LINE_H-px-tall canvas with MARGIN_X px left and right. Augmented lines vary the ink height
(INK_H_AUG) and shift it vertically (up to MAX_DY px).

Files (variable widths, so the lines are stored side by side):
  X       (LINE_H, total width) uint8, ink = 255; line i is X[:, offset_i : offset_i + width_i]
  width   (N,) int32
  y       (total length,) int16, the class ids of all lines one after another
  length  (N,) int16
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

from augment import (BLUR_R, NOISE_SD, P_BINARIZE, P_BLUR, P_NOISE, P_PEN, P_SLANT, pen, slant,
                     stroke)
from make_equations import (BY_LABEL, FONT_PX, Grammar, class_ids, eq_root, load_ink, load_rows, render_equation,
                            split_fonts)

LINE_H = 48                  # line image height (px)
INK_H = 40                   # ink height of a clean line
INK_H_AUG = (32, 44)         # ink height range of augmented lines
MAX_DY = 3                   # vertical shift of augmented lines (px)
MARGIN_X = 4                 # empty columns left and right
SCALE = 2                    # training lines are drawn at SCALE x FONT_PX, then shrunk
ROT_LINE = 1.5               # rotation uniform in [-1.5, 1.5] degrees
P_CLEAN = 0.2                # share of training lines without augmentation
CHUNK = 500                  # equations per worker task


def normalize_line(ink, ink_h=INK_H, dy=0):
    """uint8 ink = 255 (any size) -> (LINE_H, W) uint8: crop to ink, resize to ink height
    ink_h (aspect kept), centre vertically (+ dy) with MARGIN_X empty columns each side."""
    im = Image.fromarray(np.asarray(ink, np.uint8))
    bb = im.getbbox()
    if bb is None:
        return np.zeros((LINE_H, 2 * MARGIN_X), np.uint8)
    c = im.crop(bb)
    w, h = c.size
    W = max(1, round(w * ink_h / h))
    c = c.resize((W, ink_h), Image.Resampling.BOX if ink_h < h else Image.Resampling.BILINEAR)
    out = Image.new("L", (W + 2 * MARGIN_X, LINE_H), 0)
    out.paste(c, (MARGIN_X, (LINE_H - ink_h) // 2 + dy))
    return np.asarray(out, np.uint8)


def augment_line(img, rng):
    """Rendered line ('L', ink = 255, drawn at SCALE x the font size) -> augmented (LINE_H, W)
    uint8. Same steps and probabilities as the stage-1 symbols (augment.py) where they make
    sense for a whole line; no elastic warp (its grid is sized for one glyph)."""
    im = stroke(img, rng)
    if rng.random() < P_SLANT:
        im = slant(im, rng)
    im = im.rotate(rng.uniform(-ROT_LINE, ROT_LINE), resample=Image.Resampling.BICUBIC, expand=True,
                   fillcolor=0)
    ink_h = int(rng.integers(INK_H_AUG[0], INK_H_AUG[1] + 1))
    lim = min(MAX_DY, (LINE_H - ink_h) // 2)
    im = Image.fromarray(normalize_line(np.asarray(im), ink_h, int(rng.integers(-lim, lim + 1))))
    u = rng.random()
    if u < P_PEN:
        im = pen(im, rng)
    elif u < P_PEN + P_BINARIZE:
        im = im.point(lambda v: 255 if v >= 128 else 0)
    if rng.random() < P_BLUR:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(*BLUR_R)))
    x = np.asarray(im, dtype=np.float32)
    if rng.random() < P_NOISE:
        x = x + rng.normal(0, 255 * rng.uniform(*NOISE_SD), size=x.shape)
    return np.clip(x, 0, 255).round().astype(np.uint8)


def make_chunk(job):
    """One worker task: n augmented training lines with its own seeded generator."""
    seed, chunk, n, fonts, cid = job
    rng = np.random.default_rng([seed, 3000, chunk])        # make_equations uses [seed, 1000 + split]
    g = Grammar(rng)
    lines, labels = [], []
    while len(lines) < n:
        tokens = g.equation()
        _, fpath = fonts[int(rng.integers(len(fonts)))]
        px = SCALE * int(rng.integers(FONT_PX[0], FONT_PX[1] + 1))
        img, _, _ = render_equation(tokens, fpath, px, rng, BY_LABEL)
        if img is None:                                     # font lacks a glyph: redraw
            continue
        lines.append(normalize_line(np.asarray(img)) if rng.random() < P_CLEAN else augment_line(img, rng))
        labels.append([cid[t] for t in tokens])
    return lines, labels


def save_lines(path, lines, labels):
    np.savez_compressed(path, X=np.concatenate(lines, 1), width=np.array([l.shape[1] for l in lines], np.int32),
                        y=np.concatenate(labels).astype(np.int16),
                        length=np.array([len(t) for t in labels], np.int16))


def load_lines(data, split):
    """data/lines/<split>.npz -> (list of (LINE_H, W) uint8 lines, list of label arrays)."""
    path = Path(data) / "lines" / f"{split}.npz"
    if not path.exists():
        sys.exit(f"{path} is missing: run python src/stage2/datagen/make_lines.py first")
    z = np.load(path)
    xo = np.concatenate([[0], np.cumsum(z["width"])]); yo = np.concatenate([[0], np.cumsum(z["length"])])
    X, y = z["X"], z["y"].astype(np.int64)
    return ([X[:, xo[i]:xo[i + 1]] for i in range(len(z["width"]))],
            [y[yo[i]:yo[i + 1]] for i in range(len(z["length"]))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts-dir", default="fonts")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=360)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    out = Path(a.data) / "lines"; out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.data) / "meta.json").read_text(encoding="utf-8"))
    cid = class_ids(meta)
    fonts = split_fonts(a.fonts_dir)["train"]
    t0 = time.time()
    summary = {}

    # val / test: the baseline's equations, clean
    for split in ("val", "test"):
        rows = load_rows(a.data, split)
        lines = [normalize_line(load_ink(eq_root(a.data) / r["file"])) for r in rows]
        save_lines(out / f"{split}.npz", lines, [r["labels"] for r in rows])
        summary[split] = dict(lines=len(lines), source="data/equations (same as the baseline), clean",
                              mean_width=float(np.mean([l.shape[1] for l in lines])))

    # train: new augmented equations, chunks in parallel (output does not depend on --workers)
    sizes = [min(CHUNK, a.n_train - s) for s in range(0, a.n_train, CHUNK)]
    jobs = [(a.seed, i, n, fonts, cid) for i, n in enumerate(sizes)]
    with Pool(max(1, a.workers)) as pool:
        parts = pool.map(make_chunk, jobs)
    lines = [l for p in parts for l in p[0]]; labels = [t for p in parts for t in p[1]]
    save_lines(out / "train.npz", lines, labels)
    summary["train"] = dict(lines=len(lines), fonts=[f for f, _ in fonts], symbols=int(sum(map(len, labels))),
                            mean_width=float(np.mean([l.shape[1] for l in lines])),
                            augmented=1 - P_CLEAN, seed=a.seed)
    summary["settings"] = dict(LINE_H=LINE_H, INK_H=INK_H, INK_H_AUG=INK_H_AUG, MAX_DY=MAX_DY, SCALE=SCALE,
                               ROT_LINE=ROT_LINE, P_CLEAN=P_CLEAN)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for s in ("train", "val", "test"):
        print(f"{s:5s}: {summary[s]['lines']} lines, mean width {summary[s]['mean_width']:.0f} px")
    print(f"wrote {out}/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
