r"""mathwriting.py: stage 3, handwritten lines: MathWriting ink -> filtered, rendered line images.

PIPELINE  stage3/datagen/:   H1 mathwriting   (handwritten lines; reuses stage-2 make_lines)
          stage3/training/:  train_hw         (the stage-2 CRNN on handwriting; also evaluates it)
THIS FILE step H1 (CPU; a few minutes for the human-written splits)
READS     --src (default data/raw/mathwriting/): the MathWriting download (Google, 2024; CC BY-NC-SA 4.0), either the
                                 archive as downloaded (.tgz / .tar.gz / .zip) or its extracted folder;
          data/meta.json         the 160 stage-1 classes
WRITES    data/mathwriting/lines/{train,val,test}.npz   same format as data/lines/ (make_lines.save_lines),
                                                        so make_lines.load_lines and lines.py read them
          data/mathwriting/{train,val,test}.jsonl       one row per kept expression, in .npz order:
                                                        id, source (human / synthetic), latex, tokens, labels
          data/mathwriting/summary.json                 counts, rejection reasons, unknown tokens, settings
          data/mathwriting/preview_{train,val}.png      the first rendered lines with their labels
          figures/mathwriting_macros.tex (\Mw...), figures/fig_stage3_examples.{pdf,png}   for the report
RUN       python src/stage3/datagen/mathwriting.py [--src data/raw/mathwriting] [--synthetic 0] [--workers 8]
          python src/stage3/datagen/mathwriting.py --figures-only     (report outputs from existing data)
------------------------------------------------------------------------------

MathWriting stores each expression as online ink (InkML): a list of pen strokes, each a list of
(x, y, t) points, plus its LaTeX label (we use the 'normalizedLabel' annotation, falling back to
'label'). Folders: train/, valid/, test/ (human-written), synthetic/ (generated from symbol ink),
symbols/ (single symbols; not used here).

FILTER   The stage-2 models read one line left to right and output one stage-1 class per symbol,
         so an expression is kept only if its label tokenizes into stage-1 classes alone:
           - tokens: \command, \<char> (e.g. \{), or one character; spaces are ignored
           - dropped (no symbol): sizing \left \right \big..., spacing \, \; \! \quad ~ ...
           - renamed: ALIASES (\le -> \leq, \rightarrow -> \to, * -> \ast, \lbrace -> \{, ...)
           - rejected: anything else, in particular 2-D structure (^ _ \frac \sqrt, grouping braces
             { }) and symbols outside the 160 classes (\sin, \sum, \int, \prime, ...)
         and it has MIN_TOKENS..--max-tokens symbols. After rendering, lines wider than
         MAX_W_PER_SYMBOL px per symbol are dropped (flat ink such as a lone '-' or '=' is blown up
         to the full ink height by normalize_line). Rejection reasons and the most common
         unknown tokens go to summary.json, so the class list can be extended deliberately.

RENDER   Strokes are scaled so the ink is RENDER_H px tall (about the size the printed training
         lines are drawn at, SCALE x FONT_PX) and drawn as round-capped polylines LINE_W px wide.
           train   stroke width uniform in LINE_W_AUG, then the printed-line augmentation
                   (make_lines.augment_line: stroke weight, slant, rotation, ink height, pen redraw,
                   blur, noise); P_CLEAN of them only normalized. Seeded per expression id, so the
                   output does not depend on --workers.
           val     MathWriting valid/ and test/, clean (width LINE_W), normalized with
           test    make_lines.normalize_line exactly like the printed val / test lines.
"""
import argparse, io, json, os, re, sys, tarfile, time, zipfile, zlib
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

from make_equations import class_ids
from make_lines import P_CLEAN, augment_line, normalize_line, save_lines

RENDER_H = 96                # ink height the strokes are drawn at (px), before normalization
LINE_W = 7                   # stroke width of clean (val / test) lines at RENDER_H
LINE_W_AUG = (4, 10)         # stroke width range of training lines
MAX_RENDER_W = 6000          # widest canvas drawn; wider expressions are drawn smaller
MIN_TOKENS = 1
MAX_W_PER_SYMBOL = 4 * 48    # px of normalized line per symbol; wider = flat ink stretched to INK_H (a lone '-')
SPLITS = {"train": "train", "valid": "val", "test": "test", "synthetic": "synthetic"}

TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\S")
DROP = {r"\left", r"\right", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr",
        r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", "~", r"\displaystyle", r"\textstyle"}
ALIASES = {r"\le": r"\leq", r"\ge": r"\geq", r"\ne": r"\neq", r"\leqslant": r"\leq", r"\geqslant": r"\geq",
           r"\lt": "<", r"\gt": ">", r"\rightarrow": r"\to", r"\gets": r"\leftarrow",
           r"\implies": r"\Rightarrow", r"\iff": r"\Leftrightarrow", r"\land": r"\wedge", r"\lor": r"\vee",
           r"\lnot": r"\neg", r"\varnothing": r"\emptyset", r"\lbrace": r"\{", r"\rbrace": r"\}",
           r"\lbrack": "[", r"\rbrack": "]", r"\vert": "|", r"\mid": "|", "*": r"\ast", r"\colon": ":",
           r"\setminus": None}  # None: no class, listed so it is reported as unknown under its own name
STRUCTURE = {"^", "_", "{", "}", r"\frac", r"\dfrac", r"\tfrac", r"\sqrt", r"\overline", r"\underline",
             r"\hat", r"\bar", r"\vec", r"\dot", r"\tilde", r"\begin", r"\end", r"\\", "&", r"\binom",
             r"\overset", r"\underset", r"\stackrel", r"\mathrm", r"\mathbf", r"\mathbb", r"\mathcal",
             r"\operatorname", r"\text"}


# ---------------------------------------------------------------- reading

def split_of(name):
    """Archive member / file path -> MathWriting split folder name ('train', 'valid', ...) or None."""
    parts = re.split(r"[\\/]", name)
    if not parts[-1].endswith(".inkml"):
        return None
    for p in reversed(parts[:-1]):
        if p in SPLITS:
            return p
    return None


def iter_inkml(src, want):
    """Yield (split, id, inkml bytes) for every .inkml of the wanted MathWriting split folders,
    from a .tgz / .tar.gz / .tar / .zip archive or an extracted folder (read in archive order)."""
    src = Path(src)
    if src.is_dir():
        archives = sorted([p for p in src.iterdir() if p.suffix in (".tgz", ".gz", ".tar", ".zip")])
        if not archives:                                     # extracted folder
            for p in sorted(src.rglob("*.inkml")):
                s = split_of(str(p))
                if s in want:
                    yield s, p.stem, p.read_bytes()
            return
        if len(archives) > 1:
            print(f"several archives in {src}; reading {archives[0].name}")
        src = archives[0]
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                s = split_of(n)
                if s in want:
                    yield s, Path(n).stem, z.read(n)
        return
    with tarfile.open(src, "r:*") as t:                      # streamed, no extraction
        for m in t:
            s = split_of(m.name) if m.isfile() else None
            if s in want:
                yield s, Path(m.name).stem, t.extractfile(m).read()


def parse_inkml(data):
    """InkML bytes -> (label, list of (n, 2) float stroke arrays). Tags are matched without their
    namespace; the label is the 'normalizedLabel' annotation, else 'label'."""
    root = ET.parse(io.BytesIO(data)).getroot()
    ann, strokes = {}, []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "annotation":
            ann[el.get("type")] = (el.text or "").strip()
        elif tag == "trace" and el.text:
            pts = [p.split() for p in el.text.strip().split(",")]
            pts = np.array([[float(p[0]), float(p[1])] for p in pts if len(p) >= 2])
            if len(pts):
                strokes.append(pts)
    return ann.get("normalizedLabel") or ann.get("label", ""), strokes


# ---------------------------------------------------------------- filtering

def tokenize(latex, cid, max_tokens):
    """LaTeX label -> (stage-1 tokens, None) if the expression is a flat line of known classes,
    else (None, (reason, offending token))."""
    out = []
    for tok in TOKEN.findall(latex):
        if tok in DROP:
            continue
        tok = ALIASES.get(tok, tok) or tok
        if tok in STRUCTURE:
            return None, ("structure", tok)
        if tok not in cid:
            return None, ("unknown symbol", tok)
        out.append(tok)
    if not MIN_TOKENS <= len(out) <= max_tokens:
        return None, ("length", None)
    return out, None


# ---------------------------------------------------------------- rendering

def render_strokes(strokes, width):
    """Strokes -> 'L' image, ink = 255, ink box RENDER_H px tall (less if wider than MAX_RENDER_W)."""
    allp = np.concatenate(strokes)
    lo = allp.min(0)
    w, h = allp.max(0) - lo
    s = RENDER_H / max(h, w / 30, 1e-6)                     # very flat ink (a lone '-'): cap the zoom
    s = min(s, (MAX_RENDER_W - 2 * width) / max(w, 1e-6))
    pad = width + 2
    im = Image.new("L", (int(w * s) + 2 * pad + 1, int(h * s) + 2 * pad + 1), 0)
    d = ImageDraw.Draw(im)
    r = width / 2
    for st in strokes:
        xy = [(float(x), float(y)) for x, y in (st - lo) * s + pad]
        if len(xy) > 1:
            d.line(xy, fill=255, width=width, joint="curve")
        for x, y in (xy[0], xy[-1]):                         # round caps (and lone dots)
            d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return im


def process(job):
    """One expression (worker): (split, id, bytes, seed, max_tokens, cid) ->
    (split, id, latex, tokens, line or None, rejection or None)."""
    split, eid, data, seed, max_tokens, cid = job
    try:
        latex, strokes = parse_inkml(data)
    except ET.ParseError:
        return split, eid, "", None, None, ("bad inkml", None)
    if not strokes:
        return split, eid, latex, None, None, ("no ink", None)
    tokens, why = tokenize(latex, cid, max_tokens)
    if tokens is None:
        return split, eid, latex, None, None, why
    if split in ("train", "synthetic"):
        rng = np.random.default_rng([seed, zlib.crc32(eid.encode())])
        img = render_strokes(strokes, int(rng.integers(LINE_W_AUG[0], LINE_W_AUG[1] + 1)))
        line = normalize_line(np.asarray(img)) if rng.random() < P_CLEAN else augment_line(img, rng)
    else:
        line = normalize_line(np.asarray(render_strokes(strokes, LINE_W)))
    if line.shape[1] > MAX_W_PER_SYMBOL * len(tokens):
        return split, eid, latex, None, None, ("flat ink", None)
    return split, eid, latex, tokens, line, None


def preview(path, lines, labels, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(n, len(lines))
    fig, axes = plt.subplots(k, 1, figsize=(6, 0.75 * k))
    for ax, l, t in zip(np.atleast_1d(axes), lines[:k], labels[:k]):
        ax.imshow(255 - l, cmap="gray", vmin=0, vmax=255)
        ax.set_title(" ".join(t), fontsize=6, loc="left", pad=2)
        ax.axis("off")
    fig.tight_layout(h_pad=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_outputs(out, figs, names):
    r"""figures/mathwriting_macros.tex (\Mw... data statistics, from summary.json) and
    figures/fig_stage3_examples.{pdf,png} (validation lines with their labels), for the report."""
    from eq_report import write_macros
    from make_lines import load_lines
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    n = lambda v: f"{v:,}".replace(",", "{,}")
    synth = s["source"]["synthetic_added"]
    human_read, human_kept = s["read"]["train"], s["train"]["lines"] - synth
    rej = s["rejected"].get("train", {})
    write_macros(figs, "mathwriting_macros", {
        "MwHumanRead": n(human_read), "MwHumanKept": n(human_kept),
        "MwHumanKeptPct": f"{100 * human_kept / human_read:.0f}",
        "MwStructPct": f"{100 * rej.get('structure', 0) / human_read:.0f}",
        "MwUnknownPct": f"{100 * rej.get('unknown symbol', 0) / human_read:.0f}",
        "MwSynthRead": n(s["read"].get("synthetic", 0)), "MwSynth": n(synth),
        "MwTrainLines": n(s["train"]["lines"]), "MwValLines": n(s["val"]["lines"]),
        "MwValRead": n(s["read"]["val"]), "MwTestLines": n(s["test"]["lines"]), "MwTestRead": n(s["read"]["test"]),
        "MwTrainMeanLen": f"{s['train']['mean_tokens']:.1f}", "MwValMeanLen": f"{s['val']['mean_tokens']:.1f}",
        "MwTestMeanLen": f"{s['test']['mean_tokens']:.1f}", "MwClasses": s["train"]["classes_used"],
        "MwTopUnknown": ", ".join("\\texttt{\\textbackslash " + k.lstrip("\\") + "}" if k.startswith("\\")
                                  else f"\\texttt{{{k}}}" for k in list(s["unknown_tokens_top50"])[:6])})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import save
    lines, labels = load_lines(out, "val")
    pick = [i for i, t in enumerate(labels) if 4 <= len(t) <= 9][:6]
    fig, axes = plt.subplots(3, 2, figsize=(5.2, 1.75))
    for ax, i in zip(axes.T.ravel(), pick):
        ax.imshow(255 - lines[i], cmap="gray", vmin=0, vmax=255)
        ax.set_anchor("W")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("0.8"); sp.set_linewidth(0.5)
        ax.text(0, -0.08, " ".join(names[c] for c in labels[i]), transform=ax.transAxes, ha="left", va="top",
                fontsize=6, family="monospace")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.1, hspace=0.6, wspace=0.05)
    save(fig, Path(figs), "fig_stage3_examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/mathwriting", help="archive or folder of the MathWriting download")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/mathwriting")
    ap.add_argument("--synthetic", type=int, default=0, help="also add up to this many synthetic/ lines to train")
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=360)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--figures-only", action="store_true",
                    help="only (re)write the report macros and example figure from an existing --out")
    a = ap.parse_args()
    if a.figures_only:
        meta = json.loads((Path(a.data) / "meta.json").read_text(encoding="utf-8"))
        report_outputs(Path(a.out), a.figures, [c["latex"] for c in meta["classes"]])
        return
    if not Path(a.src).exists():
        sys.exit(f"{a.src} not found: put the MathWriting archive (mathwriting-2024.tgz) in data/raw/ "
                 "and pass --src data/raw/mathwriting-2024.tgz, or put it in data/raw/mathwriting/")
    out = Path(a.out); (out / "lines").mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.data) / "meta.json").read_text(encoding="utf-8"))
    cid = class_ids(meta)
    want = {"train", "valid", "test"} | ({"synthetic"} if a.synthetic else set())
    t0 = time.time()

    kept = {s: [] for s in ("train", "val", "test")}       # (id, latex, tokens, line)
    seen, reasons, unknown, n_synth = Counter(), {s: Counter() for s in SPLITS.values()}, Counter(), 0
    jobs = ((s, eid, b, a.seed, a.max_tokens, cid) for s, eid, b in iter_inkml(a.src, want))
    with Pool(max(1, a.workers)) as pool:
        for i, (split, eid, latex, tokens, line, why) in enumerate(pool.imap(process, jobs, chunksize=64)):
            name = SPLITS[split]
            seen[name] += 1
            if why:
                reasons[name][why[0]] += 1
                if why[0] == "unknown symbol":
                    unknown[why[1]] += 1
                continue
            if name == "synthetic":
                if n_synth >= a.synthetic:
                    continue
                n_synth += 1
                name = "train"
            kept[name].append((eid, latex, tokens, line, "synthetic" if split == "synthetic" else "human"))
            if (i + 1) % 20000 == 0:
                print(f"  {i + 1:,} read, {sum(map(len, kept.values())):,} kept ({time.time() - t0:.0f}s)")

    summary = {}
    for name, rows in kept.items():
        if not rows:
            print(f"{name}: nothing kept"); continue
        rows.sort(key=lambda r: r[0])                         # archive order differs between formats
        labels = [[cid[t] for t in r[2]] for r in rows]
        save_lines(out / "lines" / f"{name}.npz", [r[3] for r in rows], labels)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for (eid, latex, tokens, _, source), lab in zip(rows, labels):
                f.write(json.dumps(dict(id=eid, source=source, latex=latex, tokens=tokens, labels=lab)) + "\n")
        summary[name] = dict(lines=len(rows), symbols=int(sum(map(len, labels))),
                             mean_tokens=float(np.mean([len(t) for t in labels])),
                             mean_width=float(np.mean([r[3].shape[1] for r in rows])),
                             classes_used=len({t for r in rows for t in r[2]}))
    summary["read"] = dict(seen)
    summary["rejected"] = {k: dict(v) for k, v in reasons.items() if v}
    summary["unknown_tokens_top50"] = dict(unknown.most_common(50))
    summary["source"] = dict(src=str(a.src), synthetic_added=n_synth, label="normalizedLabel (else label)",
                             license="MathWriting: CC BY-NC-SA 4.0")
    summary["settings"] = dict(RENDER_H=RENDER_H, LINE_W=LINE_W, LINE_W_AUG=LINE_W_AUG, P_CLEAN=P_CLEAN,
                               MIN_TOKENS=MIN_TOKENS, MAX_W_PER_SYMBOL=MAX_W_PER_SYMBOL, max_tokens=a.max_tokens, seed=a.seed)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for s in ("train", "val"):
        if kept[s]:
            preview(out / f"preview_{s}.png", [r[3] for r in kept[s][:12]], [r[2] for r in kept[s][:12]])
    for name in ("train", "val", "test"):
        if name in summary:
            n = summary[name]["lines"]; m = seen.get(name, 0) + (n_synth if name == "train" else 0)
            print(f"{name:5s}: kept {n:,} of {m:,} ({n / max(m, 1):.0%}), "
                  f"mean {summary[name]['mean_tokens']:.1f} symbols, width {summary[name]['mean_width']:.0f} px")
    print("most common unknown symbols:", ", ".join(f"{k} {v}" for k, v in unknown.most_common(10)))
    report_outputs(out, a.figures, [c["latex"] for c in meta["classes"]])
    print(f"wrote {out}/ in {time.time() - t0:.0f}s (and figures/mathwriting_macros.tex, fig_stage3_examples)")


if __name__ == "__main__":
    main()
