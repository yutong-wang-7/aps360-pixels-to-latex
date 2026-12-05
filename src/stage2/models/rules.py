r"""rules.py: hand-written rules that fix the baseline's segment -> classify output.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: class geometry (fit_geometry) and the rules (apply_rules); nothing learned
READS     the training equations' boxes (data/equations/train.jsonl), passed in as rows
WRITES    nothing
USED BY   evaluation/evaluate_baseline.py
RUN       not run directly
------------------------------------------------------------------------------

The stage-1 CNN sees each symbol alone, cropped and scaled to 32x32, so it cannot tell
apart symbols that differ only in size or height on the line (o / O, . / \cdot, x / \times),
and the segmenter fails on symbols with two separate parts side by side (\ll, \gg) and on
neighbours that touch. The rules use the line's geometry to fix these:

  geometry  Per class, the median height, width and bottom (relative to the baseline) of its
            ink box, in units of the font size (em), measured on the TRAINING equations.
  line      Each equation's em and baseline are estimated from its confidently classified
            symbols that have an unambiguous size (not in a near-identical group, at least
            0.4 em tall): em = median(height / class height), baseline likewise.
  1 split   A segment much wider than its predicted class (touching neighbours) is cut at the
            column with the least ink in its middle; the cut is kept if both halves are
            classified more confidently than the whole.
  2 size    For a prediction in a near-identical group (symbols.NEAR_IDENTICAL), only the group
            members whose height and bottom match the segment (within Z_TOL robust standard
            deviations) are allowed; among them the CNN's best is taken (if none match, the
            closest one).
  3 merge   Two neighbouring < (or >) closer than MERGE_GAP em are one \ll (\gg).
The thresholds in PARAMS (conf_ref, split_w, z_tol, merge_gap) are tuned on the validation
equations by training/tune_rules.py; apply_rules takes the tuned values as params.
"""
import numpy as np

from symbols import NEAR_IDENTICAL

RULES = ("split", "size", "merge")
MIN_REF_H = 0.4      # classes at least this tall (em) can estimate the line's em / baseline
CONF_REF = 0.8       # ... if the CNN is at least this confident
SPLIT_W = 1.4        # split candidates: wider than SPLIT_W x the class's median width + 0.1 em
SPLIT_MARGIN = 0.2   # cut only between 20 % and 80 % of the segment's width
Z_TOL = 3.0          # size rule: allowed deviation in robust standard deviations
SD_FLOOR = 0.03      # smallest standard deviation (em) of a class's height / bottom
MERGE_GAP = 0.25     # merge rule: largest gap (em) between the two chevrons of \ll / \gg
PARAMS = dict(conf_ref=CONF_REF, split_w=SPLIT_W, z_tol=Z_TOL, merge_gap=MERGE_GAP)   # tunable


def fit_geometry(rows, K):
    """Median and robust spread (1.4826 x MAD) of every class's box height, width and bottom
    (y below the baseline), in em, over the training equations' ground-truth boxes."""
    vals = [[] for _ in range(K)]
    for r in rows:
        px, base = r["px"], r["baseline"]
        for c, (x0, y0, x1, y1) in zip(r["labels"], r["boxes"]):
            vals[c].append(((y1 - y0) / px, (x1 - x0) / px, (y1 - base) / px))
    g = {k: np.full(K, np.nan) for k in ("h", "w", "b", "sh", "sb")}
    g["n"] = np.array([len(v) for v in vals])
    for c, v in enumerate(vals):
        if v:
            v = np.array(v)
            med = np.median(v, 0)
            sd = np.maximum(1.4826 * np.median(np.abs(v - med), 0), SD_FLOOR)
            g["h"][c], g["w"][c], g["b"][c] = med
            g["sh"][c], g["sb"][c] = sd[0], sd[2]
    return g


def groups_of(names):
    """class id -> list of the class ids in its near-identical group (only grouped classes)."""
    out = {}
    for grp in NEAR_IDENTICAL:
        ids = [names.index(s) for s in grp if s in names]
        for i in ids:
            out[i] = ids
    return out


def line_ref(segs, geo, grouped, conf_ref=CONF_REF):
    """(em, baseline y) of one equation from its reference symbols, or None if it has none."""
    def estimate(min_conf):
        em, base = [], []
        for s in segs:
            c = s["cls"]
            if s["conf"] >= min_conf and c not in grouped and geo["h"][c] >= MIN_REF_H:
                x0, y0, x1, y1 = s["box"]
                e = (y1 - y0) / geo["h"][c]
                em.append(e); base.append(y1 - geo["b"][c] * e)
        return (float(np.median(em)), float(np.median(base))) if em else None
    return estimate(conf_ref) or estimate(0.0)


def ink_box(a):
    """Bounding box (x0, y0, x1, y1) of the nonzero pixels of a 2-D array, or None."""
    ys, xs = np.nonzero(a)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def make_seg(crop, box, logp):
    return dict(crop=crop, box=list(box), logp=logp, cls=int(logp.argmax()), conf=float(np.exp(logp.max())))


def split_segment(s, classify, depth=2):
    """Cut a segment at the column with the least ink between SPLIT_MARGIN and
    1 - SPLIT_MARGIN of its width. Returns [s] or the (recursively split) parts."""
    crop, (x0, y0, _, _) = s["crop"], s["box"]
    w = crop.shape[1]
    lo, hi = int(np.ceil(SPLIT_MARGIN * w)), int((1 - SPLIT_MARGIN) * w)
    if depth == 0 or hi <= lo:
        return [s]
    ink = (crop > 0).sum(0)[lo:hi]
    least = np.flatnonzero(ink == ink.min())
    cut = lo + int(least[len(least) // 2])           # middle of the emptiest columns
    parts = []
    for part, dx in ((crop[:, :cut], 0), (crop[:, cut:], cut)):
        b = ink_box(part)
        if b is None:
            return [s]
        parts.append((part[b[1]:b[3], b[0]:b[2]], (x0 + dx + b[0], y0 + b[1], x0 + dx + b[2], y0 + b[3])))
    logp = classify([p for p, _ in parts])
    new = [make_seg(p, b, lp) for (p, b), lp in zip(parts, logp)]
    if min(n["conf"] for n in new) <= s["conf"]:
        return [s]
    return [q for n in new for q in split_segment(n, classify, depth - 1)]


def apply_rules(segs, geo, names, classify, rules=RULES, params=None):
    """segs: segments of one equation, left to right, each a dict with crop (uint8 ink of the
    segment only), box, logp (CNN log-probabilities). classify(list of crops) -> log-probs.
    params: thresholds overriding PARAMS. Returns the class-id sequence after the chosen rules."""
    P = dict(PARAMS, **(params or {}))
    segs = [make_seg(s["crop"], s["box"], s["logp"]) for s in segs]
    grouped = groups_of(names)
    ref = line_ref(segs, geo, grouped, P["conf_ref"])

    if "split" in rules and ref is not None:
        em = ref[0]
        out = []
        for s in segs:
            too_wide = (s["box"][2] - s["box"][0]) / em > P["split_w"] * geo["w"][s["cls"]] + 0.1
            out += split_segment(s, classify) if too_wide else [s]
        segs = out
        ref = line_ref(segs, geo, grouped, P["conf_ref"])

    seq = [s["cls"] for s in segs]
    if "size" in rules and ref is not None:
        em, base = ref
        for i, s in enumerate(segs):
            if s["cls"] not in grouped:
                continue
            x0, y0, x1, y1 = s["box"]
            h, b = (y1 - y0) / em, (y1 - base) / em
            cand = [k for k in grouped[s["cls"]] if geo["n"][k] > 0]
            z = np.array([max(abs(h - geo["h"][k]) / geo["sh"][k], abs(b - geo["b"][k]) / geo["sb"][k])
                          for k in cand])
            ok = [k for k, zk in zip(cand, z) if zk <= P["z_tol"]]
            seq[i] = max(ok, key=lambda k: s["logp"][k]) if ok else cand[int(z.argmin())]

    if "merge" in rules:
        pairs = {"<": "\\ll", ">": "\\gg"}
        out, boxes, i = [], [s["box"] for s in segs], 0
        while i < len(seq):
            t = names[seq[i]]
            if i + 1 < len(seq) and t in pairs and names[seq[i + 1]] == t and pairs[t] in names:
                scale = ref[0] if ref is not None else max(boxes[i][3] - boxes[i][1], 1) / 0.5
                if boxes[i + 1][0] - boxes[i][2] < P["merge_gap"] * scale:
                    out.append(names.index(pairs[t])); i += 2
                    continue
            out.append(seq[i]); i += 1
        seq = out
    return seq
