r"""segment.py: split an equation image into symbols (classical, no learning).

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: the segmenter of the baseline (no PyTorch needed)
READS     an equation image (ink = 255)
WRITES    nothing (returns segments)
USED BY   evaluation/evaluate_baseline.py, evaluation/segment_check.py
RUN       not run directly (check it with evaluation/segment_check.py)
------------------------------------------------------------------------------

Proposal, stage 2: "segmentation uses connected components, merging multi-part symbols
(i, =, \div) by overlap and ordering left to right".

  1. ink = pixels darker than INK (same threshold as the ground-truth boxes)
  2. 8-connected components (label propagation + pointer jumping, numpy only);
     components smaller than MIN_AREA pixels are noise
  3. merge components that overlap horizontally by at least MERGE_OVERLAP of the
     narrower one (the dot of i, the bars of =, the parts of \leq, \div, :, ;, !)
  4. order the merged segments left to right
Known failure: neighbours that touch (tight spacing, italic overhang) become one segment.
"""
import numpy as np

from make_equations import INK   # same ink threshold as the ground-truth boxes

MIN_AREA = 3         # smaller components are noise
MERGE_OVERLAP = 0.5  # merge if x-overlap >= this fraction of the narrower component


def label_components(ink):
    """8-connected component labels of a boolean image (background = -1)."""
    H, W = ink.shape
    BG = H * W
    lab = np.where(ink, np.arange(H * W).reshape(H, W), BG)
    flat_ink = ink.ravel()
    while True:
        p = np.pad(lab, 1, constant_values=BG)
        m = lab
        for dy in (0, 1, 2):                                    # min over the 3x3 neighbourhood
            for dx in (0, 1, 2):
                m = np.minimum(m, p[dy:dy + H, dx:dx + W])
        f = np.where(flat_ink, m.ravel(), BG)
        for _ in range(8):                                      # pointer jumping: follow labels
            f = np.where(flat_ink, np.append(f, BG)[f], BG)
        new = f.reshape(H, W)
        if np.array_equal(new, lab):
            return np.where(ink, new, -1)
        lab = new


def segment(img):
    """img: uint8 ink = 255. Returns (segments, labels): each segment is a dict with the
    box (x0, y0, x1, y1) and the component labels it contains, sorted left to right."""
    ink = img > INK
    lab = label_components(ink)
    comps = []
    for l in np.unique(lab[lab >= 0]):
        ys, xs = np.where(lab == l)
        if len(xs) >= MIN_AREA:
            comps.append(dict(box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                              labels=[int(l)]))
    merged = True
    while merged:                                               # merge until nothing changes
        merged = False
        comps.sort(key=lambda c: c["box"][0])
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i]["box"], comps[j]["box"]
                if b[0] >= a[2]:
                    break                                       # sorted by x0: no later overlap
                ov = min(a[2], b[2]) - max(a[0], b[0])
                if ov >= MERGE_OVERLAP * min(a[2] - a[0], b[2] - b[0]):
                    comps[i] = dict(box=[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                                    labels=comps[i]["labels"] + comps[j]["labels"])
                    del comps[j]
                    merged = True
                    break
            if merged:
                break
    comps.sort(key=lambda c: (c["box"][0] + c["box"][2]) / 2)
    return comps, lab


def crop(img, lab, seg):
    """The pixels of one segment only (neighbours that intrude into its box are removed)."""
    x0, y0, x1, y1 = seg["box"]
    keep = np.isin(lab[y0:y1, x0:x1], seg["labels"])
    return np.where(keep, img[y0:y1, x0:x1], 0).astype(np.uint8)
