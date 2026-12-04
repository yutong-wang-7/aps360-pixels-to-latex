r"""segment_check.py: check the baseline's segmenter against the ground-truth symbol boxes.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE optional check of models/segment.py (no PyTorch needed); also a helper (match)
READS     data/equations/<split>.jsonl + images (from make_equations.py)
WRITES    figures/segment_macros.tex, results/stage2/segment_<split>.json
USED BY   evaluation/evaluate_baseline.py (match), the report
RUN       python src/stage2/evaluation/segment_check.py [--split val]
------------------------------------------------------------------------------

A ground-truth symbol is found if a segment overlaps its box with IoU >= 0.5 (greedy one-to-one
matching); an equation is segmented exactly if every symbol is found and there are no extra segments.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

from eq_report import stage2_results
from make_equations import eq_root, load_ink, load_rows
from segment import segment


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(pred_boxes, gt_boxes, thr=0.5):
    """Greedy one-to-one matching by IoU >= thr. Returns {gt index: pred index}."""
    pairs = sorted(((iou(p, g), i, j) for j, p in enumerate(pred_boxes) for i, g in enumerate(gt_boxes)),
                   reverse=True)
    used_p, used_g, m = set(), set(), {}
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_g and j not in used_p:
            m[i] = j; used_g.add(i); used_p.add(j)
    return m


def check(data, split, limit=None):
    """Segment every equation of a split and compare with the ground-truth boxes."""
    root = eq_root(data)
    rows = load_rows(data, split)
    rows = rows[:limit] if limit else rows
    n_ok = n_sym = n_found = 0
    fails = {}
    for r in rows:
        segs, _ = segment(load_ink(root / r["file"]))
        m = match([s["box"] for s in segs], r["boxes"])
        n_sym += len(r["boxes"]); n_found += len(m)
        ok = len(segs) == len(r["boxes"]) and len(m) == len(r["boxes"])
        n_ok += ok
        for i, t in enumerate(r["tokens"]):
            if i not in m:
                fails[t] = fails.get(t, 0) + 1
    return dict(split=split, equations=len(rows), equations_ok=n_ok / len(rows),
                symbols=n_sym, symbol_recall=n_found / n_sym,
                most_missed=sorted(fails.items(), key=lambda kv: -kv[1])[:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    res = check(a.data, a.split)
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    (stage2_results(a.results) / f"segment_{a.split}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    S = a.split.capitalize()
    (Path(a.figures) / "segment_macros.tex").write_text(
        f"\\newcommand{{\\Seg{S}EqOk}}{{{100 * res['equations_ok']:.1f}}}\n"
        f"\\newcommand{{\\Seg{S}SymRecall}}{{{100 * res['symbol_recall']:.1f}}}\n", encoding="utf-8")
    print(f"{a.split}: {res['equations']} equations, {100 * res['equations_ok']:.1f}% segmented exactly; "
          f"{100 * res['symbol_recall']:.1f}% of {res['symbols']} symbols found (IoU >= 0.5)")
    print("most missed symbols:", res["most_missed"])


if __name__ == "__main__":
    main()
