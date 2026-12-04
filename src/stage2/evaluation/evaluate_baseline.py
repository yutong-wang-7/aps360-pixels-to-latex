r"""evaluate_baseline.py: stage 2 baseline: segment (rules) -> classify (stage-1 CNN) -> fix (rules).

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE stage-2 baseline; nothing is trained here (the CNN comes from stage 1)
READS     data/equations/{train,<split>}.jsonl + images (make_equations.py), data/meta.json,
          results/<model>.pt|.json (stage1/training/train.py)
WRITES    results/stage2/baseline_<split>.json, results/stage2/methods_<split>.json,
          figures/stage2_table[_test].tex, stage2_macros[_test].tex, fig_stage2_baseline.{pdf,png}
USED BY   the report
RUN       python src/stage2/evaluation/evaluate_baseline.py [--model cnn] [--ft] [--test]
------------------------------------------------------------------------------

Proposal: "for stage 2, I will report equation-level exact match, with segmentation and
classification errors counted separately". Pipeline per equation:
  1. segment.py   (models/) connected components, merged by horizontal overlap, left to right
  2. stage-1 CNN  each segment normalized exactly like the single-symbol data (crop to ink,
                  pad to a square, area-resize so the longest side is 28 px, centre in 32x32)
  3. rules.py     (models/) split too-wide segments, size / height check inside near-identical groups,
                  merge < < into \ll
Metrics (without rules = "base", with all rules = "baserules"):
  oracle symbol acc   classify the ground-truth boxes (classification errors only)
  segmentation ok     equations whose segments match the ground truth one-to-one (IoU >= 0.5)
  symbol acc          1 - edit distance / symbols (eq_metrics.sequence_metrics; same as the CRNN)
  exact match         whole equation right; exact (merged): near-identical groups merged
Every rule is also tried alone (ablation, in baseline_<split>.json).
Validation fonts by default; --test only for the final report.
"""
import argparse, json, os, sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset

from data import load_meta, to_tensor
from eq_metrics import sequence_metrics
from eq_report import fig_preds, save_method, stage2_results, write_report
from make_equations import eq_root, load_ink, load_rows
from metrics import group_map, load_trained, predict
from models import MODELS
from render import place, to_square
from rules import RULES, apply_rules, fit_geometry
from segment import crop, segment
from segment_check import match


def normalize(arr):
    """Crop of ink (uint8, ink = 255) -> 32x32 like the single-symbol data."""
    im = Image.fromarray(arr)
    return np.asarray(place(to_square(im)), np.uint8) if im.getbbox() else np.zeros((32, 32), np.uint8)


def make_classifier(net, mean, std):
    """classify(list of ink crops) -> (n, K) numpy log-probabilities of the stage-1 model."""
    def classify(crops):
        X = np.stack([normalize(c) for c in crops])
        ds = TensorDataset(to_tensor(X, mean, std), torch.zeros(len(X), dtype=torch.long))
        return torch.log_softmax(predict(net, ds), 1).numpy()
    return classify


def prepare(data, split):
    """Segment every equation once; keep the ground-truth crops (oracle) and the segments."""
    rows = load_rows(data, split)
    oracle, segs = [], []
    for r in rows:
        img = load_ink(eq_root(data) / r["file"])
        oracle += [img[b[1]:b[3], b[0]:b[2]] for b in r["boxes"]]
        ss, lab = segment(img)
        r["match"] = match([s["box"] for s in ss], r["boxes"])          # gt index -> segment index
        r["seg_ok"] = len(ss) == len(r["boxes"]) and len(r["match"]) == len(r["boxes"])
        segs.append([dict(box=s["box"], crop=crop(img, lab, s)) for s in ss])
    return rows, oracle, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--model", default="cnn", choices=list(MODELS), help="stage-1 classifier")
    ap.add_argument("--ft", action="store_true", help="use the fine-tuned weights (<model>_ft.pt)")
    ap.add_argument("--test", action="store_true", help="test-font equations (final report only)")
    a = ap.parse_args()
    split = "test" if a.test else "val"

    meta = load_meta(a.data)
    names = [c["latex"] for c in meta["classes"]]; K = len(names)
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    G = group_map(names)
    geo = fit_geometry(load_rows(a.data, "train"), K)                   # class sizes: TRAIN equations only
    rows, oracle, segs = prepare(a.data, split)
    true = [r["labels"] for r in rows]
    print(f"{split}: {len(rows)} equations, {len(oracle)} symbols, {sum(map(len, segs))} segments")

    net, _ = load_trained(a.model, K, Path(a.results), suffix="_ft" if a.ft else "")
    classify = make_classifier(net, mean, std)
    p_oracle = classify(oracle).argmax(1)
    logp = classify([s["crop"] for ss in segs for s in ss])
    i = 0
    for ss in segs:                                                     # attach log-probs to segments
        for s in ss:
            s["logp"] = logp[i]; i += 1

    oracle_acc = float((p_oracle == np.concatenate(true)).mean())
    seg_ok = float(np.mean([r["seg_ok"] for r in rows]))
    # every subset of the rules (none, each alone, pairs, all)
    runs = {}
    for k in range(len(RULES) + 1):
        for rs in combinations(RULES, k):
            pred = [apply_rules(ss, geo, names, classify, rs) for ss in segs]
            key = "+".join(rs) or "none"
            m = runs[key] = dict(pred=pred, **sequence_metrics(true, pred, G))
            print(f"  rules {key:16s} symbol acc {m['symbol_acc']:.3f} | exact "
                  f"{m['exact_match']:.3f} (merged {m['exact_match_merged']:.3f})")

    tag = ("" if a.model == "cnn" else a.model) + ("ft" if a.ft else "")
    M = a.model.upper() + (" ft" if a.ft else "")
    shared = dict(oracle_symbol_acc=oracle_acc, segmentation_ok=seg_ok)
    strip = lambda m: {k: v for k, v in m.items() if k != "pred"}
    save_method(a.results, split, "base" + tag, f"Segment + {M}", dict(**shared, **strip(runs["none"])))
    save_method(a.results, split, "baserules" + tag, f"Segment + {M} + rules",
                dict(**shared, **strip(runs["+".join(RULES)])))
    out = dict(model=a.model, ft=a.ft, **shared, rules={k: strip(m) for k, m in runs.items()})
    (stage2_results(a.results) / f"baseline_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{M}: oracle symbol acc {oracle_acc:.3f} | segmentation ok {seg_ok:.3f}")
    write_report(a.results, a.figures, split)
    fig_preds(a.data, rows, {"no rules": runs["none"]["pred"], "rules": runs["+".join(RULES)]["pred"]},
              names, a.figures, "fig_stage2_baseline")


if __name__ == "__main__":
    main()
