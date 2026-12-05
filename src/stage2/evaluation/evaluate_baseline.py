r"""evaluate_baseline.py: stage 2 baseline: segment (rules) -> classify (stage-1 CNN) -> fix (rules).

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE stage-2 baseline; nothing is trained here (the CNN comes from stage 1)
READS     data/equations/{train,<split>}.jsonl + images (make_equations.py), data/meta.json,
          results/<model>.pt|.json (stage1/training/train.py),
          results/stage2/tuning/best_rules.json (training/tune_rules.py, optional)
WRITES    results/stage2/baseline_<split>.json, results/stage2/methods_<split>.json,
          figures/stage2_table[_test].tex, stage2_macros[_test].tex, fig_stage2_baseline.{pdf,png},
          fig_stage2_steps.{pdf,png} (one equation step by step), rules_macros.tex, stage2_rules_ablation[_test].tex,
          comma_macros[_test].tex (equations lost to a misread comma)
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
Every rule is also tried alone (ablation, in baseline_<split>.json). The rule thresholds come
from training/tune_rules.py if it has been run (else the defaults in rules.PARAMS; --no-tuned).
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
from eq_report import fig_compare, fig_preds, save_method, save_preds, stage2_results, write_macros, write_report
from make_equations import eq_root, load_ink, load_rows
from metrics import group_map, load_trained, predict
from models import MODELS
from render import place, to_square
from rules import PARAMS, RULES, apply_rules, fit_geometry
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


def attach_logp(segs, classify):
    """Classify every segment of every equation in one batch; store its log-probs as s["logp"]."""
    logp = classify([s["crop"] for ss in segs for s in ss])
    i = 0
    for ss in segs:
        for s in ss:
            s["logp"] = logp[i]; i += 1


def tuned_params(a):
    """(rule thresholds, source) from tune_rules.py's result, or the defaults."""
    p = stage2_results(a.results) / "tuning" / "best_rules.json"
    if a.no_tuned or not p.exists():
        return dict(PARAMS), "defaults"
    return dict(PARAMS, **json.loads(p.read_text(encoding="utf-8"))["params"]), str(p)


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


def symbol_errors(true, pred, symbol):
    """(wrong equations, wrong equations in which `symbol` is misread or dropped, equations
    containing it): the edit operations of each wrong equation (difflib alignment) are checked."""
    from difflib import SequenceMatcher
    wrong = [(t, p) for t, p in zip(true, pred) if list(p) != list(t)]
    hit = sum(any(op != "equal" and symbol in t[a0:a1]
                  for op, a0, a1, _, _ in SequenceMatcher(a=t, b=p, autojunk=False).get_opcodes())
              for t, p in wrong)
    return len(wrong), hit, sum(symbol in t for t in true)


def fig_steps(data, rows, segs, base, fixed, names, out, name="fig_stage2_steps", max_len=9):
    """The baseline step by step on one validation equation that the rules fix (same number of
    segments as symbols, short enough to read): the segments' boxes, each normalized 32x32 crop
    with the CNN's class, and the class after the rules (green where a rule changed it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from plotting import GREEN, RED, save
    ok = [i for i, r in enumerate(rows) if r["seg_ok"] and len(r["labels"]) <= max_len
          and base[i] != r["labels"] and fixed[i] == r["labels"] and len(base[i]) == len(segs[i])]
    if not ok:
        return
    i = ok[0]; r, ss = rows[i], segs[i]; n = len(ss)
    fig = plt.figure(figsize=(6.4, 2.1))
    gs = fig.add_gridspec(2, n, height_ratios=[1.0, 1.0], hspace=0.05)
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(255 - load_ink(eq_root(data) / r["file"]), cmap="gray", vmin=0, vmax=255)
    for k, s in enumerate(ss):
        x0, y0, x1, y1 = s["box"]
        ax.add_patch(Rectangle((x0 - 1, y0 - 1), x1 - x0 + 1, y1 - y0 + 1, fill=False, ec="tab:orange", lw=0.8))
        ax.text((x0 + x1) / 2, y0 - 3, str(k + 1), ha="center", va="bottom", fontsize=6, color="tab:orange")
    ax.set_title("1. segment: connected components, merged when they overlap horizontally", fontsize=7, loc="left")
    ax.axis("off")
    for k, s in enumerate(ss):
        a = fig.add_subplot(gs[1, k])
        a.imshow(255 - normalize(s["crop"]), cmap="gray", vmin=0, vmax=255)
        a.set_xticks([]); a.set_yticks([])
        a.set_xlabel(f"{k + 1}", fontsize=6, labelpad=1)
        right = base[i][k] == r["labels"][k]
        a.text(0.5, -0.3, names[base[i][k]], transform=a.transAxes, ha="center", va="top", fontsize=6.5,
               family="monospace", color="black" if right else RED)
        if fixed[i][k] != base[i][k]:
            a.text(0.5, -0.6, names[fixed[i][k]], transform=a.transAxes, ha="center", va="top", fontsize=6.5,
                   family="monospace", color=GREEN, weight="bold")
        if k == 0:
            a.set_title("2. classify each 32x32 crop with the stage-1 CNN", fontsize=7, loc="left", x=0)
            a.text(-0.25, -0.3, "CNN:", transform=a.transAxes, ha="right", va="top", fontsize=6.5)
            a.text(-0.25, -0.6, "3. rules:", transform=a.transAxes, ha="right", va="top", fontsize=6.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.91, bottom=0.13)
    save(fig, Path(out), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--model", default="cnn", choices=list(MODELS), help="stage-1 classifier")
    ap.add_argument("--ft", action="store_true", help="use the fine-tuned weights (<model>_ft.pt)")
    ap.add_argument("--test", action="store_true", help="test-font equations (final report only)")
    ap.add_argument("--no-tuned", action="store_true", help="ignore results/stage2/tuning/best_rules.json")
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
    attach_logp(segs, classify)
    params, source = tuned_params(a)
    print(f"rule thresholds {params} (from {source})")

    oracle_acc = float((p_oracle == np.concatenate(true)).mean())
    seg_ok = float(np.mean([r["seg_ok"] for r in rows]))
    # every subset of the rules (none, each alone, pairs, all)
    runs = {}
    for k in range(len(RULES) + 1):
        for rs in combinations(RULES, k):
            pred = [apply_rules(ss, geo, names, classify, rs, params) for ss in segs]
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
    out = dict(model=a.model, ft=a.ft, params=params, params_from=source, **shared, rules={k: strip(m) for k, m in runs.items()})
    (stage2_results(a.results) / f"baseline_{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{M}: oracle symbol acc {oracle_acc:.3f} | segmentation ok {seg_ok:.3f}")
    write_report(a.results, a.figures, split)
    write_macros(a.figures, "rules_macros", dict(
        RulesConfRef=params["conf_ref"], RulesSplitW=params["split_w"], RulesZTol=params["z_tol"],
        RulesMergeGap=params["merge_gap"], RulesTuned="tuned" if source != "defaults" else "default"))
    # the most common remaining failure: a comma (tiny, so its rescaled crop looks like f or /)
    T, sfx = ("Test", "_test") if split == "test" else ("", "")
    n_wrong, n_comma, n_with = symbol_errors(true, runs["+".join(RULES)]["pred"], names.index(","))
    write_macros(a.figures, f"comma_macros{sfx}", {
        f"Rules{T}Wrong": n_wrong, f"Rules{T}CommaWrong": n_comma, f"{T}CommaEqs": n_with})
    print(f"rules: {n_wrong} equations wrong, {n_comma} of them with a misread comma ({n_with} contain one)")
    # ablation table: no rules, each rule alone, each rule left out, all rules
    pc = lambda x: f"{100 * x:.1f}"
    keys = ["none"] + list(RULES) + ["+".join(r for r in RULES if r != x) for x in RULES] + ["+".join(RULES)]
    label = lambda k: {"none": "none", "+".join(RULES): "all"}.get(k, k.replace("+", " + "))
    tab = [f"{label(k)} & {pc(runs[k]['symbol_acc'])} & {pc(runs[k]['exact_match'])} & "
            f"{pc(runs[k]['exact_match_merged'])} \\\\" for k in keys]
    sfx = "_test" if split == "test" else ""
    (Path(a.figures) / f"stage2_rules_ablation{sfx}.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nRules & Symbol acc & Exact match & Exact (merged) \\\\\n\\midrule\n"
        + "\n".join(tab) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    fig_preds(a.data, rows, {"no rules": runs["none"]["pred"], "rules": runs["+".join(RULES)]["pred"]},
              names, a.figures, "fig_stage2_baseline")
    if split == "val":
        fig_steps(a.data, rows, segs, runs["none"]["pred"], runs["+".join(RULES)]["pred"], names, a.figures)
    save_preds(a.results, split, "base" + tag, runs["none"]["pred"])
    save_preds(a.results, split, "baserules" + tag, runs["+".join(RULES)]["pred"])
    fig_compare(a.data, a.results, a.figures, split, rows, names)


if __name__ == "__main__":
    main()
