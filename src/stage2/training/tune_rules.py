r"""tune_rules.py: stage 2 (optional), grid search over the baseline's rule thresholds.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: [training/tune_rules] -> evaluate_baseline (segment -> stage-1 CNN -> rules)
          stage2/training/:   [tune_crnn] -> train_crnn                  (CRNN + CTC; also evaluates it)
THIS FILE optional, before evaluate_baseline.py (~5 min; nothing is trained, only thresholds chosen)
READS     data/equations/{train,val}.jsonl + images, data/meta.json, results/cnn.pt|.json (stage-1 CNN)
WRITES    results/stage2/tuning/best_rules.json   best thresholds (evaluate_baseline.py uses them)
          results/stage2/tuning/grid_rules.json   every setting with its scores
          figures/stage2_rules_tuning_table.tex
USED BY   evaluation/evaluate_baseline.py, the report
RUN       python src/stage2/training/tune_rules.py [--model cnn] [--ft]
------------------------------------------------------------------------------

The baseline has no weights, but its rules (models/rules.py) have thresholds. Like every
other choice in this project they are selected on the validation data (val fonts): each
combination of GRID is applied to the same segments and CNN outputs of the 500 validation
equations and scored by exact match (the proposal's stage-2 metric; ties: symbol accuracy,
then the setting with the fewest thresholds changed from the defaults in rules.PARAMS).
  conf_ref   CNN confidence a symbol needs to estimate the line's em / baseline
  split_w    split a segment wider than split_w x its class's median width (+ 0.1 em)
  z_tol      size rule: allowed deviation of height / bottom, in robust standard deviations
  merge_gap  largest gap (em) between two < (>) read as \ll (\gg)
The class sizes themselves are measured on the training equations (rules.fit_geometry).
Test data is never used here.
"""
import argparse, itertools, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np

from data import load_meta
from eq_metrics import sequence_metrics
from eq_report import stage2_results, tuning_table, write_macros
from evaluate_baseline import attach_logp, make_classifier, prepare
from make_equations import load_rows
from metrics import group_map, load_trained
from models import MODELS
from rules import PARAMS, RULES, apply_rules, fit_geometry

GRID = dict(conf_ref=[0.5, 0.8, 0.95], split_w=[1.1, 1.25, 1.4, 1.7, 2.0], z_tol=[1.5, 2, 3, 4, 6],
            merge_gap=[0.1, 0.25, 0.5])                    # 3 x 5 x 5 x 3 = 225 settings


def cached(classify):
    """classify with a cache: the split rule asks for the same cut pieces in many settings."""
    memo = {}
    def f(crops):
        keys = [(c.shape, c.tobytes()) for c in crops]
        todo = [c for k, c in zip(keys, crops) if k not in memo]
        if todo:
            for c, lp in zip(todo, classify(todo)):
                memo[(c.shape, c.tobytes())] = lp
        return np.stack([memo[k] for k in keys])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--model", default="cnn", choices=list(MODELS), help="stage-1 classifier")
    ap.add_argument("--ft", action="store_true", help="use the fine-tuned weights (<model>_ft.pt)")
    a = ap.parse_args()
    out = stage2_results(a.results) / "tuning"; out.mkdir(parents=True, exist_ok=True)

    meta = load_meta(a.data)
    names = [c["latex"] for c in meta["classes"]]; K = len(names)
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    G = group_map(names)
    geo = fit_geometry(load_rows(a.data, "train"), K)
    rows, _, segs = prepare(a.data, "val")
    true = [r["labels"] for r in rows]
    net, _ = load_trained(a.model, K, Path(a.results), suffix="_ft" if a.ft else "")
    classify = cached(make_classifier(net, mean, std))
    attach_logp(segs, classify)

    keys = list(GRID)
    runs = []
    for v in itertools.product(*GRID.values()):
        params = dict(zip(keys, v))
        pred = [apply_rules(ss, geo, names, classify, RULES, params) for ss in segs]
        m = sequence_metrics(true, pred, G)
        runs.append(dict(config=params, score=1 - m["exact_match"], symbol_acc=m["symbol_acc"],
                         exact_match=m["exact_match"], exact_match_merged=m["exact_match_merged"]))
        print(f"{params}: exact {m['exact_match']:.3f}, symbol acc {m['symbol_acc']:.4f}")

    changed = lambda r: sum(r["config"][k] != PARAMS[k] for k in keys)
    runs.sort(key=lambda r: (r["score"], -r["symbol_acc"], changed(r)))   # selected setting first
    best = runs[0]
    print(f"\nbest rules: {best['config']} (val exact match {best['exact_match']:.3f})")
    (out / "best_rules.json").write_text(json.dumps(dict(params=best["config"], model=a.model, ft=a.ft,
                                                         exact_match=best["exact_match"]), indent=1))
    (out / "grid_rules.json").write_text(json.dumps(runs, indent=1))
    tuning_table({"rules": runs}, a.figures, "stage2_rules_tuning_table", "Val exact match")
    write_macros(a.figures, "rules_tuning_macros", dict(RulesTuneN=len(runs)))


if __name__ == "__main__":
    main()
