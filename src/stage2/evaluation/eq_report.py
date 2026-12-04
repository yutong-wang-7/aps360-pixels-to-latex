r"""eq_report.py: stage-2 results file, LaTeX table / macros and prediction figure.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: collect every method's metrics, write the comparison table / macros, figures
READS     results/stage2/methods_<split>.json, data/equations/ (images, for the figure)
WRITES    results/stage2/methods_<split>.json (save_method),
          figures/stage2_table[_test].tex, figures/stage2_macros[_test].tex (write_report),
          figures/<name>.{pdf,png} (fig_preds)
USED BY   evaluation/evaluate_baseline.py, training/train_crnn.py, models/segment.py
RUN       not run directly
------------------------------------------------------------------------------
"""
import json
from pathlib import Path

import numpy as np

from make_equations import eq_root, load_ink


def stage2_results(results):
    """results/stage2/ (created if needed)."""
    p = Path(results) / "stage2"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_method(results, split, key, label, res):
    """Add one method's metrics to results/stage2/methods_<split>.json (key -> metrics)."""
    path = stage2_results(results) / f"methods_{split}.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allres[key] = dict(label=label, **res)
    path.write_text(json.dumps(allres, indent=1), encoding="utf-8")
    return allres


ORDER = ["base", "baserules", "crnnscratch", "crnn"]   # table order (others go last)


def write_report(results, figures, split):
    r"""LaTeX table + macros comparing every stage-2 method evaluated on `split` so far.
    Macros: \Eq<Key><Metric>, e.g. \EqCrnnExact (validation) or \EqTestCrnnExact (test)."""
    path = stage2_results(results) / f"methods_{split}.json"
    if not path.exists():
        return
    allres = json.loads(path.read_text(encoding="utf-8"))
    keys = sorted(allres, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))
    pc = lambda x: f"{100 * x:.1f}"
    figs = Path(figures); figs.mkdir(parents=True, exist_ok=True)
    sfx = "_test" if split == "test" else ""
    lines = [f"{allres[k]['label']} & {pc(allres[k]['symbol_acc'])} & {pc(allres[k]['exact_match'])} & "
             f"{pc(allres[k]['exact_match_merged'])} \\\\" for k in keys]
    (figs / f"stage2_table{sfx}.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\n"
        "Method & Symbol acc & Exact match & Exact (merged) \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    T = "Test" if split == "test" else ""
    mac = []
    for k in keys:
        P = k.capitalize()
        mac += [f"\\newcommand{{\\Eq{T}{P}SymAcc}}{{{pc(allres[k]['symbol_acc'])}}}",
                f"\\newcommand{{\\Eq{T}{P}Exact}}{{{pc(allres[k]['exact_match'])}}}",
                f"\\newcommand{{\\Eq{T}{P}ExactMerged}}{{{pc(allres[k]['exact_match_merged'])}}}"]
        for extra, name in (("oracle_symbol_acc", "OracleAcc"), ("segmentation_ok", "SegOk")):
            if extra in allres[k]:
                mac.append(f"\\newcommand{{\\Eq{T}{P}{name}}}{{{pc(allres[k][extra])}}}")
    (figs / f"stage2_macros{sfx}.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")
    print(f"wrote {figs}/stage2_table{sfx}.tex, stage2_macros{sfx}.tex ({', '.join(keys)})")


def fig_preds(data, rows, preds, names, out, name="fig_stage2_preds", n=5):
    """The first n equations with each method's reading (green: whole equation right).
    preds: {method label: list of class-id sequences}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import GREEN, RED, save
    pick = rows[:n]
    fig, axes = plt.subplots(len(pick), 1, figsize=(6.4, (0.5 + 0.12 * (len(preds) + 1)) * len(pick)))
    for i, (ax, r) in enumerate(zip(np.atleast_1d(axes), pick)):
        ax.imshow(255 - load_ink(eq_root(data) / r["file"]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        lines = [("true", r["labels"], "black")] + [
            (label, P[i], GREEN if list(P[i]) == list(r["labels"]) else RED) for label, P in preds.items()]
        for k, (label, seq, color) in enumerate(lines):
            ax.annotate(f"{label}: " + " ".join(names[c] for c in seq), (0, 0), xycoords="axes fraction",
                        xytext=(0, -2 - 7 * k), textcoords="offset points", va="top", fontsize=5.5,
                        family="monospace", color=color)
    fig.tight_layout(pad=0.2, h_pad=0.6 + 0.75 * len(lines))
    save(fig, Path(out), name)
