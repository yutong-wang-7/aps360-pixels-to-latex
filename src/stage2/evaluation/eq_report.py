r"""eq_report.py: stage-2 results file, LaTeX table / macros and prediction figure.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: collect every method's metrics, write the comparison table / macros, figures
READS     results/stage2/methods_<split>.json, data/equations/ (images, for the figure)
WRITES    results/stage2/methods_<split>.json (save_method),
          figures/stage2_table[_test].tex, figures/stage2_macros[_test].tex (write_report),
          figures/<name>.{pdf,png} (fig_preds), fig_stage2_compare / fig_stage2_length[_test] (fig_compare)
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
    """The first n equations with each method's reading (green: whole equation right, red: wrong).
    preds: {method label: list of class-id sequences}. Laid out in inches like the stage-3 figure:
    each image left-aligned at a fixed height, then one text row per reading with aligned labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import GREEN, RED, save
    pick = rows[:n]
    width, img_h, row_h, gap = 3.3, 0.3, 0.1, 0.08
    H = len(pick) * (img_h + row_h * (len(preds) + 1) + gap)
    fig = plt.figure(figsize=(width, H))
    lab = max(len(s) for s in ["true", *preds])
    y = 0.0
    for i, r in enumerate(pick):
        ink = load_ink(eq_root(data) / r["file"])
        w = min(width, img_h * ink.shape[1] / ink.shape[0])
        ax = fig.add_axes([0, 1 - (y + img_h) / H, w / width, img_h / H])
        ax.imshow(255 - ink, cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.axis("off")
        y += img_h
        lines = [("true", r["labels"], "black")] + [
            (label, P[i], GREEN if list(P[i]) == list(r["labels"]) else RED) for label, P in preds.items()]
        for label, seq, color in lines:
            y += row_h
            fig.text(0, 1 - y / H, f"{label:<{lab}}  " + " ".join(names[c] for c in seq), fontsize=5.5,
                     family="monospace", color=color, va="bottom")
        y += gap
    save(fig, Path(out), name)


def write_macros(out, name, values):
    """figures/<name>.tex with one LaTeX newcommand per entry of values ({macro name: value})."""
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{name}.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in values.items()), encoding="utf-8")


def tuning_table(grid, out, name, acc_label, k=5):
    """LaTeX table of a stage-2 search (figures/<name>.tex): the best k settings per method
    (stage-1 top_runs / short_config), with parameters, best epoch and validation accuracy
    (1 - score); the selected setting in bold. grid: {method: list of run records}."""
    from plotting import NAME, short_config, top_runs
    trained = all("params" in r for runs in grid.values() for r in runs)   # CRNN: params, best epoch
    lines = []
    for method, runs in grid.items():
        for i, r in enumerate(top_runs(runs, k)):
            label = f"{NAME.get(method, method)}, best {min(k, len(runs))} of {len(runs)}" if i == 0 else ""
            acc = f"{100 * (1 - r['score']):.1f}"
            if i == 0:
                acc = "\\textbf{" + acc + "}"
            extra = f"{r['params'] / 1e6:.2f}M & {r['best_epoch']} & " if trained else ""
            lines.append(f"{label} & {short_config(r['config'])} & {extra}{acc} \\\\")
        lines.append("\\midrule")
    Path(out).mkdir(parents=True, exist_ok=True)
    cols, head = ("llrrr", "Params & Best epoch & ") if trained else ("llr", "")
    (Path(out) / f"{name}.tex").write_text(
        "\\begin{tabular}{" + cols + "}\n\\toprule\n"
        f"Method & Setting & {head}{acc_label} \\\\\n\\midrule\n"
        + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def save_preds(results, split, key, pred):
    """Keep one method's predicted sequences (results/stage2/preds_<split>.json) for fig_compare."""
    path = stage2_results(results) / f"preds_{split}.json"
    allp = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allp[key] = [list(map(int, p)) for p in pred]
    path.write_text(json.dumps(allp), encoding="utf-8")


def fig_compare(data, results, figures, split, rows, names, n=3):
    """fig_stage2_compare: the first n equations that at least one method reads wrong, with the
    reading of the baseline (no rules / rules) and the CRNN, if all three have been run."""
    path = stage2_results(results) / f"preds_{split}.json"
    allp = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    labels = {"base": "segment + CNN", "baserules": "+ rules", "crnn": "CRNN"}
    if not all(k in allp for k in labels):
        return
    wrong = [i for i, r in enumerate(rows) if any(allp[k][i] != r["labels"] for k in labels)][:n]
    sfx = "_test" if split == "test" else ""
    fig_preds(data, [rows[i] for i in wrong], {labels[k]: [allp[k][i] for i in wrong] for k in labels},
              names, figures, f"fig_stage2_compare{sfx}", n)
    fig_by_length(rows, {labels[k]: allp[k] for k in labels}, figures, f"fig_stage2_length{sfx}")


LENGTH_BINS = [(1, 6), (7, 9), (10, 12), (13, 15), (16, 99)]


def fig_by_length(rows, preds, out, name):
    """Exact match per equation length (LENGTH_BINS), one line per method: a pipeline whose
    symbols are each right with probability p gets a whole equation right with about p^length."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import save
    colors = ["#257de0", "#f47230", "#00b894"]                    # categorical slots 1-3, fixed order
    n = np.array([len(r["labels"]) for r in rows])
    bins = [(lo, hi) for lo, hi in LENGTH_BINS if ((n >= lo) & (n <= hi)).any()]
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for (label, P), c, m in zip(preds.items(), colors, "osD"):
        ok = np.array([list(p) == list(r["labels"]) for p, r in zip(P, rows)])
        ax.plot(x, [100 * ok[(n >= lo) & (n <= hi)].mean() for lo, hi in bins], marker=m, ms=4, lw=1.5,
                color=c, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([(f"{lo}-{hi}" if hi < 99 else f"{lo}+") + f"\n({((n >= lo) & (n <= hi)).sum()})"
                        for lo, hi in bins], fontsize=6.5)
    ax.set_xlabel("symbols per equation (equations)", fontsize=7)
    ax.set_ylabel("exact match (%)", fontsize=7)
    ax.set_ylim(0, 102)
    ax.grid(True, axis="y", color="0.9", lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    save(fig, Path(out), name)
