r"""tune_crnn.py: stage 2 (optional), grid search over the CRNN's learning rate and structure.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   [tune_crnn] -> train_crnn (CRNN + CTC; also evaluates it)
THIS FILE optional, before train_crnn.py (GPU; ~1 h for the full grid)
READS     data/lines/{train,val}.npz, data/meta.json, results/cnn.json + cnn.pt (stage-1 CNN)
WRITES    results/stage2/tuning/best_crnn.json   best setting (train_crnn.py uses it)
          results/stage2/tuning/grid_crnn.json   every setting with its curves
          figures/stage2_tuning_table.tex, figures/fig_stage2_tuning.{pdf,png}, crnn_tuning_macros.tex
USED BY   training/train_crnn.py, the report
RUN       python src/stage2/training/tune_crnn.py [--epochs 8] [--train-frac 0.3] [--plot-only]
------------------------------------------------------------------------------

Same protocol as the stage-1 search (stage1/training/tune.py): every combination of GRID is
trained for --epochs on the same random --train-frac of the training lines, starting from the
stage-1 CNN (the encoder's size is fixed by it), and scored by its lowest validation symbol error
rate (edit distance / symbols on the 500 validation equations). Searched:
  learning_rate  Adam step size (cosine schedule to 0 over the run)
  rnn_hidden     units per direction of each bidirectional LSTM layer
  rnn_layers     number of LSTM layers (1: little context; 2: more)
  width_pools    how many of the CNN's pools also halve the width: frame stride 2 / 4 / 8 px
                 (a symbol is ~29 px wide on average: about 14 / 7 / 3.6 frames per symbol)
Test data is never used here.
"""
import argparse, itertools, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np

from crnn import CRNN, DEFAULTS, load_stage1, stage1_config
from data import load_meta
from eq_report import stage2_results, tuning_table, write_macros
from make_lines import load_lines
from models import count_params
from train_crnn import train_crnn
from train_loop import device, set_seed

GRID = dict(learning_rate=[3e-4, 1e-3, 3e-3], rnn_hidden=[64, 128, 256], rnn_layers=[1, 2],
            width_pools=[1, 2, 3])                        # 3 x 3 x 2 x 3 = 54 settings
BATCH_SIZE, WEIGHT_DECAY, SEED = 32, 1e-4, 360


def run(config, K, cnn_cfg, train_lines, val_lines, mean, std, epochs, out, results):
    """Train one setting from the stage-1 CNN; return its record for grid_crnn.json."""
    lr = config["learning_rate"]
    structure = dict(DEFAULTS, **{k: v for k, v in config.items() if k != "learning_rate"})
    set_seed(SEED)
    net = CRNN(K, cnn_cfg, **structure)
    load_stage1(net, results)
    net.to(device)
    print(f"\ncrnn {config}: {count_params(net):,} parameters")
    tag = "crnn_" + "_".join(f"{k}{v}" for k, v in structure.items())
    _, hist, elapsed = train_crnn(net, train_lines, val_lines, mean, std, lr, BATCH_SIZE, epochs, WEIGHT_DECAY,
                                  tag, out, save_ckpt=False)
    best = int(np.argmin(hist["val_err"]))
    print(f"  best val symbol error rate {hist['val_err'][best]:.4f} (epoch {best + 1}), {elapsed:.0f}s")
    return dict(config=config, params=count_params(net), best_epoch=best + 1,
                best_val_err=float(hist["val_err"][best]), score=float(hist["val_err"][best]),
                train_time_s=round(elapsed, 1), history=hist)


def fig_effects(runs, out, name="fig_stage2_tuning", selected=None):
    """Every setting of the search: best validation symbol error rate (log scale) against the
    frame stride, one panel per learning rate, colour = LSTM width, line style = LSTM depth;
    the selected setting circled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import save
    hues = dict(zip(GRID["rnn_hidden"], ["#257de0", "#f47230", "#00b894"]))   # categorical slots 1-3
    styles = {1: ("-", "o"), 2: ("--", "s")}
    lrs = GRID["learning_rate"]
    fig, axes = plt.subplots(1, len(lrs), figsize=(6.4, 2.0), sharey=True)
    for ax, lr in zip(axes, lrs):
        for h in GRID["rnn_hidden"]:
            for L in GRID["rnn_layers"]:
                pts = sorted((2 ** r["config"]["width_pools"], 100 * r["score"]) for r in runs
                             if r["config"]["learning_rate"] == lr and r["config"]["rnn_hidden"] == h
                             and r["config"]["rnn_layers"] == L)
                ls, mk = styles[L]
                ax.plot(*zip(*pts), ls=ls, marker=mk, ms=3.5, lw=1.2, color=hues[h],
                        label=f"LSTM {h}, {L} layer{'s' if L > 1 else ''}")
        if selected is not None and selected["config"]["learning_rate"] == lr:
            ax.plot(2 ** selected["config"]["width_pools"], 100 * selected["score"], "o", ms=9, mfc="none",
                    mec="black", mew=0.8)
            ax.annotate("selected", (2 ** selected["config"]["width_pools"], 100 * selected["score"]),
                        xytext=(7, 5), textcoords="offset points", fontsize=6.5)
        ax.set_yscale("log"); ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8]); ax.set_xticklabels(["2", "4", "8"])
        ax.set_title(f"learning rate {lr:g}", fontsize=7.5)
        ax.set_xlabel("frame stride (px)", fontsize=7)
        ax.grid(True, which="major", color="0.9", lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("val symbol error (%)", fontsize=7)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.08),
               handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    save(fig, Path(out), name)


def write_outputs(runs, epochs, train_frac, out, figs):
    best = min(runs, key=lambda r: (r["score"], r["params"]))
    structure = {k: v for k, v in best["config"].items() if k != "learning_rate"}
    print(f"\nbest crnn: {best['config']} (val symbol error rate {best['score']:.4f})")
    (out / "best_crnn.json").write_text(json.dumps(dict(learning_rate=best["config"]["learning_rate"],
                                                        structure=structure, val_err=best["score"]), indent=1))
    (out / "grid_crnn.json").write_text(json.dumps(dict(epochs=epochs, train_frac=train_frac, runs=runs),
                                                   indent=1))
    tuning_table({"crnn": runs}, figs, "stage2_tuning_table", "Val symbol acc")
    fig_effects(runs, figs, selected=best)
    write_macros(figs, "crnn_tuning_macros", dict(CrnnTuneN=len(runs), CrnnTuneEpochs=epochs,
                                                   CrnnTuneFrac=round(100 * train_frac)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--train-frac", type=float, default=0.3)
    ap.add_argument("--plot-only", action="store_true", help="redo table / figure / macros from grid_crnn.json")
    a = ap.parse_args()
    out = stage2_results(a.results) / "tuning"; out.mkdir(parents=True, exist_ok=True)
    figs = Path(a.figures); figs.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        g = json.loads((out / "grid_crnn.json").read_text())
        return write_outputs(g["runs"], g["epochs"], g["train_frac"], out, figs)

    meta = load_meta(a.data)
    K = len(meta["classes"])
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    cnn_cfg = stage1_config(a.results)
    if cnn_cfg is None:
        sys.exit("needs the stage-1 CNN (results/cnn.json, cnn.pt): run src/stage1/training/train.py")

    # the same random fraction of the training lines for every setting
    lines, labels = load_lines(a.data, "train")
    idx = np.sort(np.random.default_rng(SEED).permutation(len(lines))[:int(a.train_frac * len(lines))])
    train_lines = ([lines[i] for i in idx], [labels[i] for i in idx])
    val_lines = load_lines(a.data, "val")
    print(f"{len(idx):,} training lines ({a.train_frac:.0%}), {len(val_lines[0])} validation lines, "
          f"{a.epochs} epochs per setting")

    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    runs = [run(c, K, cnn_cfg, train_lines, val_lines, mean, std, a.epochs, out, a.results) for c in configs]
    write_outputs(runs, a.epochs, a.train_frac, out, figs)


if __name__ == "__main__":
    main()
