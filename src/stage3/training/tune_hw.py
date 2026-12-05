r"""tune_hw.py: stage 3 (optional), grid search for training the CRNN on handwriting.

PIPELINE  stage3/datagen/:   H1 mathwriting
          stage3/training/:  [tune_hw] -> train_hw (the stage-2 CRNN on handwriting; also evaluates it)
THIS FILE optional, before train_hw.py (GPU; ~1-2 h for the full grid)
READS     data/mathwriting/lines/{train,val}.npz + train.jsonl (mathwriting.py), data/meta.json,
          results/stage2/crnn.pt + crnn.json (printed CRNN), results/cnn.pt + cnn.json (stage-1 CNN),
          results/stage2/tuning/best_crnn.json (structure for --init stage1, optional)
WRITES    results/stage3/tuning/grid_hw.json    every finished setting with its curves (after each one)
          results/stage3/tuning/best_hw.json    best learning rate and data mix per init (train_hw.py uses it)
          results/stage3/tuning/ckpt/           per-setting state for resuming an interrupted setting
          figures/stage3_tuning_table.tex, figures/stage3_tuning_macros.tex (\HwTuneN, \HwTuneEpochs, ...)
USED BY   training/train_hw.py, the report
RUN       python src/stage3/training/tune_hw.py [--epochs 4] [--train-frac 0.3] [--plot-only]
------------------------------------------------------------------------------

Same protocol as the stage-2 search (stage2/training/tune_crnn.py): every combination of GRID is
trained for --epochs from the same starting weights on the same random --train-frac of the
training lines and scored by its lowest validation symbol error rate (MathWriting valid/).
Searched:
  init           printed: fine-tune the whole printed CRNN (stage 2); stage1: the stage-2 recipe
                 (conv blocks from the stage-1 CNN, new LSTM, stage-2 tuned structure)
  learning_rate  Adam step size (cosine schedule to 0 over the run)
  data           all: human-written + synthetic lines of the sample; human: only the human-written
                 ones (does MathWriting's synthetic ink help?)
Crash safety: grid_hw.json is rewritten after every setting and finished settings are skipped
on a rerun; an interrupted setting continues from its last epoch. Test data is never used here.
"""
import argparse, itertools, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np

from data import load_meta
from eq_report import write_macros
from make_lines import load_lines
from models import count_params
from train_crnn import train_crnn
from train_hw import build, stage3_results
from train_loop import device

GRID = dict(init=["printed", "stage1"], learning_rate=[3e-4, 1e-3, 3e-3], data=["all", "human"])   # 12 settings
BATCH_SIZE, WEIGHT_DECAY, SEED = 32, 1e-4, 360


def tag(c):
    return f"hw_{c['init']}_lr{c['learning_rate']:g}_{c['data']}"


def run(c, K, all_lines, sample, src, val_lines, mean, std, epochs, out, results):
    """Train one setting; return its record for grid_hw.json."""
    a = argparse.Namespace(init=c["init"], lr=c["learning_rate"], data_mix=c["data"], results=results,
                           no_tuned=True, seed=SEED)
    net, info = build(a, K, out)
    net.to(device)
    idx = [i for i in sample if c["data"] == "all" or src[i] == "human"]
    train = ([all_lines[0][i] for i in idx], [all_lines[1][i] for i in idx])
    print(f"\n{tag(c)}: {count_params(net):,} parameters, {len(idx):,} training lines")
    _, hist, elapsed = train_crnn(net, train, val_lines, mean, std, c["learning_rate"], BATCH_SIZE, epochs,
                                  WEIGHT_DECAY, tag(c), out, save_ckpt=False, resume=True)
    best = int(np.nanargmin(hist["val_err"]))
    print(f"  best val symbol error rate {hist['val_err'][best]:.4f} (epoch {best + 1}), {elapsed:.0f}s")
    return dict(config=c, lines=len(idx), params=count_params(net), best_epoch=best + 1,
                best_val_err=float(hist["val_err"][best]), time_s=round(elapsed, 1), history=hist)


def write_outputs(runs, epochs, train_frac, out, figs):
    """best_hw.json (best per init), grid_hw.json, the table and the macros."""
    best = {}
    for r in runs:
        i = r["config"]["init"]
        if i not in best or r["best_val_err"] < best[i]["best_val_err"]:
            best[i] = r
    (out / "best_hw.json").write_text(json.dumps(
        {i: dict(learning_rate=r["config"]["learning_rate"], data=r["config"]["data"],
                 best_val_err=r["best_val_err"]) for i, r in best.items()}, indent=1), encoding="utf-8")
    (out / "grid_hw.json").write_text(json.dumps(dict(epochs=epochs, train_frac=train_frac, runs=runs), indent=1),
                                      encoding="utf-8")
    name = {"printed": "fine-tune printed CRNN", "stage1": "from stage-1 CNN"}
    rows = []
    for r in sorted(runs, key=lambda r: (r["config"]["init"] != "printed", r["best_val_err"])):
        c = r["config"]
        acc = f"{100 * (1 - r['best_val_err']):.1f}"
        if best.get(c["init"]) is r:
            acc = f"\\textbf{{{acc}}}"
        lines = f"{r['lines']:,}".replace(",", "{,}")
        rows.append(f"{name[c['init']]} & {c['learning_rate']:g} & {c['data']} & {lines} & {r['best_epoch']} & "
                    f"{acc} \\\\")
    (Path(figs) / "stage3_tuning_table.tex").write_text(
        "\\begin{tabular}{llllrr}\n\\toprule\nStart & lr & Data & Lines & Best epoch & Val symbol acc \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    n_all = int(np.prod([len(v) for v in GRID.values()]))
    write_macros(figs, "stage3_tuning_macros", {"HwTuneN": len(runs), "HwTuneGrid": n_all, "HwTuneEpochs": epochs,
                                                "HwTuneFrac": f"{100 * train_frac:.0f}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--hw", default="data/mathwriting")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.3)
    ap.add_argument("--plot-only", action="store_true", help="redo table / macros / best from grid_hw.json")
    a = ap.parse_args()
    out = stage3_results(a.results) / "tuning"; out.mkdir(parents=True, exist_ok=True)
    figs = Path(a.figures); figs.mkdir(parents=True, exist_ok=True)
    grid_path = out / "grid_hw.json"
    old = json.loads(grid_path.read_text(encoding="utf-8")) if grid_path.exists() else None
    if a.plot_only:
        write_outputs(old["runs"], old["epochs"], old["train_frac"], out, figs)
        return
    runs = old["runs"] if old and old["epochs"] == a.epochs and old["train_frac"] == a.train_frac else []
    done = {tag(r["config"]) for r in runs}

    meta = load_meta(a.data)
    K = len(meta["classes"])
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    all_lines = load_lines(a.hw, "train")
    src = [json.loads(l).get("source") for l in open(Path(a.hw) / "train.jsonl", encoding="utf-8")]
    if None in src:
        sys.exit("train.jsonl has no 'source' field: rerun src/stage3/datagen/mathwriting.py")
    val_lines = load_lines(a.hw, "val")
    n = len(src)
    sample = np.sort(np.random.default_rng(SEED).choice(n, int(a.train_frac * n), replace=False)).tolist()
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f"{len(configs)} settings ({len(done)} already done), {a.epochs} epochs on {len(sample):,} of {n:,} "
          f"training lines ({sum(src[i] == 'human' for i in sample):,} human-written), device {device}")
    for c in configs:
        if tag(c) in done:
            continue
        runs.append(run(c, K, all_lines, sample, src, val_lines, mean, std, a.epochs, out, a.results))
        write_outputs(runs, a.epochs, a.train_frac, out, figs)              # saved after every setting
    write_outputs(runs, a.epochs, a.train_frac, out, figs)
    for i, b in json.loads((out / "best_hw.json").read_text(encoding="utf-8")).items():
        print(f"best for {i}: lr {b['learning_rate']:g}, data {b['data']} (val symbol error {b['best_val_err']:.4f})")


if __name__ == "__main__":
    main()
