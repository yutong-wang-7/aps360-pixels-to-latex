r"""train_hw.py: stage 3: the stage-2 CRNN on handwritten lines (MathWriting): train, then read them.

PIPELINE  stage3/datagen/:   H1 mathwriting   (handwritten lines; reuses stage-2 make_lines)
          stage3/training/:  train_hw         (this file: the stage-2 CRNN on handwriting; also evaluates it)
THIS FILE the driver of the handwritten model (GPU if available)
READS     data/mathwriting/lines/{train,val[,test]}.npz (mathwriting.py), data/meta.json (classes,
          stage-1 pixel mean / std);
          --init printed: results/stage2/crnn.pt + crnn.json (the trained printed CRNN, stage 2)
          --init stage1:  results/cnn.pt + cnn.json (the stage-1 CNN) and
                          results/stage2/tuning/best_crnn.json (the stage-2 tuned structure / lr, optional)
          results/stage3/tuning/best_hw.json (tune_hw.py, optional): learning rate and training data per --init
WRITES    results/stage3/<key>.pt|.json, results/stage3/ckpt/, results/stage3/curves/,
          results/stage3/methods_<split>.json, results/stage3/preds_<split>_<key>.json,
          figures/stage3_table[_test].tex, figures/stage3_macros[_test].tex, figures/fig_stage3_<key>_curves.png,
          figures/fig_stage3_preds[_more][_test].{pdf,png} (2 / 10 lines), figures/stage3_<key>_macros.tex (settings),
          figures/stage3_confusions[_test].tex (hw_printed only)
          <key> = hw_printed | hw_stage1 | hw_scratch (by --init), hw_zeroshot (--epochs 0)
RUN       python src/stage3/training/train_hw.py [--init printed|stage1|scratch] [--epochs 15] [--load] [--test]
                                                     [--data-mix all|human] [--fresh]
------------------------------------------------------------------------------

Training is the stage-2 loop (train_crnn.train_crnn: Adam + cosine schedule, CTC, the epoch with
the lowest validation symbol error rate is kept); only the data and the starting weights change:
  --init printed   all weights from the printed CRNN (fine-tuning; structure fixed by that model)
  --init stage1    conv blocks from the stage-1 CNN, LSTM / output layer new (the stage-2 recipe)
  --init scratch   the same model with random weights
  --epochs 0       no training: the printed CRNN as it is (how far printed training carries)
  --data-mix       all: human-written + synthetic training lines; human: human-written only
Learning rate and data mix come from tune_hw.py's result for this --init if it exists (--no-tuned
ignores it; --lr / --data-mix override it), else LR_FINETUNE / the stage-2 tuned lr and "all".
Crash safety: training saves its full state every epoch (results/stage3/ckpt/<run>_last.pt) and a
rerun of the same command continues from it (--fresh starts over).
Model selection uses MathWriting's valid/ split (data/mathwriting/lines/val.npz, writers not in
train); --test reads its test/ split once, for the final report. Lines are standardized with the
stage-1 training pixel mean / std, as in stage 2.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np
import torch
import torch.nn as nn

from crnn import CRNN, load_stage1, stage1_config
from data import load_meta
from eq_metrics import sequence_metrics
from eq_report import write_macros
from lines import get_line_loader
from make_lines import load_lines
from metrics import group_map
from models import count_params
from plotting import plot_training_curve
from train_crnn import run_epoch, train_crnn, tuned_config
from train_loop import device, set_seed

LABELS = {"hw_zeroshot": "printed CRNN, no handwriting", "hw_scratch": "CRNN, random init",
          "hw_stage1": "CRNN, stage-1 CNN init", "hw_printed": "CRNN, printed-CRNN init (fine-tuned)"}
ORDER = ["hw_zeroshot", "hw_scratch", "hw_stage1", "hw_printed"]
MACRO = {"hw_zeroshot": "Zeroshot", "hw_scratch": "Scratch", "hw_stage1": "Stageone", "hw_printed": "Printed"}
LR_FINETUNE = 1e-3            # --init printed: lower than the tuned 3e-3 of training from the stage-1 CNN


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--hw", default="data/mathwriting", help="output folder of mathwriting.py")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--init", default="printed", choices=["printed", "stage1", "scratch"])
    ap.add_argument("--epochs", type=int, default=15, help="0: evaluate the printed CRNN without training")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 for printed, else the stage-2 tuned lr")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=360)
    ap.add_argument("--no-tuned", action="store_true", help="ignore the tuning results (stage 2 and stage 3)")
    ap.add_argument("--data-mix", choices=["all", "human"], default=None, help="default: tuned, else all")
    ap.add_argument("--fresh", action="store_true", help="do not resume an interrupted run")
    ap.add_argument("--load", action="store_true", help="reuse results/stage3/<key>.pt instead of training")
    ap.add_argument("--test", action="store_true", help="MathWriting test split (final report only)")
    a = ap.parse_args()
    if a.epochs == 0 and a.init != "printed":
        ap.error("--epochs 0 evaluates the printed CRNN: use it with --init printed")
    return a


def stage3_results(results):
    p = Path(results) / "stage3"
    p.mkdir(parents=True, exist_ok=True)
    return p


def tuned_hw(a):
    """(learning rate or None, data mix) for --init from results/stage3/tuning/best_hw.json, then
    overridden by --lr / --data-mix."""
    p = stage3_results(a.results) / "tuning" / "best_hw.json"
    t = {} if a.no_tuned or not p.exists() else json.loads(p.read_text(encoding="utf-8")).get(a.init, {})
    return a.lr or t.get("learning_rate"), a.data_mix or t.get("data", "all"), (str(p) if t else None)


def load_train(hw, mix):
    """Training lines of data/mathwriting: all, or only the human-written ones (train.jsonl 'source')."""
    lines, labels = load_lines(hw, "train")
    if mix == "all":
        return lines, labels
    src = [json.loads(l).get("source") for l in open(Path(hw) / "train.jsonl", encoding="utf-8")]
    if None in src:
        sys.exit("train.jsonl has no 'source' field: rerun src/stage3/datagen/mathwriting.py")
    keep = [i for i, s in enumerate(src) if s == "human"]
    return [lines[i] for i in keep], [labels[i] for i in keep]


def build(a, K, out):
    """(net, info) for --init / --epochs: the model, its starting weights, lr and structure."""
    lr_t, mix, tsrc = tuned_hw(a)
    a.lr, a.mix = lr_t, mix
    if a.init == "printed":
        p = Path(a.results) / "stage2" / "crnn.json"
        if not p.exists():
            sys.exit("--init printed needs the printed CRNN (results/stage2/crnn.pt): run src/stage2/training/train_crnn.py")
        src = json.loads(p.read_text(encoding="utf-8"))
        net = CRNN(K, src["cnn_config"], **src["structure"])
        net.load_state_dict(torch.load(p.with_suffix(".pt"), map_location="cpu"))
        return net, dict(structure=src["structure"], cnn_config=src["cnn_config"], lr=a.lr or LR_FINETUNE,
                         data_mix=mix, source="results/stage2/crnn.pt" + (f"; lr / data from {tsrc}" if tsrc else ""))
    cfg = stage1_config(a.results)
    if a.init == "stage1" and cfg is None:
        sys.exit("--init stage1 needs the stage-1 CNN (results/cnn.json, cnn.pt): run src/stage1/training/train.py")
    structure, lr, source = tuned_config(argparse.Namespace(results=a.results, no_tuned=a.no_tuned, lr=a.lr or 1e-3))
    set_seed(a.seed)
    net = CRNN(K, cfg, **structure)
    if a.init == "stage1":
        load_stage1(net, a.results)
    return net, dict(structure=structure, cnn_config=net.cnn_config, lr=a.lr or lr, data_mix=mix,
                     source=("stage-1 CNN, " if a.init == "stage1" else "random init, ") + f"settings from {source}"
                     + (f"; lr / data from {tsrc}" if tsrc else ""))


def save_method(out, split, key, res):
    path = out / f"methods_{split}.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allres[key] = dict(label=LABELS[key], **res)
    path.write_text(json.dumps(allres, indent=1), encoding="utf-8")
    return allres


def write_report(out, figs, split, allres):
    r"""figures/stage3_table[_test].tex and stage3_macros[_test].tex: every method evaluated on split.
    Macros \Hw<Method><Metric>, e.g. \HwPrintedExact, \HwTestZeroshotSymAcc, \HwStageoneExact (MACRO:
    TeX command names cannot contain digits)."""
    sfx, T = ("_test", "Test") if split == "test" else ("", "")
    keys = [k for k in ORDER if k in allres]
    rows = [f"{allres[k]['label']} & {100 * allres[k]['symbol_acc']:.1f} & {100 * allres[k]['exact_match']:.1f} & "
            f"{100 * allres[k]['exact_match_merged']:.1f} \\\\" for k in keys]
    (figs / f"stage3_table{sfx}.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nMethod & Symbol acc. & Exact & Exact (merged) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    m = {}
    for k in keys:
        P = "Hw" + T + MACRO[k]
        r = allres[k]
        m.update({P + "SymAcc": f"{100 * r['symbol_acc']:.1f}", P + "Exact": f"{100 * r['exact_match']:.1f}",
                  P + "ExactMerged": f"{100 * r['exact_match_merged']:.1f}"})
    if keys:
        r = allres[keys[0]]
        m.update({"Hw" + T + "Lines": f"{r['equations']:,}".replace(",", "{,}"),
                  "Hw" + T + "Symbols": f"{r['symbols']:,}".replace(",", "{,}")})
    write_macros(figs, f"stage3_macros{sfx}", m)


def confusions(true, pred, names, out, name, k=10):
    """figures/<name>.tex: the k most frequent one-for-one symbol substitutions (difflib alignment of
    each true / predicted sequence), as count / occurrences of the true symbol."""
    from collections import Counter
    from difflib import SequenceMatcher
    subs, occ = Counter(), Counter(c for t in true for c in t)
    for t, p in zip(true, pred):
        for op, i1, i2, j1, j2 in SequenceMatcher(None, t, list(p), autojunk=False).get_opcodes():
            if op == "replace" and i2 - i1 == j2 - j1:
                subs.update(zip(t[i1:i2], p[j1:j2]))
    tt = lambda c: r"\texttt{" + names[c].replace("\\", r"\textbackslash{}") + "}"
    rows = [f"{tt(a)} & {tt(b)} & {n}/{occ[a]} " + r"\\" for (a, b), n in subs.most_common(k)]
    head = [f"% {sum(subs.values())} substitutions in {len(true)} lines", r"\begin{tabular}{llr}", r"\toprule",
            r"True & Predicted & Count \\", r"\midrule"]
    (Path(out) / f"{name}.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}", ""]),
                                           encoding="utf-8")


SHORT = {"hw_zeroshot": "printed only", "hw_scratch": "random init", "hw_stage1": "stage-1 start",
         "hw_printed": "fine-tuned"}


def fig_preds(lines, true, preds, names, out, name, n=6, min_len=3, max_len=12, width=3.3):
    """The first n lines of min_len..max_len symbols (not hand-picked), each followed by the true
    sequence and every method's reading (red: wrong). Laid out in inches so that it fits one
    narrow column: image (0.3 in high, left-aligned), then one text row per reading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import save
    pick = [i for i, t in enumerate(true) if min_len <= len(t) <= max_len][:n]
    img_h, row_h, gap = 0.3, 0.1, 0.07
    H = len(pick) * (img_h + row_h * (len(preds) + 1) + gap)
    fig = plt.figure(figsize=(width, H))
    lab = max(len(s) for s in ["true"] + [SHORT[k] for k in preds])
    y = 0.0
    for i in pick:
        w = min(width, img_h * lines[i].shape[1] / lines[i].shape[0])
        ax = fig.add_axes([0, 1 - (y + img_h) / H, w / width, img_h / H])
        ax.imshow(255 - lines[i], cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.axis("off")
        y += img_h
        rows = [("true", true[i], "black")] + [
            (SHORT[k], p[i], "black" if list(p[i]) == list(true[i]) else "#c0392b") for k, p in preds.items()]
        for label, seq, col in rows:
            y += row_h
            fig.text(0, 1 - y / H, f"{label:<{lab}}  " + " ".join(names[c] for c in seq), fontsize=5.5,
                     family="monospace", color=col, va="bottom")
        y += gap
    save(fig, Path(out), name)


def main():
    a = get_args()
    key = "hw_zeroshot" if a.epochs == 0 else f"hw_{a.init}"
    out = stage3_results(a.results); figs = Path(a.figures); figs.mkdir(parents=True, exist_ok=True)
    meta = load_meta(a.data)
    names = [c["latex"] for c in meta["classes"]]; K = len(names)
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    G = group_map(names)
    pt, js = out / f"{key}.pt", out / f"{key}.json"

    if a.load:
        info = json.loads(js.read_text(encoding="utf-8"))
        net = CRNN(K, info["cnn_config"], **info["structure"])
        net.load_state_dict(torch.load(pt, map_location="cpu"))
        net.to(device)
        print(f"{key}: loaded {pt}")
    else:
        net, info = build(a, K, out)
        net.to(device)
        print(f"{key}: {info['source']}, {info['structure']}, lr {info['lr']}; {count_params(net):,} parameters, "
              f"device {device}")
        if a.epochs > 0:
            train_lines, val_lines = load_train(a.hw, info["data_mix"]), load_lines(a.hw, "val")
            print(f"{len(train_lines[0]):,} training lines ({info['data_mix']}), {len(val_lines[0]):,} validation lines")
            run = key + ("_human" if info["data_mix"] == "human" else "")   # checkpoint name: settings differ
            curve, hist, elapsed = train_crnn(net, train_lines, val_lines, mean, std, info["lr"], a.bs, a.epochs,
                                              a.wd, run, out, resume=not a.fresh)
            plot_training_curve(curve, out=figs / f"fig_stage3_{key}_curves.png")
            info.update(best_epoch=int(np.nanargmin(hist["val_err"])) + 1, train_time_s=round(elapsed, 1),
                        history=hist)
        info.update(init=a.init, params=count_params(net),
                    config=dict(epochs=a.epochs, bs=a.bs, lr=info["lr"], wd=a.wd, seed=a.seed, optimizer="Adam",
                                schedule="cosine", loss="CTC", decoding="greedy", data_mix=info.get("data_mix")))
        torch.save(net.state_dict(), pt)
        js.write_text(json.dumps(info, indent=1), encoding="utf-8")
    P = "Hw" + MACRO[key]                                              # settings: \HwPrintedLr, \HwPrintedEpochs, ...
    write_macros(figs, f"stage3_{key}_macros", {
        P + "Lr": f"{info['config']['lr']:g}", P + "Epochs": info["config"]["epochs"],
        P + "BestEpoch": info.get("best_epoch", 0), P + "TrainMin": f"{info.get('train_time_s', 0) / 60:.0f}",
        P + "Params": f"{info['params']:,}".replace(",", "{,}")})

    split = "test" if a.test else "val"
    lines = load_lines(a.hw, split)
    _, _, pred = run_epoch(net, get_line_loader(*lines, a.bs, mean, std, shuffle=False),
                           nn.CTCLoss(blank=net.blank, zero_infinity=True))
    true = [t.tolist() for t in lines[1]]
    res = sequence_metrics(true, pred, G)
    print(f"{key} on handwritten {split}: symbol acc {res['symbol_acc']:.3f} | exact {res['exact_match']:.3f} "
          f"(merged {res['exact_match_merged']:.3f})")
    (out / f"preds_{split}_{key}.json").write_text(json.dumps([list(map(int, p)) for p in pred]), encoding="utf-8")
    allres = save_method(out, split, key, dict(res, params=count_params(net)))
    write_report(out, figs, split, allres)
    preds = {k: json.loads((out / f"preds_{split}_{k}.json").read_text(encoding="utf-8"))
             for k in ORDER if k in allres and (out / f"preds_{split}_{k}.json").exists()}
    sfx = "_test" if a.test else ""
    fig_preds(lines[0], true, preds, names, figs, "fig_stage3_preds" + sfx, n=2)            # main text
    fig_preds(lines[0], true, preds, names, figs, "fig_stage3_preds_more" + sfx, n=10)      # appendix
    if key == "hw_printed":
        confusions(true, pred, names, figs, "stage3_confusions" + ("_test" if a.test else ""))


if __name__ == "__main__":
    main()
