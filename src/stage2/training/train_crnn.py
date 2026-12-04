r"""train_crnn.py: stage 2 sequential model: train the CRNN with CTC, then read the equations.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE the driver of the sequential model (GPU if available)
READS     data/lines/{train,val[,test]}.npz (make_lines.py), data/meta.json, data/equations/<split>.jsonl,
          results/cnn.json + cnn.pt (stage-1 CNN from stage1/training/train.py, for --init stage1)
WRITES    results/stage2/<key>.pt|.json, results/stage2/ckpt/, results/stage2/curves/,
          results/stage2/methods_<split>.json, figures/stage2_table[_test].tex, stage2_macros[_test].tex,
          figures/fig_<key>_curves.png, fig_stage2_<key>.{pdf,png}
          (<key> = crnn for --init stage1, crnnscratch for --init scratch)
USED BY   the report
RUN       python src/stage2/training/train_crnn.py [--init stage1|scratch] [--load] [--test]
------------------------------------------------------------------------------

Same flow as the stage-1 train_net (stage1/training/train_loop.py), with CTC instead of
cross-entropy: Adam with weight decay, cosine learning rate, a checkpoint every epoch, and
the epoch with the lowest validation SYMBOL ERROR RATE (edit distance / symbols, greedy
decoding) is kept. The curves are saved in the stage-1 format (<run>_train_err.csv, ...),
so plotting.plot_training_curve draws them ("err" = symbol error rate).

--init stage1   the conv blocks start from the trained stage-1 CNN (results/cnn.pt), with its size
--init scratch  the same model with random weights (shows what reusing the CNN is worth)
Model selection uses the validation equations (val fonts), the same images the baseline is
scored on; --test reads the test-font equations once, for the final report.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from crnn import CRNN, greedy_decode, load_stage1, stage1_config
from data import load_meta
from eq_metrics import edit_distance, sequence_metrics
from eq_report import fig_preds, save_method, stage2_results, write_report
from lines import get_line_loader
from make_equations import load_rows
from make_lines import load_lines
from metrics import group_map
from models import count_params
from plotting import plot_training_curve
from train_loop import device, get_model_name, load_curves, set_seed


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--init", default="stage1", choices=["stage1", "scratch"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--rnn-hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=360)
    ap.add_argument("--load", action="store_true", help="reuse results/stage2/<key>.pt instead of training")
    ap.add_argument("--test", action="store_true", help="test-font equations (final report only)")
    return ap.parse_args()


def run_epoch(net, loader, criterion, optimizer=None):
    """One pass over a loader (training if an optimizer is given).
    Returns (symbol error rate, mean loss, decoded sequences in loader order)."""
    net.train() if optimizer is not None else net.eval()
    total_loss, total_edits, total_syms, preds = 0.0, 0, 0, []
    with torch.set_grad_enabled(optimizer is not None):
        for i, (x, targets, widths, target_lengths) in enumerate(loader):
            x, targets = x.to(device), targets.to(device)
            frames = net.frames(widths)
            logp = net(x)
            loss = criterion(logp, targets, frames, target_lengths)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)        # LSTMs: avoid rare exploding steps
                optimizer.step()
            total_loss += loss.item()
            dec = greedy_decode(logp.detach(), frames, net.blank)
            true = np.split(targets.cpu().numpy(), np.cumsum(target_lengths.numpy())[:-1])
            total_edits += sum(edit_distance(p, t.tolist()) for p, t in zip(dec, true))
            total_syms += int(target_lengths.sum())
            preds += dec
    return total_edits / total_syms, total_loss / (i + 1), preds


def train_crnn(net, train_lines, val_lines, mean, std, a, key, out):
    """train_net (stage1/training/train_loop.py) for the CRNN. Returns (best checkpoint, curve prefix, seconds)."""
    ckpt_dir = out / "ckpt"; ckpt_dir.mkdir(exist_ok=True)
    curve_dir = out / "curves"; curve_dir.mkdir(exist_ok=True)
    train_loader = get_line_loader(*train_lines, a.bs, mean, std, shuffle=True)
    val_loader = get_line_loader(*val_lines, a.bs, mean, std, shuffle=False)
    criterion = nn.CTCLoss(blank=net.blank, zero_infinity=True)
    optimizer = optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    hist = {k: np.zeros(a.epochs) for k in ("train_err", "train_loss", "val_err", "val_loss")}
    start, best, best_path = time.time(), np.inf, None
    for epoch in range(a.epochs):
        hist["train_err"][epoch], hist["train_loss"][epoch], _ = run_epoch(net, train_loader, criterion, optimizer)
        scheduler.step()
        hist["val_err"][epoch], hist["val_loss"][epoch], _ = run_epoch(net, val_loader, criterion)
        print(f"Epoch {epoch + 1}: Train SER: {hist['train_err'][epoch]:.4f}, Train loss: "
              f"{hist['train_loss'][epoch]:.4f} | Validation SER: {hist['val_err'][epoch]:.4f}, "
              f"Validation loss: {hist['val_loss'][epoch]:.4f} ({time.time() - start:.0f}s)")
        path = ckpt_dir / get_model_name(key, a.bs, a.lr, epoch)
        torch.save(net.state_dict(), path)
        if hist["val_err"][epoch] < best:
            best, best_path = hist["val_err"][epoch], path
    curve = curve_dir / get_model_name(key, a.bs, a.lr, a.epochs - 1)
    for k, v in hist.items():
        np.savetxt(f"{curve}_{k}.csv", v)
    return best_path, str(curve), time.time() - start


def main():
    a = get_args()
    key = "crnn" if a.init == "stage1" else "crnnscratch"
    out = stage2_results(a.results); figs = Path(a.figures); figs.mkdir(parents=True, exist_ok=True)
    meta = load_meta(a.data)
    names = [c["latex"] for c in meta["classes"]]; K = len(names)
    mean, std = meta["splits"]["train"]["pixel_mean"], meta["splits"]["train"]["pixel_std"]
    G = group_map(names)

    cfg = stage1_config(a.results)
    if a.init == "stage1" and cfg is None:
        sys.exit("--init stage1 needs the stage-1 CNN (results/cnn.json, cnn.pt): run src/stage1/training/train.py")
    pt, js = out / f"{key}.pt", out / f"{key}.json"
    if a.load:
        info = json.loads(js.read_text(encoding="utf-8"))
        net = CRNN(K, info["cnn_config"], rnn_hidden=info["rnn_hidden"]).to(device)
        net.load_state_dict(torch.load(pt, map_location=device))
        print(f"{key}: loaded {pt}")
    else:
        set_seed(a.seed)
        net = CRNN(K, cfg, rnn_hidden=a.rnn_hidden)
        n_loaded = load_stage1(net, a.results) if a.init == "stage1" else 0
        net.to(device)
        train_lines, val_lines = load_lines(a.data, "train"), load_lines(a.data, "val")
        print(f"{key}: CNN blocks {net.cnn_config} ({'stage-1 weights, ' + str(n_loaded) + ' tensors' if n_loaded else 'random init'}), "
              f"BiLSTM {a.rnn_hidden}; {count_params(net):,} parameters; {len(train_lines[0]):,} training lines, "
              f"device {device}")
        best_path, curve, elapsed = train_crnn(net, train_lines, val_lines, mean, std, a, key, out)
        net.load_state_dict(torch.load(best_path, map_location=device))
        shutil.copy(best_path, pt)
        hist = load_curves(curve)
        info = dict(init=a.init, cnn_config=net.cnn_config, rnn_hidden=a.rnn_hidden, params=count_params(net),
                    best_epoch=int(np.argmin(hist["val_err"])) + 1, train_time_s=round(elapsed, 1),
                    config=dict(epochs=a.epochs, bs=a.bs, lr=a.lr, wd=a.wd, seed=a.seed, optimizer="Adam",
                                schedule="cosine", loss="CTC", decoding="greedy"),
                    history=hist)
        js.write_text(json.dumps(info, indent=1), encoding="utf-8")
        plot_training_curve(curve, out=figs / f"fig_{key}_curves.png")

    # read the equations of the evaluation split (val, or test with --test)
    split = "test" if a.test else "val"
    lines = load_lines(a.data, split)
    _, _, pred = run_epoch(net, get_line_loader(*lines, a.bs, mean, std, shuffle=False),
                           nn.CTCLoss(blank=net.blank, zero_infinity=True))
    true = [t.tolist() for t in lines[1]]
    res = sequence_metrics(true, pred, G)
    label = "CRNN (stage-1 CNN init)" if a.init == "stage1" else "CRNN (from scratch)"
    save_method(a.results, split, key, label, res)
    print(f"{key} on {split}: symbol acc {res['symbol_acc']:.3f} | exact {res['exact_match']:.3f} "
          f"(merged {res['exact_match_merged']:.3f})")
    write_report(a.results, a.figures, split)
    fig_preds(a.data, load_rows(a.data, split), {"CRNN": pred}, names, figs, f"fig_stage2_{key}")


if __name__ == "__main__":
    main()
