r"""train_crnn.py: stage 2 sequential model: train the CRNN with CTC, then read the equations.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE the driver of the sequential model (GPU if available)
READS     data/lines/{train,val[,test]}.npz (make_lines.py), data/meta.json, data/equations/<split>.jsonl,
          results/cnn.json + cnn.pt (stage-1 CNN from stage1/training/train.py, for --init stage1)
          results/stage2/tuning/best_crnn.json (tune_crnn.py, optional)
WRITES    results/stage2/<key>.pt|.json, results/stage2/ckpt/, results/stage2/curves/,
          results/stage2/methods_<split>.json, figures/stage2_table[_test].tex, stage2_macros[_test].tex,
          figures/fig_<key>_curves.png, fig_stage2_<key>.{pdf,png}, <key>_macros.tex (settings, size),
          fig_stage2_frames.{pdf,png} (per-frame output on one line), fig_stage2_compare.{pdf,png}
          (<key> = crnn for --init stage1, crnnscratch for --init scratch)
USED BY   the report
RUN       python src/stage2/training/train_crnn.py [--init stage1|scratch] [--load] [--test]
------------------------------------------------------------------------------

Same flow as the stage-1 train_net (stage1/training/train_loop.py), with CTC instead of
cross-entropy: Adam with weight decay, cosine learning rate, a checkpoint every epoch, and
the epoch with the lowest validation SYMBOL ERROR RATE (edit distance / symbols, greedy
decoding) is kept. The curves are saved in the stage-1 format (<run>_train_err.csv, ...),
so plotting.plot_training_curve draws them ("err" = symbol error rate).

Learning rate and structure (rnn_hidden, rnn_layers, width_pools) come from tune_crnn.py's
result if it exists (else crnn.DEFAULTS and --lr); --no-tuned ignores it.
--init stage1   the conv blocks start from the trained stage-1 CNN (results/cnn.pt), with its size
--init scratch  the same model with random weights (shows what reusing the CNN is worth)
Model selection uses the validation equations (val fonts), the same images the baseline is
scored on; --test reads the test-font equations once, for the final report.
"""
import argparse, copy, json, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import paths  # puts every src/stage*/<folder> on sys.path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from crnn import CRNN, DEFAULTS, greedy_decode, load_stage1, stage1_config
from data import load_meta
from eq_metrics import edit_distance, sequence_metrics
from eq_report import fig_compare, fig_preds, save_method, save_preds, stage2_results, write_macros, write_report
from lines import collate, get_line_loader
from make_equations import load_rows
from make_lines import load_lines
from metrics import group_map
from models import count_params
from plotting import plot_training_curve
from train_loop import device, get_model_name, set_seed


STRUCTURE = ("rnn_hidden", "rnn_layers", "width_pools", "dropout")


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--init", default="stage1", choices=["stage1", "scratch"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="used when there is no tuning result")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=360)
    ap.add_argument("--no-tuned", action="store_true", help="ignore results/stage2/tuning/best_crnn.json")
    ap.add_argument("--load", action="store_true", help="reuse results/stage2/<key>.pt instead of training")
    ap.add_argument("--test", action="store_true", help="test-font equations (final report only)")
    return ap.parse_args()


def tuned_config(a):
    """(structure, learning rate, source) from tune_crnn.py's result, or the defaults."""
    p = stage2_results(a.results) / "tuning" / "best_crnn.json"
    if a.no_tuned or not p.exists():
        return dict(DEFAULTS), a.lr, "defaults"
    t = json.loads(p.read_text(encoding="utf-8"))
    return dict(DEFAULTS, **t["structure"]), t["learning_rate"], str(p)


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


def save_state(path, state, tries=10):
    """Crash-safe checkpoint: write <path>.tmp, then rename it over <path> (never half a file).
    On Windows a sync client (OneDrive) or virus scanner can hold the old file for a moment, so the
    rename is retried; if it keeps failing, training goes on with a warning (the previous
    checkpoint stays valid) instead of crashing."""
    tmp = Path(path).with_suffix(".tmp")
    torch.save(state, tmp)
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.5 * (i + 1))
    print(f"warning: could not update {path} (file locked); keeping the previous checkpoint")
    return False


def train_crnn(net, train_lines, val_lines, mean, std, lr, bs, epochs, wd, run, out, save_ckpt=True,
               resume=False):
    """train_net (stage1/training/train_loop.py) for the CRNN: Adam + cosine schedule, CTC loss,
    keep the epoch with the lowest validation symbol error rate (its weights are loaded into
    net at the end). Checkpoints (save_ckpt) go to <out>/ckpt/, curves to <out>/curves/.
    Crash safety: after every epoch the full state (weights, optimizer, schedule, history, best
    weights) goes to <out>/ckpt/<run>_last.pt and the curves so far to <out>/curves/; with
    resume=True a run with the same name continues from that file.
    Returns (curve prefix, history dict of lists, seconds)."""
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True); (out / "curves").mkdir(parents=True, exist_ok=True)
    train_loader = get_line_loader(*train_lines, bs, mean, std, shuffle=True)
    val_loader = get_line_loader(*val_lines, bs, mean, std, shuffle=False)
    criterion = nn.CTCLoss(blank=net.blank, zero_infinity=True)
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    hist = {k: np.zeros(epochs) for k in ("train_err", "train_loss", "val_err", "val_loss")}
    start, best, best_state, first = time.time(), np.inf, None, 0
    last = out / "ckpt" / f"{run}_last.pt"
    curve = out / "curves" / get_model_name(run, bs, lr, epochs - 1)
    if resume and last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        if st["epochs"] == epochs and st["lr"] == lr and st["bs"] == bs:
            net.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            hist = {k: np.array(v) for k, v in st["hist"].items()}
            best, best_state, first = st["best"], st["best_state"], st["epoch"] + 1
            start -= st["elapsed"]
            print(f"{run}: resumed after epoch {first} of {epochs} ({last})")
        else:
            print(f"{run}: {last} is from different settings; starting over")
    elif resume:                    # older runs saved only the weights of each epoch: continue from the latest
        done = [e for e in range(epochs) if (out / "ckpt" / get_model_name(run, bs, lr, e)).exists()]
        if done and max(done) + 1 < epochs:                            # a finished run: train again (or --load)
            first = max(done) + 1
            net.load_state_dict(torch.load(out / "ckpt" / get_model_name(run, bs, lr, first - 1), map_location=device))
            for _ in range(first):
                scheduler.step()                                        # schedule as if those epochs had run
            for v in hist.values():
                v[:first] = np.nan                                      # not recorded: Adam state and curves restart
            print(f"{run}: resumed from the epoch-{first} weights (no optimizer state or history saved)")
    for epoch in range(first, epochs):
        hist["train_err"][epoch], hist["train_loss"][epoch], _ = run_epoch(net, train_loader, criterion, optimizer)
        scheduler.step()
        hist["val_err"][epoch], hist["val_loss"][epoch], _ = run_epoch(net, val_loader, criterion)
        print(f"Epoch {epoch + 1}: Train SER: {hist['train_err'][epoch]:.4f}, Train loss: "
              f"{hist['train_loss'][epoch]:.4f} | Validation SER: {hist['val_err'][epoch]:.4f}, "
              f"Validation loss: {hist['val_loss'][epoch]:.4f} ({time.time() - start:.0f}s)")
        if save_ckpt:
            torch.save(net.state_dict(), out / "ckpt" / get_model_name(run, bs, lr, epoch))
        if hist["val_err"][epoch] < best:
            best, best_state = hist["val_err"][epoch], copy.deepcopy(net.state_dict())
        for k, v in hist.items():                                      # curves so far (zeros = not run yet)
            np.savetxt(f"{curve}_{k}.csv", v)
        save_state(last, dict(epoch=epoch, epochs=epochs, lr=lr, bs=bs, model=net.state_dict(),
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              hist={k: v.tolist() for k, v in hist.items()}, best=best, best_state=best_state,
                              elapsed=time.time() - start))
    if best_state is not None:                                         # None only if nothing was left to run
        net.load_state_dict(best_state)
    return str(curve), {k: v.tolist() for k, v in hist.items()}, time.time() - start


def fig_frames(net, lines, mean, std, names, out, name="fig_stage2_frames", max_len=9):
    """How the CRNN reads a line (the first validation line of at most max_len symbols): the
    best class of every frame, runs of the same class drawn as one span (grey: blank), and the
    CTC output after merging repeats and dropping blanks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from plotting import COLOR, save
    BLUE = COLOR["cnn"]
    i = next(j for j, t in enumerate(lines[1]) if len(t) <= max_len)
    x, _, widths, _ = collate([(lines[0][i], lines[1][i])], mean, std)
    net.eval()
    with torch.no_grad():
        best = net(x.to(device))[:, 0].argmax(-1).cpu().numpy()
    T, s = int(net.frames(widths)[0]), net.stride
    best = best[:T]
    img = lines[0][i]
    h_img = 3.1 * img.shape[0] / img.shape[1]                       # image height (in) at its aspect ratio
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(3.2, h_img + 0.32), sharex=True,
                                 gridspec_kw=dict(height_ratios=[h_img, 0.12], hspace=0.05))
    a0.imshow(255 - img, cmap="gray", vmin=0, vmax=255, aspect="auto")
    a0.set_yticks([]); a0.tick_params(labelbottom=False)
    starts = np.r_[0, np.flatnonzero(best[1:] != best[:-1]) + 1]
    for t0, t1 in zip(starts, np.r_[starts[1:], T]):
        c = best[t0]
        blank = c == net.blank
        a1.add_patch(Rectangle((t0 * s, 0), (t1 - t0) * s, 1, color="0.85" if blank else BLUE, lw=0))
        if not blank:
            xc = (t0 + t1) * s / 2
            a0.axvline(xc, color=BLUE, lw=0.6, alpha=0.6)
            a1.text(xc, -0.5, names[c], ha="center", va="top", fontsize=6, family="monospace")
    a1.set_ylim(0, 1); a1.set_yticks([]); a1.set_xlim(0, img.shape[1])
    a1.set_xticks([])
    for a in (a0, a1):
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.17)
    save(fig, Path(out), name)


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
        net = CRNN(K, info["cnn_config"], **info["structure"]).to(device)
        net.load_state_dict(torch.load(pt, map_location=device))
        print(f"{key}: loaded {pt} ({info['structure']})")
    else:
        structure, lr, source = tuned_config(a)
        set_seed(a.seed)
        net = CRNN(K, cfg, **structure)
        n_loaded = load_stage1(net, a.results) if a.init == "stage1" else 0
        net.to(device)
        train_lines, val_lines = load_lines(a.data, "train"), load_lines(a.data, "val")
        print(f"{key}: CNN blocks {net.cnn_config} ({'stage-1 weights, ' + str(n_loaded) + ' tensors' if n_loaded else 'random init'}), "
              f"{structure}, lr {lr} (from {source}); {count_params(net):,} parameters; "
              f"{len(train_lines[0]):,} training lines, device {device}")
        curve, hist, elapsed = train_crnn(net, train_lines, val_lines, mean, std, lr, a.bs, a.epochs, a.wd,
                                          key, out)
        torch.save(net.state_dict(), pt)                                # best epoch
        info = dict(init=a.init, cnn_config=net.cnn_config, structure=structure, params=count_params(net),
                    best_epoch=int(np.argmin(hist["val_err"])) + 1, train_time_s=round(elapsed, 1),
                    config=dict(epochs=a.epochs, bs=a.bs, lr=lr, wd=a.wd, seed=a.seed, optimizer="Adam",
                                schedule="cosine", loss="CTC", decoding="greedy", tuned_from=source),
                    history=hist)
        js.write_text(json.dumps(info, indent=1), encoding="utf-8")
        plot_training_curve(curve, out=figs / f"fig_{key}_curves.png")
    P = key.capitalize()                                               # \CrnnLr, \CrnnscratchLr, ...
    st = info["structure"]
    write_macros(figs, f"{key}_macros", {
        P + "Params": f"{info['params']:,}".replace(",", "{,}"), P + "Lr": f"{info['config']['lr']:g}",
        P + "Hidden": st["rnn_hidden"], P + "Layers": st["rnn_layers"], P + "Stride": 2 ** st["width_pools"],
        P + "Dropout": st["dropout"], P + "Epochs": info["config"]["epochs"], P + "BestEpoch": info["best_epoch"],
        P + "TrainMin": f"{info['train_time_s'] / 60:.1f}"})

    # read the equations of the evaluation split (val, or test with --test)
    split = "test" if a.test else "val"
    lines = load_lines(a.data, split)
    _, _, pred = run_epoch(net, get_line_loader(*lines, a.bs, mean, std, shuffle=False),
                           nn.CTCLoss(blank=net.blank, zero_infinity=True))
    true = [t.tolist() for t in lines[1]]
    res = sequence_metrics(true, pred, G)
    label = "CRNN (stage-1 CNN init)" if a.init == "stage1" else "CRNN (from scratch)"
    save_method(a.results, split, key, label, dict(res, params=count_params(net)))
    print(f"{key} on {split}: symbol acc {res['symbol_acc']:.3f} | exact {res['exact_match']:.3f} "
          f"(merged {res['exact_match_merged']:.3f})")
    write_report(a.results, a.figures, split)
    rows = load_rows(a.data, split)
    fig_preds(a.data, rows, {"CRNN": pred}, names, figs, f"fig_stage2_{key}")
    save_preds(a.results, split, key, pred)
    fig_compare(a.data, a.results, a.figures, split, rows, names)
    if split == "val" and key == "crnn":
        fig_frames(net, lines, mean, std, names, figs)


if __name__ == "__main__":
    main()
