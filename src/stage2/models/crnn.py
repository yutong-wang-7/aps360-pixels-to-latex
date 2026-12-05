r"""crnn.py: the sequential model: stage-1 CNN blocks -> bidirectional LSTM -> CTC.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: CRNN model, loading the stage-1 CNN weights, greedy CTC decoding
READS     results/cnn.json + cnn.pt (stage 1, only with load_stage1)
WRITES    nothing
USED BY   training/train_crnn.py
RUN       not run directly
------------------------------------------------------------------------------

Instead of cutting the equation into symbols, the CRNN reads the whole line image
(1 x 48 x W, standardized like the stage-1 images) and outputs one score vector per
column position; CTC (connectionist temporal classification) trains it from the label
sequence alone, without symbol boxes.

  encoder  the stage-1 CNN's conv blocks (conv 3x3 -> batch norm -> ReLU -> max pool), built
           by models.build_model with the same size, so the stage-1 weights can be loaded.
           The first width_pools pools halve height and width, the others only the height:
           48 x W -> (48 / 2^layers) x W / 2^width_pools, e.g. one frame per 4 pixel columns.
  sequence the frame's features (channels x remaining height) -> rnn_layers bidirectional LSTM
           layers, so each frame sees the whole line (context: neighbours, relative size).
Structure (rnn_hidden, rnn_layers, width_pools) and learning rate: training/tune_crnn.py.
  output   linear -> K + 1 scores per frame (the K classes + the CTC "blank"), log-softmax.
  decoding greedy: best class per frame, merge repeats, drop blanks.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from make_lines import LINE_H
from models import build_model
from train_loop import device

DEFAULTS = dict(rnn_hidden=128, rnn_layers=2, width_pools=2, dropout=0.3)   # before tuning


class CRNN(nn.Module):
    def __init__(self, num_classes, cnn_config=None, rnn_hidden=128, rnn_layers=2, width_pools=2,
                 dropout=0.3):
        super(CRNN, self).__init__()
        self.name = "crnn"
        cnn, cfg = build_model("cnn", num_classes, cnn_config)      # stage-1 CNN; its FC layers are not used
        self.cnn_config = cfg
        self.num_layers = L = cfg["num_layers"]
        for i in range(1, L + 1):                                   # same names as the stage-1 CNN
            setattr(self, f"conv{i}", getattr(cnn, f"conv{i}"))
            setattr(self, f"bn{i}", getattr(cnn, f"bn{i}"))
        assert 0 <= width_pools <= L
        self.width_pools = width_pools
        self.pools = nn.ModuleList([nn.MaxPool2d(2, 2) if i < width_pools else nn.MaxPool2d((2, 1), (2, 1))
                                    for i in range(L)])
        h = LINE_H // 2 ** L
        assert h >= 1, f"{L} conv blocks shrink a {LINE_H}-px line to nothing"
        C = cfg["channels"] * 2 ** (L - 1)
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.LSTM(C * h, rnn_hidden, rnn_layers, bidirectional=True,
                           dropout=dropout if rnn_layers > 1 else 0)
        self.fc = nn.Linear(2 * rnn_hidden, num_classes + 1)
        self.blank = num_classes                                    # CTC blank = last index
        self.stride = 2 ** width_pools

    def frames(self, widths):
        """Number of output frames for lines of the given pixel widths."""
        for _ in range(self.width_pools):
            widths = widths // 2
        return widths

    def forward(self, x):
        for i in range(1, self.num_layers + 1):
            conv, bn = getattr(self, f"conv{i}"), getattr(self, f"bn{i}")
            x = self.pools[i - 1](F.relu(bn(conv(x))))
        B, C, h, T = x.shape
        x = x.permute(3, 0, 1, 2).reshape(T, B, C * h)              # one feature vector per column
        x, _ = self.rnn(self.drop(x))
        return F.log_softmax(self.fc(self.drop(x)), -1)             # (T, B, K + 1)


def stage1_config(results):
    """Size of the trained stage-1 CNN (results/cnn.json), or None if it has not been trained."""
    p = Path(results) / "cnn.json"
    return json.loads(p.read_text(encoding="utf-8")).get("model_config") if p.exists() else None


def load_stage1(net, results):
    """Copy the trained stage-1 CNN's conv / batch-norm weights (results/cnn.pt) into net."""
    sd = torch.load(Path(results) / "cnn.pt", map_location=device)
    keep = {k: v for k, v in sd.items() if k.startswith(("conv", "bn"))}
    missing, unexpected = net.load_state_dict(keep, strict=False)
    assert not unexpected and all(k.startswith(("rnn", "fc")) for k in missing), (missing, unexpected)
    return len(keep)


def greedy_decode(logp, frames, blank):
    """(T, B, K + 1) log-probs -> list of class-id lists: best class per frame, repeats
    merged, blanks dropped; only the first frames[b] frames of line b are real."""
    best = logp.argmax(-1).T.cpu().numpy()
    out = []
    for s, n in zip(best, np.asarray(frames)):
        s = s[:n]
        keep = np.r_[True, s[1:] != s[:-1]] & (s != blank)
        out.append(s[keep].tolist())
    return out
