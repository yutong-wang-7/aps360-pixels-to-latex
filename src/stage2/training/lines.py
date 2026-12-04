r"""lines.py: equation lines as PyTorch batches for the CRNN.

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: dataset + loader of variable-width lines
READS     data/lines/<split>.npz (through make_lines.load_lines)
WRITES    nothing
USED BY   training/train_crnn.py
RUN       not run directly
------------------------------------------------------------------------------

A batch is (x, targets, widths, target_lengths):
  x               (B, 1, 48, max width) standardized with the stage-1 TRAIN pixel mean / std
                  (stage-1 training/data.to_tensor); shorter lines are padded on the right with background
  targets         all label sequences of the batch one after another (CTC format)
  widths          pixel width of each line (its number of real frames: CRNN.frames(widths))
  target_lengths  number of symbols of each line
"""
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import to_tensor


class LineDataset(Dataset):
    def __init__(self, lines, labels):
        self.lines, self.labels = lines, labels

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, i):
        return self.lines[i], self.labels[i]


def collate(batch, mean, std):
    lines, labels = zip(*batch)
    widths = np.array([l.shape[1] for l in lines])
    X = np.zeros((len(lines), lines[0].shape[0], widths.max()), np.uint8)   # 0 = background
    for i, l in enumerate(lines):
        X[i, :, :l.shape[1]] = l
    return (to_tensor(X, mean, std), torch.from_numpy(np.concatenate(labels)).long(),
            torch.from_numpy(widths), torch.tensor([len(t) for t in labels]))


def get_line_loader(lines, labels, batch_size, mean, std, shuffle=True):
    """Like stage-1 training/data.get_loader, for lines (padding to the widest line of each batch)."""
    return DataLoader(LineDataset(lines, labels), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate, mean=mean, std=std))
