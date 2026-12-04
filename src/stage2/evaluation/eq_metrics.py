r"""eq_metrics.py: metrics of a predicted equation (a sequence of class ids).

PIPELINE  stage2/datagen/:    S1 make_equations -> S2 make_lines
          stage2/evaluation/: evaluate_baseline  (segment -> stage-1 CNN -> rules; nothing trained)
          stage2/training/:   train_crnn         (CRNN + CTC; also evaluates it)
THIS FILE helper: edit distance and sequence metrics
READS     nothing
WRITES    nothing (returns dicts)
USED BY   evaluation/evaluate_baseline.py, training/train_crnn.py
RUN       not run directly
------------------------------------------------------------------------------

Both stage-2 methods turn an equation image into a sequence of class ids, so they are
scored the same way (sequence_metrics):
  symbol acc     1 - symbol error rate, where the error rate is the edit distance
                 (insertions + deletions + substitutions) over the number of true symbols
  exact match    the whole predicted sequence equals the true one
  exact merged   the same with near-identical groups merged (o / O / 0, ...; stage-1 group_map)
"""
import numpy as np


def edit_distance(a, b):
    """Levenshtein distance between two sequences (insert / delete / substitute cost 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def sequence_metrics(true, pred, G):
    """true, pred: lists of class-id sequences (one per equation); G: group_map(names)."""
    errs = sum(edit_distance(p, t) for t, p in zip(true, pred))
    n = sum(len(t) for t in true)
    exact = [list(p) == list(t) for t, p in zip(true, pred)]
    merged = [len(p) == len(t) and bool((G[np.asarray(p, int)] == G[np.asarray(t, int)]).all())
              for t, p in zip(true, pred)]
    return dict(equations=len(true), symbols=n, symbol_error_rate=errs / n, symbol_acc=1 - errs / n,
                exact_match=float(np.mean(exact)), exact_match_merged=float(np.mean(merged)))
