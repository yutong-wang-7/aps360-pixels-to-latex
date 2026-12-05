"""paths.py: put every source folder on sys.path, so scripts import modules by file name.

The code is organized the same way for every stage:

  src/stage1/   single symbols (32x32 image -> LaTeX command)
  src/stage2/   flat equations  (equation image -> sequence of LaTeX commands)
  src/stage3/   handwritten flat equations (MathWriting; the stage-2 CRNN, retrained)
     datagen/     generate and normalize the data (CPU)
     models/      the models (stage 2 also the classical, rule-based parts; stage 3 reuses stage 2)
     training/    data loaders and training scripts
     evaluation/  metrics, figures, report tables / macros, evaluation scripts

Every script starts with
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    import paths
and then imports any module of either stage by its file name (e.g. `from render import place`,
`from models import build_model`), so module file names are unique across all folders.
"""
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
STAGES = ("stage1", "stage2", "stage3")
PARTS = ("datagen", "models", "training", "evaluation")

for _d in reversed([os.path.join(SRC, s, p) for s in STAGES for p in PARTS]):
    if _d not in sys.path:
        sys.path.insert(0, _d)
