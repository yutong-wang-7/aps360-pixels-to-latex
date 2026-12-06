# From Pixels to LaTeX: math symbols and equations → LaTeX (APS360)

Solo APS360 course project (Alan Wang), in three stages, all over the same 160 symbol classes:

1. **Single symbols:** a 32x32 image of one math symbol -> its LaTeX command. ANN baseline and CNN, trained
   on rendered printed symbols (18 math fonts, split by font family), tested on unseen fonts and on
   handwritten symbols (HASYv2), zero-shot and after fine-tuning.
2. **Flat printed equations:** an image of a one-line equation -> its LaTeX symbol sequence. Baseline:
   segment, classify each piece with the stage-1 CNN, fix with size rules. Primary: a CRNN (stage-1 CNN +
   LSTM) trained with CTC loss.
3. **Flat handwritten equations (MathWriting):** the stage-2 CRNN fine-tuned on handwritten lines.

## Results (%; every number is written by the scripts into `figures/*_macros.tex`)
Stage 1, top-1 accuracy (printed: unseen fonts; handwritten: unseen writers):

| Model | Params | Printed val | Printed test | Handwritten test, zero-shot | Handwritten test, fine-tuned |
|---|---|---|---|---|---|
| ANN (baseline) | 316k | 96.3 | 90.4 | 51.6 | 71.7 |
| CNN (primary)  | 692k | 98.0 | 92.9 | 67.5 | 82.5 |

Stages 2 and 3, exact match (whole equation right) and symbol accuracy (1 - edit distance / length):

| Method | Exact val | Exact test | Symbol acc. val | Symbol acc. test |
|---|---|---|---|---|
| *Stage 2: 500 / 500 printed equations* | | | | |
| Segment + CNN | 68.4 | 55.8 | 95.6 | 93.9 |
| Segment + CNN + rules (baseline) | 79.6 | 71.0 | 97.3 | 96.1 |
| CRNN (from the stage-1 CNN) | 95.8 | 82.8 | 99.6 | 98.1 |
| CRNN, random init (ablation) | 96.4 | 86.0 | 99.6 | 98.4 |
| *Stage 3: 1,233 / 872 handwritten lines* | | | | |
| Printed CRNN, no handwriting | 10.2 | 2.9 | 41.2 | 39.7 |
| CRNN trained from the stage-1 CNN | 50.2 | 39.8 | 86.6 | 87.9 |
| Printed CRNN fine-tuned | 51.1 | 43.3 | 86.6 | 89.0 |

Test data was used once, at the end. Stage-2 test fonts include two sans-serif families (the validation
fonts are all serif), which explains most of the drop; stage-3 test lines are longer than validation ones
(9.2 vs. 7.1 symbols).

How every dataset is generated and processed (classes, fonts, rendering, augmentation, HASYv2 split,
equation grammar): see [`data_generation.md`](data_generation.md).

## Quick start (Windows, from the project folder)
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
.\setup_gpu.ps1                                   # CUDA build of PyTorch + requirements (NVIDIA GPU)
python src/stage1/datagen/get_fonts.py
python src/stage1/datagen/make_dataset.py
python src/stage1/datagen/hasy.py                # after downloading HASYv2 into data/raw/ (see below)
python src/stage1/training/tune.py
python src/stage1/training/train.py --finetune
```

## Layout
Both stages use the same four folders. `src/paths.py` puts every folder on `sys.path`, so any
script imports any module by file name (stage 2 reuses stage-1 modules directly).
```
src/
  paths.py                 import paths for every script (module file names are unique)
  stage1/                  single symbols: 32x32 image -> LaTeX command
    datagen/               steps 1-4: build the datasets (CPU, any machine)
      symbols.py           160 classes (proposal Appendix A) + NEAR_IDENTICAL groups
      fonts_config.py      18 OpenType math fonts and the font-family split (11 train / 3 val / 4 test)
      get_fonts.py         1  collects the fonts into fonts/ (local TeX install first, then CTAN)
      render.py            render at 128 px -> crop to bbox -> pad to square -> 32x32 area resize
      augment.py           rotation, scale, shift, stroke weight, blur, noise + handwriting-style
                           elastic warp, slant, pen-line redraw, binarize (seeded)
      make_dataset.py      2  builds data/*.npz + meta.json + class_counts / look_alike_pairs / font_distances
      data_figures.py      3  dataset figures (figures/) + per-font QA sheets (figures/qa/)
      hasy.py              4  HASYv2 handwritten symbols -> my classes, same normalization -> data/hasy.npz
    models/
      models.py            ANN baseline, CNN primary (Lab 3 style), default sizes, build_model
    training/              steps 5-6: train the models (GPU if available)
      data.py              load datasets (printed splits, HASYv2 writer-disjoint split), get_loader
      train_loop.py        train_net / evaluate / get_model_name (Lab 3 template; Adam + cosine)
      tune.py              5  hyperparameter grid search -> results/tuning/best_<model>.json
      train.py             6  train ANN + CNN with the tuned settings, validation results, fine-tuning
    evaluation/            metrics, figures, tables; step 7
      metrics.py           accuracy, top-5, macro-F1, pairs-merged metrics
      plotting.py          plot_training_curve (Lab 3), report figures
      report.py            LaTeX tables + macros for the report
      final_test.py        7  evaluate the final models ONCE on test fonts + HASY test writers
  stage2/                  flat printed equations (stretch goal): equation image -> LaTeX token sequence
    datagen/
      make_equations.py    S1 flat equations (grammar, one font per equation, symbol boxes) -> data/equations/
      make_lines.py        S2 fixed-height lines for the CRNN: 20k new augmented train equations
                              + the same val / test equations as the baseline -> data/lines/
    models/
      segment.py           baseline: connected components + overlap merge, left to right
      rules.py             baseline: split too-wide segments, size / height check in near-identical
                           groups, < < -> \ll (class sizes measured on the training equations)
      crnn.py              sequential: stage-1 CNN conv blocks (weights loaded) -> BiLSTM -> CTC
    training/
      lines.py             variable-width line batches
      tune_rules.py        grid search over the baseline's rule thresholds (validation exact match)
      tune_crnn.py         grid search over the CRNN's learning rate, LSTM width / depth, frame stride
      train_crnn.py        train the CRNN with CTC (--init stage1 | scratch), then evaluate it
    evaluation/
      eq_metrics.py        edit distance, symbol acc, exact match (both methods)
      eq_report.py         results/stage2/methods_<split>.json, comparison table / macros, figures
      segment_check.py     segmenter vs true boxes (no PyTorch needed)
      evaluate_baseline.py baseline: segment -> stage-1 CNN -> rules (nothing trained); rule ablation
  stage3/                  handwritten flat equations (MathWriting); reuses the stage-2 CRNN and training loop
    datagen/
      mathwriting.py       H1 MathWriting ink -> flat expressions of the 160 classes only, rendered in the
                              data/lines/ format -> data/mathwriting/
    training/
      train_hw.py          train the CRNN on handwriting (--init printed | stage1 | scratch; --epochs 0 =
                              printed CRNN as is), then evaluate it -> results/stage3/
report/                 progress_report.tex (numbers fill in from figures/*_macros.tex)
fonts/  data/  results/  figures/qa/   generated, not in git
```

## Data generation (CPU, any machine, ~1-3 min)
```bash
pip install -r requirements.txt
python src/stage1/datagen/get_fonts.py     # prints which fonts were found / downloaded
python src/stage1/datagen/make_dataset.py  # defaults: --n-train 60 --n-eval 10 --seed 360
python src/stage1/datagen/data_figures.py
```

HASYv2 (stage 3, handwriting): download `HASYv2.tar.bz2` (34.6 MB) from
https://zenodo.org/records/259444 into `data/raw/`, then `python src/stage1/datagen/hasy.py`.

## Data format
`data/{train,val,test}.npz`
| key | shape / dtype | meaning |
|---|---|---|
| `X` | (N, 32, 32) uint8 | ink = 255 on 0; divide by 255, then standardize with `meta.json` `splits.train.pixel_mean/std` |
| `y` | (N,) int16 | class id, see `meta.json` `classes` (after merging) |
| `font` | (N,) int8 | index into `meta.json` `fonts` |
| `style` | (N,) int8 | 0 upright, 1 math italic |
| `aug` | (N,) int8 | 0 clean render, 1 augmented |

Val/test: report main metrics on the clean images (`aug == 0`, the proposal's setup);
the augmented copies (`aug == 1`) are a robustness check.

## Decisions (vs. proposal)
- Same pipeline as the proposal. More fonts than "roughly a dozen" (18) since TeX Live has many.
- Letters/Greek lowercase: math italic 70 %, upright 30 % (LaTeX default first; \mathrm / \upalpha also occur).
- Split by font family, not just by font: a family never crosses a split. Families were measured
  from the renders (mean normalized pixel difference over all classes; same family 0.02-0.33,
  different families >= 0.36). `make_dataset.py` refuses to build if two fonts in different splits
  are closer than `LEAK_TOL = 0.34` (override: `--allow-leak`).
  - train (11 fonts, 8 families): LatinModern, NewCM, Termes, STIXTwo, XITS, Bonum, DejaVu, Libertinus, Garamond, Erewhon, Euler
    (Erewhon/Utopia is 0.34 from STIX Two, right on the threshold, so it stays with the Times group in train)
  - val (3 fonts, 1 family): KpMath, Asana, Pagella (Palatino-like)
  - test (4 fonts, 3 families): Schola (serif), Concrete (Computer-Modern-like), LeteSans + FiraMath (sans)
- Merge rule "pixel-identical within every font" uses a tolerance (normalized diff < 0.10 in every font)
  because anti-aliasing makes exact equality impossible. With the full font set nothing merges:
  `.` and `\cdot` differ in shape in 13 of 17 fonts, so they stay separate and form a look-alike pair.
- Coverage gaps (classes skipped for that font): Euler has no `\varrho`, `\varsigma`; FiraMath has no `\perp`.

## Training and evaluation (local; GPU if available, otherwise CPU)
GPU (Windows, NVIDIA): `.\setup_gpu.ps1` (in a PowerShell terminal) installs the CUDA build of
PyTorch matching your driver into `.venv`; then run everything with `.venv\Scripts\python`.
The training scripts use the GPU automatically when `torch.cuda.is_available()`.
```bash
python src/stage1/training/tune.py              # grid search (lr, batch size, model size): 6 epochs on 30 % of train;
                                                #   score = mean of printed and handwritten val error
python src/stage1/training/train.py             # ANN + CNN, 12 epochs, tuned size / lr / batch (else defaults), Adam, cosine
python src/stage1/training/train.py --load      # reuse results/<model>.pt, only re-evaluate (fast)
python src/stage1/training/train.py --finetune  # + fine-tune on printed + HASYv2 train (16 epochs, lr 3e-4, best epoch kept)
python src/stage1/evaluation/final_test.py      # ONCE, at the end: test fonts + HASY test writers
```

`train.py` keeps the epoch with the lowest clean-val error (`results/<model>.pt`, `results/<model>.json`; every
epoch's checkpoint in `results/ckpt/`, curves as CSV in `results/curves/`) and writes
`figures/fig_curves`, `fig_errors`, `results_table.tex`, `confusions_table.tex`, `results_macros.tex`,
`near_identical.tex`, and with `data/hasy.npz` also `hasy_table.tex`, `fig_hasy`.
`tune.py` writes `figures/tuning_table.tex`, `fig_tuning`; `final_test.py` writes `test_table.tex`, `test_macros.tex`.
Selected models (tuning): ANN 1024-256-128-160 (316k parameters, lr 3e-3, batch 256);
CNN 4 conv blocks with 32-64-128-256 channels + FC 256 (692k parameters, lr 1e-3, batch 64).
Main metrics: top-1 / top-5 / macro-F1 on clean images of the unseen val fonts; augmented copies as a robustness check.

- **Pairs merged:** every metric is also computed with the near-identical groups in `src/stage1/datagen/symbols.py`
  (`NEAR_IDENTICAL`) merged, i.e. a prediction anywhere in the true class's group counts as correct.
  Rule: same shape up to size/position after cropping to the ink box, plus the proposal's look-alikes.
- **Handwriting (HASYv2):** models trained on printed fonts are tested zero-shot on handwriting.
  HASY's official folds are random (writers overlap), and one user id holds 76k of the 87k mapped images
  with no known writer (and no images at all of 24 classes). Split: identified writers, whole writers,
  ~50 % of their images -> train, ~25 % -> val, ~25 % -> test; the bulk id -> train. Fine-tuning samples
  class-balanced batches, half printed and half handwritten.

## Stage 2: flat printed equations
Needs the stage-1 data and CNN (`make_dataset.py`, `train.py`). Both methods are scored on the same
500 validation equations (val fonts) with the same metrics (`stage2/evaluation/eq_metrics.py`); `--test` once at the end.
```bash
python src/stage2/datagen/make_equations.py              # S1: 2000 / 500 / 500 equations with symbol boxes (~20 s)
python src/stage2/evaluation/segment_check.py            # optional: segmentation check (no PyTorch needed)
python src/stage2/training/tune_rules.py                 # optional: 225 rule-threshold settings (~1 min)
python src/stage2/evaluation/evaluate_baseline.py        # baseline: segment -> stage-1 CNN -> rules (~30 s)
python src/stage2/datagen/make_lines.py                  # S2: line images for the CRNN (~2 min)
python src/stage2/training/tune_crnn.py                  # optional: 54 CRNN settings, 8 epochs on 30 % (~70 min, GPU)
python src/stage2/training/train_crnn.py                 # CRNN from the stage-1 CNN, tuned settings (GPU)
python src/stage2/training/train_crnn.py --init scratch  # same model, random init (ablation)
```
The tuned settings (`results/stage2/tuning/best_{rules,crnn}.json`) are picked up automatically (`--no-tuned`
ignores them). Final evaluation, once: add `--test` to `evaluate_baseline.py` and to `train_crnn.py --load`.
Results go to `results/stage2/` (`methods_<split>.json` collects every method); the report reads
`figures/stage2_table.tex` and `figures/stage2_macros.tex` (`\EqBaseExact`, `\EqBaserulesExact`, `\EqCrnnExact`, ...).
Figures: `fig_stage2_steps` (the baseline step by step, from `evaluate_baseline.py`), `fig_stage2_frames` (the
CRNN's per-frame output, from `train_crnn.py`), `fig_stage2_compare` and `fig_stage2_length` (all three methods,
written by whichever script runs last), `fig_stage2_tuning` (`tune_crnn.py`; `--plot-only` redraws it and the
table from the saved grid without training).

## Stage 3: handwritten flat equations (MathWriting)
Download MathWriting (Google, 2024; CC BY-NC-SA 4.0) and put the archive as downloaded (`mathwriting-2024.tgz`,
~3 GB; or a `.zip`, or its extracted folder) in `data/raw/` (git-ignored). Needs the stage-1 data and, for
`--init printed`, the printed CRNN (`stage2/training/train_crnn.py`).
```bash
python src/stage3/datagen/mathwriting.py --src data/raw/mathwriting-2024.tgz --synthetic 100000   # H1 (~3 min)
python src/stage3/training/train_hw.py --epochs 0        # printed CRNN on handwriting, no training
python src/stage3/training/tune_hw.py                    # optional: 12 settings (start x lr x data), 4 epochs on 30 %
python src/stage3/training/train_hw.py                   # fine-tune the printed CRNN (GPU; tuned settings if present)
python src/stage3/training/train_hw.py --init stage1     # stage-2 recipe from the stage-1 CNN
```
Crash safety: every CRNN run (stages 2 and 3, tuning included) saves its full state after each epoch
(`results/stage*/.../ckpt/<run>_last.pt`); rerunning the same command continues where it stopped (`--fresh` in
`train_hw.py` starts over), and `tune_hw.py` skips finished settings (`grid_hw.json` is rewritten after each).
Model selection on MathWriting valid/; final evaluation once: `--load --test` (and `--epochs 0 --test`).
Results: `results/stage3/methods_<split>.json`, `figures/stage3_table[_test].tex`, `stage3_macros[_test].tex`
(`\HwPrintedExact`, `\HwTestZeroshotSymAcc`, ...), `fig_stage3_preds[_test]`, `fig_stage3_<key>_curves.png`.

It keeps only expressions whose LaTeX label is a flat sequence of the 160 stage-1 classes (no `^ _ \frac
\sqrt`, no `\sin \sum ...`), draws the pen strokes as lines and writes `data/mathwriting/lines/{train,val,test}.npz`
(same format as `data/lines/`), `{split}.jsonl` (labels), `summary.json` (kept / rejected counts, the most
common unknown symbols) and `preview_{train,val}.png`. Check the preview and the unknown-symbol list first.

## Report
`report/final_report.tex` and `report/progress_report.tex` (course template) read every number from
`figures/*_macros.tex` and every table from `figures/*.tex`, so re-running the scripts updates them (a missing
number shows as a red [TBD]). Compile from inside `report/`:
```bash
pdflatex final_report.tex                     # final_report.pdf (4 pages + references)
pdflatex -jobname=final_report_appendix "\def\withappendix{1}\input{final_report.tex}"   # appendix only
```
Run both lines twice: the two PDFs cite each other's figures and tables (the report's "Table A4" etc.;
`xr-hyper`), which needs the other's `.aux`. The appendix (data pipelines, all hyperparameter searches,
ablations, learning curves, error tables) is a separate PDF so the graded report stays within the page limit.

## AI usage
Claude (Anthropic) was used as a coding and writing assistant: it helped implement parts of the code (in
particular data generation and the evaluation / plotting helpers), wrote most code comments, and helped
edit the report. The model and training-loop code follows the APS360 Lab 3 templates.
