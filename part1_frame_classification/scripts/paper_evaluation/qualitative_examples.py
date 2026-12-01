"""
Qualitative examples: outcome categories of the top-1 selections of DenseNet One-step, Two-step (K = 5) and
Opt-only, their counts, and one randomly drawn example per category.

Reads the per_scan sheet of main_comparison.xlsx. Top-1 outcome: on Optimal-included scans, WFSS@1
(1 optimal, 0.6 suboptimal, 0 irrelevant), one prediction per scan (the model of its fold); on
Suboptimal-only scans, accuracy (1 a suboptimal frame, 0 an irrelevant frame), one prediction per scan and
fold model (113 x 5). The K = 5 shortlist contains a target frame when the Two-step top-5 accuracy is 1;
Two-step and One-step top-5 select the same frames, which is checked.

Categories
  A  Optimal-included: One-step not optimal, Two-step optimal       re-ranking recovers an optimal frame
  B  Optimal-included: One-step optimal, Two-step not optimal       re-ranking loses an optimal frame
  C  Optimal-included: no optimal frame in the shortlist            first-stage failure
  D  Suboptimal-only: One-step irrelevant, Two-step suboptimal      re-ranking recovers a relevant frame
  E  Suboptimal-only: One-step suboptimal, Two-step irrelevant      re-ranking promotes an irrelevant frame
The counts sheet also splits the Two-step failures into those with no target frame in the shortlist and
those with a target frame in the shortlist that OptNet did not rank first.

Draw: the candidates of a category, sorted by scan and fold, are permuted with numpy RandomState(SEED); the
first one is the example. The whole order is kept (sheet draw_order), so a replacement is the next one.

    python -m part1_frame_classification.scripts.paper_evaluation.qualitative_examples --out_dir <folder>

Writes qualitative/qualitative_examples.xlsx in --out_dir (sheets counts, examples, draw_order); existing
files in qualitative/ are moved to qualitative/previous_versions/ first. make_qualitative_figure.py runs the
same selection before drawing.
"""

import argparse
import glob
import os
import shutil
import sys
import time
from collections import OrderedDict

import numpy as np
import pandas as pd

if __package__ in (None, ''):
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     os.pardir, os.pardir, os.pardir)))
from part1_frame_classification.scripts.paper_evaluation.common import default_out_dir

ARCH = 'densenet'
METHODS = ['One-step', 'Two-step', 'Opt-only']
SEED = 20260908
WFSS_NAMES = {1.0: 'optimal', 0.6: 'suboptimal', 0.0: 'irrelevant'}
N_OPT, N_SUB = 140, 565
CATEGORY_COHORT = OrderedDict([('A', 'opt'), ('B', 'opt'), ('C', 'opt'), ('D', 'subopt'), ('E', 'subopt')])
SUBFOLDER = 'qualitative'
WORKBOOK = 'qualitative_examples.xlsx'


def _wide(d, cohort, value):
    t = d[d['cohort'] == cohort].pivot_table(index=['scan', 'subject_id', 'fold'], columns='method',
                                             values=value, aggfunc='first')
    return t.reset_index().sort_values(['scan', 'fold']).reset_index(drop=True)


def select(main_workbook):
    """(counts, examples, draw_order) DataFrames for the categories above."""
    if not os.path.exists(main_workbook):
        raise SystemExit('main comparison workbook not found: %s (give --out_dir or --main_comparison)'
                         % main_workbook)
    d = pd.read_excel(main_workbook, sheet_name='per_scan', dtype={'subject_id': str, 'scan': str})
    d = d[(d['arch'] == ARCH) & d['method'].isin(METHODS)]
    top5 = d[d['method'].isin(['Two-step', 'One-step'])].pivot_table(
        index=['cohort', 'scan', 'fold'], columns='method', values='accuracy_top5')
    if not (top5['Two-step'] == top5['One-step']).all():
        raise SystemExit('Two-step and One-step top-5 accuracy differ for some scans')

    opt, sub = _wide(d, 'opt', 'wfss'), _wide(d, 'subopt', 'accuracy')
    opt_sl = _wide(d, 'opt', 'accuracy_top5')['Two-step']
    sub_sl = _wide(d, 'subopt', 'accuracy_top5')['Two-step']
    if len(opt) != N_OPT or len(sub) != N_SUB:
        raise SystemExit('expected %d Optimal-included scans and %d Suboptimal-only predictions, found %d and %d'
                         % (N_OPT, N_SUB, len(opt), len(sub)))
    if opt[METHODS].isnull().any().any() or sub[METHODS].isnull().any().any():
        raise SystemExit('some scans lack a prediction of one of %s' % ', '.join(METHODS))

    o2, o1, s2, s1 = opt['Two-step'], opt['One-step'], sub['Two-step'], sub['One-step']
    cats = OrderedDict([
        ('A', ('Optimal-included: One-step not optimal, Two-step optimal', opt, (o1 < 1) & (o2 == 1), N_OPT)),
        ('B', ('Optimal-included: One-step optimal, Two-step not optimal', opt, (o1 == 1) & (o2 < 1), N_OPT)),
        ('C', ('Optimal-included: no optimal frame in the shortlist', opt, opt_sl == 0, N_OPT)),
        ('D', ('Suboptimal-only: One-step irrelevant, Two-step suboptimal', sub, (s1 == 0) & (s2 == 1), N_SUB)),
        ('E', ('Suboptimal-only: One-step suboptimal, Two-step irrelevant', sub, (s1 == 1) & (s2 == 0), N_SUB)),
    ])
    counts = [(k, v[0], int(v[2].sum()), v[3]) for k, v in cats.items()]
    counts += [
        ('Optimal-included failures', 'Two-step top-1 not optimal', int((o2 < 1).sum()), N_OPT),
        ('  stage 1', 'no optimal frame in the shortlist', int(((o2 < 1) & (opt_sl == 0)).sum()), N_OPT),
        ('  stage 2', 'optimal frame in the shortlist, not ranked first', int(((o2 < 1) & (opt_sl == 1)).sum()),
         N_OPT),
        ('    stage 2, irrelevant', 'of which an irrelevant frame was selected',
         int(((o2 == 0) & (opt_sl == 1)).sum()), N_OPT),
        ('Suboptimal-only failures', 'Two-step top-1 irrelevant', int((s2 == 0).sum()), N_SUB),
        ('  stage 1', 'no suboptimal frame in the shortlist', int(((s2 == 0) & (sub_sl == 0)).sum()), N_SUB),
        ('  stage 2', 'suboptimal frame in the shortlist, not ranked first', int(((s2 == 0) & (sub_sl == 1)).sum()),
         N_SUB),
    ]
    counts = pd.DataFrame(counts, columns=['item', 'definition', 'n', 'of'])

    rng = np.random.RandomState(SEED)
    cols = ['category', 'draw', 'scan', 'subject_id', 'fold'] + METHODS
    examples, order = [], []
    for key, (_, table, mask, _) in cats.items():
        cand = table[mask].reset_index(drop=True)
        if len(cand) == 0:
            raise SystemExit('category %s has no scans' % key)
        for rank, i in enumerate(rng.permutation(len(cand))):
            r = cand.iloc[i]
            row = [key, rank + 1, r['scan'], r['subject_id'], int(r['fold'])]
            for m in METHODS:
                v = float(r[m])
                row.append(WFSS_NAMES[round(v, 1)] if table is opt else ('suboptimal' if v == 1 else 'irrelevant'))
            order.append(row)
            if rank == 0:
                examples.append(row)
    return counts, pd.DataFrame(examples, columns=cols), pd.DataFrame(order, columns=cols)


def prepare_folder(folder):
    """Create folder; move the files already in it to previous_versions/<time>/."""
    if not os.path.isdir(folder):
        os.makedirs(folder)
    old = [f for f in glob.glob(os.path.join(folder, '*')) if os.path.isfile(f)]
    if old:
        prev = os.path.join(folder, 'previous_versions', time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(prev)
        for f in old:
            shutil.move(f, prev)


def write(path, counts, examples, order):
    with pd.ExcelWriter(path) as xw:
        counts.to_excel(xw, sheet_name='counts', index=False)
        examples.to_excel(xw, sheet_name='examples', index=False)
        order.to_excel(xw, sheet_name='draw_order', index=False)


def main():
    ap = argparse.ArgumentParser(description='Outcome categories and drawn examples for the qualitative figure.')
    ap.add_argument('--networks', help='networks table, to find the workbook folder as the other sections do')
    ap.add_argument('--out_dir', help='folder with main_comparison.xlsx')
    ap.add_argument('--main_comparison', help='default: <out_dir>/main_comparison.xlsx')
    args = ap.parse_args()

    folder = args.out_dir or (default_out_dir(args.networks) if args.networks else None)
    if not folder and not args.main_comparison:
        ap.error('give --out_dir or --networks (or --main_comparison)')
    main_wb = args.main_comparison or os.path.join(folder, 'main_comparison.xlsx')
    out = os.path.join(folder or os.path.dirname(os.path.abspath(main_wb)), SUBFOLDER)

    counts, examples, order = select(main_wb)
    prepare_folder(out)
    write(os.path.join(out, WORKBOOK), counts, examples, order)
    pd.set_option('display.width', 250)
    print(counts.to_string(index=False))
    print()
    print(examples.to_string(index=False))
    print('\nwrote %s' % os.path.join(out, WORKBOOK))


if __name__ == '__main__':
    main()
