"""
Qualitative examples figure (Fig. S3): the top-1 frames selected by DenseNet One-step, Two-step (K = 5) and
Opt-only, with an annotated reference frame, for one example of each category of qualitative_examples.py.

Runs the selection of qualitative_examples.py on main_comparison.xlsx, then reads the selected frames from
the predictions files of the main comparison (found through the networks table, as in the other sections)
and the frames themselves from the .mha scans. Needs the scans and the predictions files, not a GPU.

Rows: A-C are Optimal-included scans (the prediction of the model of the scan's fold); D-E are
Suboptimal-only scans (the prediction of the fold model given in the examples sheet). Each row is the first
scan of its category's draw order, unless --draw names another position (e.g. --draw B=3).
Reference frame: the middle frame of the longest run of consecutive frames annotated optimal (A-C) or
suboptimal (D-E); for an even run length, the lower of the two middle frames.
Display: each row is cropped to the bounding box of the pixels above zero in any frame of its scan.

Checks; any failure stops before drawing:
  - the annotation of each selected frame (best_frame) is the outcome in main_comparison.xlsx
  - the wfss value in the predictions file agrees with that annotation
  - the One-step top-5 has five frames and contains the Two-step selection
  - category C: no frame of the One-step top-5 is annotated optimal

    python -m part1_frame_classification.scripts.paper_evaluation.make_qualitative_figure \
        --networks <subject_disjoint_manifest.csv> --out_dir <folder with main_comparison.xlsx> [--draw B=3]
        [--tag B3_preview]

Writes in <out_dir>/qualitative/ (existing files are moved to previous_versions/ first):
qualitative_examples.xlsx, FigureS3.pdf, FigureS3.png (300 dpi) and qualitative_figure_panels.xlsx (one row
per panel: scan, fold, column, frame, annotation, shortlist, source file).
--tag adds _<tag> to these names (FigureS3_B3_preview.pdf, qualitative_figure_panels_B3_preview.xlsx, ...) and
leaves the other files in qualitative/ in place; only earlier files with the same tagged names are moved.
"""

import argparse
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

if __package__ in (None, ''):
    sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     os.pardir, os.pardir, os.pardir)))
from part1_frame_classification.scripts.paper_evaluation import common as C
from part1_frame_classification.scripts.paper_evaluation import qualitative_examples as Q

COLUMNS = Q.METHODS + ['Reference']
LABEL_NAMES = {0: 'irrelevant', 1: 'optimal', 2: 'suboptimal'}
TARGET_LABEL = {'opt': 1, 'subopt': 2}
COLORS = {'optimal': '#009E73', 'suboptimal': '#E69F00', 'irrelevant': '#D55E00'}
EXPECTED_WFSS = {('opt', 'optimal'): 1.0, ('opt', 'suboptimal'): 0.6, ('opt', 'irrelevant'): 0.0,
                 ('subopt', 'suboptimal'): 1.0, ('subopt', 'irrelevant'): 0.0}
FIGURE = 'FigureS3'
PANELS = 'qualitative_figure_panels.xlsx'


def tagged(name, tag):
    """name with _tag before the extension; name unchanged without a tag."""
    if not tag:
        return name
    base, ext = os.path.splitext(name)
    return '%s_%s%s' % (base, tag, ext)


def frame_list(value):
    """Frame indices of a list written to Excel as text, e.g. '[3, 7]' or '[np.int64(3), np.int64(7)]'."""
    text = re.sub(r'int\d+', '', str(value))
    return [int(x) for x in re.findall(r'\d+', text)]


def reference_frame(labels, target):
    """Middle frame of the longest run of consecutive frames with the target annotation."""
    best_start, best_len, start = None, 0, None
    for i, lab in enumerate(list(labels) + [None]):
        if lab == target and start is None:
            start = i
        elif lab != target and start is not None:
            if i - start > best_len:
                best_start, best_len = start, i - start
            start = None
    if best_start is None:
        raise SystemExit('no frame annotated %s' % LABEL_NAMES[target])
    return best_start + (best_len - 1) // 2


def prediction_files(networks, log_dir):
    """{(method, fold, cohort): predictions file} for the DenseNet main-comparison methods."""
    table = C.load_networks(networks)
    jobs, _ = C.plan_jobs(table, [C.METHODS[m] for m in Q.METHODS], [Q.ARCH], log_dir)
    return {(j.method.name, j.fold, j.cohort): j.output for j in jobs}


def scan_labels(labels_df, scan):
    lab = labels_df[labels_df['Filename'] == scan + '.mha'].sort_values('Frame')
    if lab['Frame'].tolist() != list(range(len(lab))):
        raise SystemExit('labels of scan %s do not cover frames 0..%d' % (scan, len(lab) - 1))
    return lab['Label'].astype(int).tolist()


def collect(examples, files, labels_df, scan_dir):
    """Rows to draw and one record per panel; stops if a check fails."""
    rows, panels, problems = [], [], []
    for _, ex in examples.iterrows():
        cat, scan, fold = ex['category'], ex['scan'], int(ex['fold'])
        cohort = Q.CATEGORY_COHORT[cat]
        labels = scan_labels(labels_df, scan)
        volume = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(scan_dir, scan + '.mha')))
        if volume.shape[0] != len(labels):
            raise SystemExit('scan %s: %d frames, %d labels' % (scan, volume.shape[0], len(labels)))
        mask = volume.max(axis=0) > 0
        rr, cc = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        crop = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))

        row, shortlist = [], None
        for m in Q.METHODS:
            path = files.get((m, fold, cohort))
            if not path or not os.path.exists(path):
                raise SystemExit('%s fold %d %s: predictions file not found: %s' % (m, fold, cohort, path))
            wb = pd.read_excel(path, sheet_name='top1-5', dtype={'scan': str})
            hit = wb[wb['scan'] == scan + '.mha']
            if len(hit) != 1:
                raise SystemExit('%s: %d rows for scan %s' % (path, len(hit), scan))
            r = hit.iloc[0]
            frame = int(r['best_frame'])
            name = LABEL_NAMES[labels[frame]]
            if name != ex[m]:
                problems.append('%s %s %s: frame %d is annotated %s, main_comparison.xlsx gives %s'
                                % (cat, scan, m, frame, name, ex[m]))
            if (cohort, name) not in EXPECTED_WFSS or abs(float(r['wfss']) - EXPECTED_WFSS[(cohort, name)]) > 1e-9:
                problems.append('%s %s %s: wfss %s does not match annotation %s' % (cat, scan, m, r['wfss'], name))
            if m == 'One-step':
                shortlist = frame_list(r['top5_frames'])
            row.append((m, frame, name, path))
        if len(shortlist) != 5 or row[1][1] not in shortlist:
            problems.append('%s %s: Two-step frame %d is not in the One-step top-5 %s'
                            % (cat, scan, row[1][1], shortlist))
        if cat == 'C' and any(labels[f] == 1 for f in shortlist):
            problems.append('C %s: the shortlist %s contains an optimal frame' % (scan, shortlist))
        ref = reference_frame(labels, TARGET_LABEL[cohort])
        row.append(('Reference', ref, LABEL_NAMES[labels[ref]], 'frame labels'))
        rows.append((cat, cohort, row, volume, crop))
        for m, frame, name, path in row:
            panels.append([cat, C.COHORT_LABEL[cohort], scan, ex['subject_id'], fold, m, frame, name,
                           str(shortlist), path])
    if problems:
        raise SystemExit('checks failed, no figure written:\n  ' + '\n  '.join(problems))
    cols = ['category', 'cohort', 'scan', 'subject_id', 'fold', 'column', 'frame', 'annotation',
            'shortlist (One-step top-5)', 'source']
    return rows, pd.DataFrame(panels, columns=cols)


def draw(rows, out, figure_name=FIGURE):
    h, w = rows[0][3][0][rows[0][4]].shape
    fig, axes = plt.subplots(len(rows), len(COLUMNS), squeeze=False,
                             figsize=(7.0, len(rows) * 7.0 / len(COLUMNS) * h / float(w) + 0.6))
    for i, (cat, cohort, row, volume, crop) in enumerate(rows):
        for j, (m, frame, name, _) in enumerate(row):
            ax = axes[i][j]
            ax.imshow(volume[frame][crop], cmap='gray', vmin=0, vmax=255, aspect='equal')
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_edgecolor(COLORS[name])
                side.set_linewidth(2.5)
            ax.set_xlabel('frame %d, %s' % (frame, name), fontsize=7, labelpad=2)
            if i == 0:
                ax.set_title(COLUMNS[j], fontsize=8, fontweight='bold')
            if j == 0:
                ax.set_ylabel('%s\n%s' % (cat, C.COHORT_LABEL[cohort]), fontsize=7.5, rotation=0, ha='right',
                              va='center', labelpad=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    fig.savefig(os.path.join(out, figure_name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, figure_name + '.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Draw the qualitative examples figure.')
    ap.add_argument('--networks', required=True, help='networks table CSV (run_dir, arch, network, fold)')
    ap.add_argument('--log_dir', default=C.DEFAULT_LOG_DIR, help='folder holding the run folders')
    ap.add_argument('--out_dir', help='folder with main_comparison.xlsx (default: see default_out_dir in common.py)')
    ap.add_argument('--main_comparison', help='default: <out_dir>/main_comparison.xlsx')
    ap.add_argument('--scan_dir', default=C.DEFAULT_SCAN_DIR, help='folder of the full .mha scans')
    ap.add_argument('--labels_path', default=C.DEFAULT_LABELS,
                    help='frame-level labels CSV with every frame (Filename, Frame, Label)')
    ap.add_argument('--draw', nargs='+', metavar='CATEGORY=N',
                    help='use the N-th scan of a category\'s draw order as its example instead of the first, e.g. B=3')
    ap.add_argument('--tag', help='add _<tag> to the output names (e.g. B3_preview) and leave the other files '
                                  'in qualitative/ in place')
    args = ap.parse_args()
    draws = Q.parse_draws(args.draw)
    if args.tag is not None and not re.match(r'^[A-Za-z0-9_-]+$', args.tag):
        ap.error('--tag may contain letters, digits, _ and - only')
    wb_name, fig_name, panels_name = (tagged(n, args.tag) for n in (Q.WORKBOOK, FIGURE, PANELS))

    folder = args.out_dir or C.default_out_dir(args.networks)
    main_wb = args.main_comparison or os.path.join(folder, 'main_comparison.xlsx')
    out = os.path.join(folder, Q.SUBFOLDER)

    counts, examples, order = Q.select(main_wb, draws)
    examples = examples.sort_values('category').reset_index(drop=True)
    files = prediction_files(args.networks, args.log_dir)
    labels_df = pd.read_csv(args.labels_path)
    rows, panels = collect(examples, files, labels_df, args.scan_dir)

    Q.prepare_folder(out, [wb_name, fig_name + '.pdf', fig_name + '.png', panels_name] if args.tag else None)
    Q.write(os.path.join(out, wb_name), counts, examples, order)
    draw(rows, out, fig_name)
    panels.to_excel(os.path.join(out, panels_name), index=False)
    pd.set_option('display.width', 250)
    print(counts.to_string(index=False))
    print()
    print(panels[['category', 'scan', 'fold', 'column', 'frame', 'annotation']].to_string(index=False))
    print('\nwrote %s, %s.pdf, %s.png and %s in %s' % (wb_name, fig_name, fig_name, panels_name, out))


if __name__ == '__main__':
    main()
