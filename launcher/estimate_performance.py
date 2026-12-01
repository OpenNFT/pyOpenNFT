"""Performance estimation of one run made by launcher/run.py.

Writes two files into the run folder (<data>/output/<date>_<mode>):

  performance.png           time spent on each volume against TR, the EEG prediction
                            and the fMRI feedback value, with the key numbers
  performance_volumes.csv   one row per volume: timing, predictions, feedback value

Usage:
  python launcher/estimate_performance.py /path/to/data/output/2026-11-30_12-52-36_online
"""
import argparse
import configparser
import csv
import datetime as dt
import pickle
import re
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# columns of pyTimeVectors_NN.txt, see opennft.eventrecorder.Times
T1, T2, T3, T4, T5, D0 = 1, 2, 3, 4, 5, 13
# stages of one iteration of the core process: name, start column, end column
STAGES = (
    ('reading the file', T1, T2),
    ('volume processing + iGLM', T2, T3),
    ('ROI time series', T3, T4),
    ('feedback calculation', T4, T5),
)
HANDOVER = 'hand-over to the GUI'      # what is left of the iteration after t5
INLETS = {'lsl_generator': 'built-in generator (synthetic EEG)', 'lsl_from_file': 'replay of', 'lsl': 'LSL stream'}


def read_timing(path):
    rec = np.loadtxt(path, ndmin=2)[1:]            # row 0 holds counters, row n is volume n
    seen = np.flatnonzero(rec[:, T1] > 0)
    rec = rec[:seen[-1] + 1] if len(seen) else rec[:0]
    done = rec[:, D0] > 0                          # dummy volumes are read but not processed
    stages = {name: (rec[:, b] - rec[:, a]) * 1000 for name, a, b in STAGES}
    stages[HANDOVER] = (rec[:, D0] - (rec[:, T5] - rec[:, T2])) * 1000
    # pyOpenNFT's own "Elapsed time" (d0) starts after the file is read
    total = (rec[:, T2] - rec[:, T1] + rec[:, D0]) * 1000
    for values in (*stages.values(), total):
        values[~done] = np.nan
    return dict(volume=np.arange(1, len(rec) + 1), picked=rec[:, T1], done=done, stages=stages, total=total)


def read_rest(path, timing, tr_s):
    """Requests made during the run, and what each volume got from them."""
    with open(path, 'rb') as f:
        times, buf = pickle.load(f)
    start = np.array([s for s, _ in times], dtype=float)
    trip = np.array([(e - s) * 1000 for s, e in times], dtype=float)
    value = np.array([v for _, v in buf], dtype=float)
    picked = np.maximum.accumulate(timing['picked'])
    in_run = (start >= picked[0]) & (start <= picked[-1] + tr_s)   # the window keeps asking after the last volume
    if not in_run.any():
        return None
    start, trip, value = start[in_run], trip[in_run], value[in_run]
    n = len(picked)
    index = np.searchsorted(picked, start, side='right')          # volume during which the request started
    count = np.bincount(index, minlength=n + 1)[1:n + 1]
    with np.errstate(invalid='ignore'):
        mean = np.bincount(index, weights=value, minlength=n + 1)[1:n + 1] / count
    slowest = np.full(n + 1, np.nan)
    for i, t in zip(index, trip):
        slowest[i] = t if np.isnan(slowest[i]) else max(slowest[i], t)
    return dict(value=value, count=count, mean=mean, trip=slowest[1:n + 1],
                position=np.interp(start, np.append(picked, picked[-1] + tr_s), np.arange(1, n + 2)))


def read_wait(path, timing):
    """Time between the simulator delivering a file and pyOpenNFT picking it up, ms per volume."""
    log = np.genfromtxt(path, delimiter=',', skip_header=1, usecols=(0, 2), ndmin=2)
    volume = log[:, 0].astype(int)
    known = volume <= len(timing['picked'])
    wait = np.full(len(timing['picked']), np.nan)
    wait[volume[known] - 1] = (timing['picked'][volume[known] - 1] - log[known, 1]) * 1000
    return wait


def eeg_source(eeg):
    """One line about the NFB Lab session of the run, from its files in eeg/."""
    found = sorted(eeg.rglob('settings.xml'))          # one level deeper if the launcher was killed
    if not found:
        return None
    root = ET.parse(found[-1]).getroot()
    inlet = (root.findtext('sInletType') or '').strip()
    source = INLETS.get(inlet, inlet or 'unknown')
    if inlet == 'lsl_from_file':
        source += ' ' + Path(root.findtext('sRawDataFilePath') or '').name
    elif inlet == 'lsl':
        source += ' ' + (root.findtext('sStreamName') or '').strip()
    try:
        import h5py
        with h5py.File(found[-1].with_name('experiment_data.h5'), 'r') as f:
            source += f', {len(f["channels"])} channels, {float(f["fs"][()]):g} Hz'
    except (ImportError, OSError, KeyError):
        pass
    return source


def read_feedback(path, n_done):
    if not path.exists():
        return None
    from scipy.io import loadmat
    feedback = np.ravel(loadmat(path)['disp_values']).astype(float)
    return feedback if len(feedback) == n_done else None


def write_csv(path, timing, rest, wait, feedback):
    names = [name for name, _, _ in STAGES] + [HANDOVER]
    header = ['volume', 'picked_up_s', 'interval_ms', 'wait_before_pick_up_ms']
    header += [re.sub(r'\W+', '_', n) + '_ms' for n in names]
    header += ['total_ms', 'predictions', 'prediction_mean', 'rest_round_trip_max_ms', 'feedback_value']
    picked = timing['picked']
    values = iter(feedback if feedback is not None else ())

    def cell(x, digits):
        return '' if x is None or not np.isfinite(x) else f'{x:.{digits}f}'

    with open(path, 'w', newline='', encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(header)
        for i, volume in enumerate(timing['volume']):
            row = [volume, cell(picked[i] - picked[0], 3), cell((picked[i] - picked[i - 1]) * 1000, 0) if i else '',
                   cell(wait[i], 0) if wait is not None else '']
            row += [cell(timing['stages'][n][i], 1) for n in names]
            row.append(cell(timing['total'][i], 1))
            row += [rest['count'][i], cell(rest['mean'][i], 4), cell(rest['trip'][i], 1)] if rest else ['', '', '']
            row.append(cell(next(values, None), 3) if timing['done'][i] else '')
            out.writerow(row)


def key_numbers(timing, rest, wait, source, tr_ms, n_planned):
    """Label and value pairs for the summary column of the figure."""
    total = timing['total'][timing['done']]
    rows = [('Volumes processed', f'{len(total)} of {n_planned}'),
            ('fMRI processing per volume', f'median {np.median(total):.0f} ms, max {total.max():.0f} ms'),
            ('Volumes that took longer than TR', str(int((total > tr_ms).sum())))]
    if wait is not None and np.isfinite(wait).any():
        rows.append(('Wait from file delivery to pick-up',
                     f'median {np.nanmedian(wait):.0f} ms, max {np.nanmax(wait):.0f} ms'))
    if rest:
        rows.append(('EEG predictions', f'{len(rest["value"])}, mean value {np.nanmean(rest["value"]):.2f}'))
    if source:
        rows.append(('EEG source', source))
    return rows


def plot(path, title, subtitle, timing, rest, wait, feedback, tr_ms, summary):
    ink, ink2, grid, axis = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    c_fmri, c_eeg, c_scan, c_bad = '#257de0', '#f47230', '#00b894', '#dc3c3d'

    volume, done, total = timing['volume'], timing['done'], timing['total']
    panels = ['time']
    if rest:
        panels.append('eeg')
    if feedback is not None:
        panels.append('feedback')

    head = 0.75                                                 # inches kept for the title and subtitle
    height = head + 2.3 * len(panels)
    fig = plt.figure(figsize=(12, height), dpi=120)
    rows = dict(nrows=len(panels), ncols=1, bottom=0.5 / height, top=1 - (head + 0.3) / height, hspace=0.36)
    spec = fig.add_gridspec(left=0.05, right=0.68, **rows)
    spec_side = fig.add_gridspec(left=0.73, right=0.985, **rows)
    axes, last = {}, None
    for row, name in enumerate(panels):
        axes[name] = last = fig.add_subplot(spec[row, 0], sharex=last)

    def dress(ax, text, grid_axis='y'):
        ax.set_title(text, loc='left', fontsize=10, color=ink, pad=7)
        for where in ('top', 'right'):
            ax.spines[where].set_visible(False)
        for where in ('left', 'bottom'):
            ax.spines[where].set_color(axis)
        ax.tick_params(colors=ink2, labelsize=8, length=0)
        if grid_axis:
            ax.grid(axis=grid_axis, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)

    def threshold(ax, y, text):
        ax.axhline(y, color=ink2, linewidth=1, linestyle=(0, (5, 3)), zorder=2.5)
        ax.annotate(text, (1, y), xycoords=('axes fraction', 'data'), xytext=(-4, 4), textcoords='offset points',
                    ha='right', fontsize=8, color=ink2,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=0.85))

    ax = axes['time']
    top = np.nanmax(total)
    ax.plot(volume[done], total[done], color=c_fmri, linewidth=1.6, label='fMRI processing')
    if rest:
        ax.plot(volume, rest['trip'], color=c_eeg, linewidth=1.6, marker='o', markersize=2,
                label='EEG prediction request')
    if wait is not None:          # needs the delivery log of the scanner simulator
        ax.plot(volume, wait + total, color=c_scan, linewidth=1.3, label='file delivery to end of processing')
        top = max(top, np.nanmax(wait + total))
    over = done & (total > tr_ms)
    if over.any():
        ax.scatter(volume[over], total[over], s=42, color=c_bad, edgecolor='white', linewidth=1.5, zorder=3,
                   label='processing longer than TR')
    threshold(ax, tr_ms, f'TR = {tr_ms:g} ms')
    top = max(tr_ms, top)
    ax.set_ylim(0, top * 1.32)                         # the band above the data holds the legend
    ax.set_yticks([t for t in MaxNLocator(nbins=5).tick_values(0, top) if t <= top])
    ax.legend(loc='upper left', ncols=4, frameon=False, fontsize=8, labelcolor=ink2, borderaxespad=0.2,
              handlelength=1.6, columnspacing=1.6)
    dress(ax, 'Time spent on each volume, ms')
    if 'eeg' in axes:
        ax = axes['eeg']
        ax.plot(rest['position'], rest['value'], color=c_eeg, linewidth=1.3)
        dress(ax, f'EEG prediction ({len(rest["value"])} requests)')
    if 'feedback' in axes:
        ax = axes['feedback']
        ax.plot(volume[done], feedback, color=c_fmri, linewidth=1.6)
        dress(ax, 'fMRI feedback value')
    for name in panels[:-1]:
        axes[name].tick_params(labelbottom=False)
    last.set_xlabel('volume', fontsize=9, color=ink2)
    last.set_xlim(0.5, len(volume) + 1.5)

    # right column: where the fMRI time goes, then the key numbers
    ax = fig.add_subplot(spec_side[0, 0])
    medians = {name: np.nanmedian(values) for name, values in timing['stages'].items()}
    names = sorted(medians, key=medians.get)
    ax.barh(range(len(names)), [medians[n] for n in names], color=c_fmri, height=0.3)
    for y, n in enumerate(names):
        ax.text(0, y + 0.22, ' ' + n, fontsize=8, color=ink2, va='bottom')
        ax.annotate(f'{medians[n]:.0f} ms', (medians[n], y), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color=ink)
    ax.set_xlim(0, max(max(medians.values()), 1) * 1.3)
    ax.set_ylim(-0.4, len(names) - 0.25)
    ax.set_xticks([])
    ax.set_yticks([])
    dress(ax, 'fMRI time per stage, median per volume', grid_axis=None)
    ax.spines['bottom'].set_visible(False)
    if len(panels) > 1:
        ax = fig.add_subplot(spec_side[1:, 0])
        ax.axis('off')
        ax.set_title('Run summary', loc='left', fontsize=10, color=ink, pad=7)
        step = min(0.19, 1 / len(summary))
        for i, (label, text) in enumerate(summary):
            ax.text(0, 1 - i * step, label, transform=ax.transAxes, fontsize=8, color=ink2, va='top')
            ax.text(0, 1 - i * step - 0.3 * step, textwrap.fill(text, 44), transform=ax.transAxes, fontsize=9,
                    color=ink, va='top', linespacing=1.3)

    fig.text(0.05, 1 - 0.3 / height, title, fontsize=13, color=ink, fontweight='bold', va='top')
    fig.text(0.05, 1 - 0.62 / height, subtitle, fontsize=9, color=ink2, va='top')
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='estimate the performance of one run of the EEG-fMRI chain')
    parser.add_argument('run', type=Path, help='run folder made by launcher/run.py: <data>/output/<date>_<mode>')
    args = parser.parse_args()

    run = args.run.expanduser().resolve()
    if not (run / 'run.ini').is_file():
        sys.exit(f'no run.ini in {run}: not a run folder of launcher/run.py')
    ini = configparser.ConfigParser(interpolation=None)
    ini.optionxform = str
    ini.read(run / 'run.ini', encoding='utf-8')
    general = ini['General']
    tr_ms = float(general['TR'])
    n_volumes, n_skip = int(general['NrOfVolumes']), int(general.get('nrSkipVol', 0))
    online = general.get('OfflineMode', 'false').strip().lower() != 'true'
    fmri = run / 'fmri'
    nf_data = fmri / f'NF_Data_{general.get("NFRunNr", "1")}'

    timing_files = sorted(nf_data.glob('pyTimeVectors_*.txt'))
    if not timing_files:
        sys.exit(f'no pyTimeVectors_*.txt in {nf_data}: pyOpenNFT writes it after the last volume, '
                 f'so the run did not finish')
    timing = read_timing(timing_files[-1])
    if not timing['done'].any():
        sys.exit(f'{timing_files[-1]} has no processed volumes')

    rest = None
    requests = fmri / 'HTTP_requests_log.pickle'
    if requests.exists():
        rest = read_rest(requests, timing, tr_ms / 1000)
    if rest is None:
        print(f'no EEG predictions in {requests} (pyOpenNFT writes the file when its window closes)')
    scan_log = fmri / 'scanner_sim_log.csv'
    wait = read_wait(scan_log, timing) if scan_log.exists() else None
    feedback = read_feedback(nf_data / 'py_disp_values.mat', int(timing['done'].sum()))

    write_csv(run / 'performance_volumes.csv', timing, rest, wait, feedback)
    mode = 'online' if online else 'offline'
    started = dt.datetime.fromtimestamp(timing['picked'][0]).strftime('%Y-%m-%d %H:%M:%S')
    plot(run / 'performance.png', f'{general.get("ProjectName", "run")} run {general.get("NFRunNr", "1")}, {mode}',
         f'{started}, TR {tr_ms:g} ms, {n_volumes} volumes ({n_skip} dummy)', timing, rest, wait, feedback, tr_ms,
         key_numbers(timing, rest, wait, eeg_source(run / 'eeg'), tr_ms, n_volumes - n_skip))
    print(f'written to {run}: performance.png, performance_volumes.csv')


if __name__ == '__main__':
    main()
