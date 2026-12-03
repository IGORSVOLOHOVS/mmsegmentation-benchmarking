"""Rebuild the experiment report from the training logs already in the repo.

Needs only matplotlib (no mmcv, no GPU, no ClearML account), runs in seconds:

    python practicum_work/report_from_logs.py
    python practicum_work/report_from_logs.py --out report.png --no-plot

It reads every ``practicum_work/experiments/<experiment>/<run>/vis_data/scalars.json``
written by mmengine's LocalVisBackend, prints the final validation metrics of each
run (best mDice first) and saves loss / mIoU curves to a PNG.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_LOGS = HERE / 'experiments'


def load_scalars(path: Path) -> tuple[list[dict], list[dict]]:
    """Split one scalars.json into (train records, val records)."""
    train, val = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if any(k.startswith('val/') for k in rec):
                val.append(rec)
            elif 'loss' in rec:
                train.append(rec)
    return train, val


def collect_runs(root: Path) -> list[dict]:
    runs = []
    for path in sorted(root.glob('*/*/vis_data/scalars.json')):
        train, val = load_scalars(path)
        if not val:
            continue
        last = val[-1]
        runs.append(
            dict(
                experiment=path.parents[2].name,
                run=path.parents[1].name,
                step=last.get('step'),
                aAcc=last.get('val/aAcc'),
                mIoU=last.get('val/mIoU'),
                mAcc=last.get('val/mAcc'),
                mDice=last.get('val/mDice'),
                train=train,
                val=val))
    runs.sort(key=lambda r: r['mDice'] or 0, reverse=True)
    return runs


def format_table(runs: list[dict]) -> str:
    header = (f"{'experiment':<26} {'run':<16} {'iter':>6} "
              f"{'aAcc':>6} {'mIoU':>6} {'mAcc':>6} {'mDice':>6}")
    lines = [header, '-' * len(header)]
    for r in runs:
        lines.append(f"{r['experiment']:<26} {r['run']:<16} {r['step']:>6} "
                     f"{r['aAcc']:>6.2f} {r['mIoU']:>6.2f} {r['mAcc']:>6.2f} "
                     f"{r['mDice']:>6.2f}")
    return '\n'.join(lines)


def plot(runs: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_iou) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in runs:
        label = f"{r['experiment']} ({r['run']})"
        ax_loss.plot([t['step'] for t in r['train']],
                     [t['loss'] for t in r['train']],
                     linewidth=0.8, label=label)
        ax_iou.plot([v['step'] for v in r['val']],
                    [v['val/mIoU'] for v in r['val']],
                    marker='o', markersize=3, label=label)
    ax_loss.set(title='Training loss', xlabel='iteration', ylabel='loss',
                yscale='log')
    ax_iou.set(title='Validation mIoU', xlabel='iteration', ylabel='mIoU, %')
    for ax in (ax_loss, ax_iou):
        ax.grid(alpha=0.3)
    ax_iou.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--logs', type=Path, default=DEFAULT_LOGS,
                        help='folder with <experiment>/<run>/vis_data/'
                        'scalars.json (default: practicum_work/experiments)')
    parser.add_argument('--out', type=Path, default=Path('experiments_report.png'),
                        help='where to save the curves PNG')
    parser.add_argument('--no-plot', action='store_true',
                        help='print the table only')
    args = parser.parse_args(argv)

    runs = collect_runs(args.logs)
    if not runs:
        print(f'No scalars.json with validation metrics under {args.logs}')
        return 1
    print(format_table(runs))
    best = runs[0]
    print(f"\nBest by mDice: {best['experiment']} ({best['run']}), "
          f"mDice {best['mDice']:.2f}, mIoU {best['mIoU']:.2f}")
    if not args.no_plot:
        plot(runs, args.out)
        print(f'Curves saved to {args.out.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
