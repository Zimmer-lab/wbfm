"""
Score a segmentation of an immobilized recording with ground-truth-free proxies.

Example (baseline = current pipeline output, identities from tracking):
    python -I wbfm/utils/segmentation/scripts/score_segmentation_proxies.py \
        --project /path/to/project --masks reindexed --out /path/to/output_dir [--start 0 --end 1400]

See wbfm/utils/segmentation/util/utils_segmentation_proxies.py for the definitions.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from wbfm.utils.segmentation.util.utils_segmentation_proxies import (compute_segmentation_proxies,
                                                                     proxy_inputs_from_project)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project', required=True)
    ap.add_argument('--masks', default='reindexed', help="'reindexed', a label-video zarr, or a static .npy volume")
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, help='First volume to score (default: project start_volume)')
    ap.add_argument('--end', type=int, help='Exclusive end (default: project start_volume + num_frames, '
                                            'or the end of the video when num_frames is unset)')
    ap.add_argument('--channel', default=None, choices=[None, 'red', 'green'])
    ap.add_argument('--window', type=int, default=10)
    ap.add_argument('--baseline_window', type=int, default=150)
    ap.add_argument('--n_workers', type=int, default=12)
    ap.add_argument('--save_window_means', action='store_true', help='Save all window means (several GB)')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    t0 = time.time()
    inp = proxy_inputs_from_project(args.project, masks=args.masks, start=args.start, end=args.end,
                                    channel=args.channel, window=args.window,
                                    baseline_window=args.baseline_window, n_workers=args.n_workers)
    summary, _, _ = compute_segmentation_proxies(inp, out_dir=Path(args.out),
                                                save_window_means=args.save_window_means)
    print(summary.to_string())
    print(f"Done in {time.time() - t0:.0f}s; results in {args.out}")


if __name__ == '__main__':
    main()
