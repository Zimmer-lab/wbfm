"""
Segment an immobilized recording once on a motion-corrected reference image and propagate the masks to every volume
(no tracking; labels are identities). See docs/plan_immobilized_segmentation.md.

    python -I wbfm/utils/segmentation/scripts/segment_with_reference.py --project /path/to/project --out /path/to/out \
        [--start 0 --end 1000]
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from wbfm.utils.segmentation.util.utils_reference_segmentation import run_reference_segmentation
from wbfm.utils.segmentation.util.utils_segmentation_proxies import proxy_inputs_from_project


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=None)
    ap.add_argument('--channel', default=None, choices=[None, 'red', 'green'])
    ap.add_argument('--max_objects', type=int, default=220)
    ap.add_argument('--n_workers', type=int, default=12)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    # Reuse the project path resolution of the proxy harness (video of the channel the project segments on)
    inp = proxy_inputs_from_project(args.project, masks=None, start=args.start, end=args.end, channel=args.channel)
    t0 = time.time()
    out = run_reference_segmentation(inp.video_fname, inp.start, inp.end, args.out, max_objects=args.max_objects,
                                     n_workers=args.n_workers)
    print(f"Done in {time.time() - t0:.0f}s: {out}")


if __name__ == '__main__':
    main()
