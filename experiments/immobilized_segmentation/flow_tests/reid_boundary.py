"""Re-ID (SuperGlue + Barlow, pipeline module, flow2 worktree) on one boundary of a project: how many of the masks IoU
left unlinked get a link, and the votes.  python reid_boundary.py PROJECT K"""
import sys, logging, pickle
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2'); sys.path.insert(1, '/home/charles/Current_work/repos/barlow_track')
sys.path.insert(2, '/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/flow_tests')
import numpy as np, yaml
from pathlib import Path
logging.basicConfig(level=logging.INFO)
from wbfm.utils.segmentation.util.utils_reference_segmentation_reid import reid_links_between_segments
from blend_test import red_of
proj, k = Path(sys.argv[1]), int(sys.argv[2])
rs = proj / '1-segmentation/reference_segmentation'
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
S = np.load(rs / 'segments.npz')
iou = [(int(a), int(b), float(c)) for a, b, c in S[f'links_{k:02d}']]
links, source, flagged, reid = reid_links_between_segments(rs / f'segment_{k-1:02d}', rs / f'segment_{k:02d}', red_of(proj), iou,
                                                           alpha=float(pc['alpha_red']))
print('IoU links', len(iou), '-> links', len(links), 'sources', {s: list(source.values()).count(s) for s in set(source.values())}, 'flagged', len(flagged))
for m, v in reid.items():
    print(m, 'pairs with votes >= 4/5:', sum(x >= (4 if m == 'superglue' else 5) for x in v.values()),
          '| among IoU-unlinked a and b:', sum(x >= (4 if m == 'superglue' else 5) for (a, b), x in v.items() if a not in {l[0] for l in iou} and b not in {l[1] for l in iou}))
pickle.dump(dict(links=links, source=source, flagged=flagged, reid=reid), open(proj / f'reid_boundary_{k:02d}.pkl', 'wb'))
