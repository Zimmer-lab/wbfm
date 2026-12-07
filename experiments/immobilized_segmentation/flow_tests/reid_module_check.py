"""Check the pipeline re-ID module against the analysis scripts: python reid_module_check.py PROJECT_DIR K"""
import sys, logging
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow'); sys.path.insert(1, '/home/charles/Current_work/repos/barlow_track')
import numpy as np, yaml
from pathlib import Path
logging.basicConfig(level=logging.INFO)
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.segmentation.util.utils_reference_segmentation_reid import reid_links_between_segments
proj, k = Path(sys.argv[1]), int(sys.argv[2])
rs = proj / '1-segmentation/reference_segmentation'
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml'))
S = np.load(rs / 'segments.npz')
iou = [(int(a), int(b), float(c)) for a, b, c in S[f'links_{k:02d}']]
links, source, flagged, reid = reid_links_between_segments(rs / f'segment_{k-1:02d}', rs / f'segment_{k:02d}',
    zarr_reader_folder_or_zipstore(pc['preprocessed_red_fname']), iou, alpha=float(pc['alpha_red']))
print('superglue >=4:', sum(v >= 4 for v in reid['superglue'].values()), 'barlow >=5:', sum(v >= 5 for v in reid['barlow'].values()))
print('sources', {s: list(source.values()).count(s) for s in set(source.values())}, 'flagged', len(flagged), 'links', len(links), 'iou', len(iou))
