#!/bin/bash
# Usage: make_flow_copy.sh SRC_PROJECT_DIR DEST_PARENT 'PARAMS_JSON' : config-only copy of a project (no symlinks on
# /lisc: small dat files copied, preprocessed video paths absolute to the source project), step-1+ outputs not copied,
# reference_segmentation_params updated with PARAMS_JSON (e.g. '{"motion_model": "flow"}').
SRC=$1; DEST=$2/$(basename $SRC); PARAMS=$3
[ -f "$SRC/project_config.yaml" ] || { echo "not a project: '$SRC'" >&2; exit 2; }
mkdir -p $DEST
rsync -a --exclude 'dat' --exclude '*.zarr' --exclude '*.zarr.zip' --exclude 'reference_segmentation' \
      --exclude 'before_*' --exclude '4-traces/*.h5' --exclude 'visualization' $SRC/ $DEST/
mkdir -p $DEST/dat
rsync -a --exclude '*.zarr' --exclude '*.zarr.zip' $SRC/dat/ $DEST/dat/
/home/charles/anaconda3/envs/wbfm/bin/python - <<PY
import sys, json, yaml
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
f = '$DEST/dat/preprocessing_config.yaml'
c = yaml.safe_load(open(f))
for k in ('preprocessed_red_fname', 'preprocessed_green_fname'):
    v = c.get(k)
    if v and not v.startswith('/'):
        c[k] = '$SRC/' + v
yaml.safe_dump(c, open(f, 'w'), sort_keys=False)
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
pc = ModularProjectConfig('$DEST/project_config.yaml')
pc.config['project_dir'] = '$DEST'; pc.update_self_on_disk()
s = pc.get_segmentation_config()
p = s.config.get('reference_segmentation_params') or {}
p.update(json.loads('$PARAMS'))
s.config['reference_segmentation_params'] = p; s.update_self_on_disk()
print('$DEST', s.config['segmentation_type'], p, c['preprocessed_red_fname'])
PY
