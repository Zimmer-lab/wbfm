"""A new project with step-4 traces from the current code (sub-pixel placement + fixed voxels), next to a finished
reference-segmentation project, sharing its large files by absolute paths (no copies, no symlinks):

    PYTHONPATH=<repo> python make_subpixel_project.py SOURCE_PROJECT NEW_PROJECT [build|traces|all]

build : copy the small files (< 5 MB; not the reference segmentation, masks, zarr videos, trace outputs, .cache) and
        rewrite the configs: any relative path whose file is not copied points to the source project's file
        (absolute); the segmentation output folder (-> reference_segmentation) and the reindexed masks / matches of
        step 4 too. Trace outputs (4-traces/*.h5, .png) stay relative: they are written in the new project.
traces: step 4 without the matching / reindexing (the source's reindexed masks are reused): extract the traces, the
        crossfade of the overlapping runs with the step-4 default, paper traces, summary plots.
The source project is only read. A listing (path, size, mtime) of the source before and after is compared; any change
is an error."""
import sys, os, shutil, time, json
from pathlib import Path

SMALL = 5 * 2 ** 20
SKIP_DIRS = {'1-segmentation/reference_segmentation', '.cache'}
TRACE_OUTPUT_SUFFIXES = ('.h5', '.png')


def listing(src):
    out = {}
    for root, dirs, files in os.walk(src):
        for f in files:
            p = os.path.join(root, f)
            st = os.stat(p)
            out[os.path.relpath(p, src)] = (st.st_size, st.st_mtime)
    return out


def skip(rel, size):
    if any(rel == d or rel.startswith(d + '/') for d in SKIP_DIRS):
        return True
    if '.zarr' in rel:                                            # zarr folders / zip stores: videos and masks
        return True
    if rel.startswith('4-traces/') and rel.endswith(TRACE_OUTPUT_SUFFIXES):
        return True
    return size > SMALL


def build(src, dst):
    from ruamel.yaml import YAML
    assert (src / 'project_config.yaml').exists(), src
    assert not dst.exists(), f'{dst} exists'
    copied = []
    for root, dirs, files in os.walk(src):
        for f in files:
            p = Path(root) / f
            rel = str(p.relative_to(src))
            if skip(rel, p.stat().st_size):
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)
            copied.append(rel)
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    changes = []

    def fix(node, cfg_rel, keypath):
        if isinstance(node, dict):
            for k in list(node):
                kp = keypath + (str(k),)
                v = node[k]
                if isinstance(v, str):
                    nv = new_value(v, cfg_rel, kp)
                    if nv is not None:
                        node[k] = nv
                        changes.append((cfg_rel, '.'.join(kp), v, nv))
                else:
                    fix(v, cfg_rel, kp)
        elif isinstance(node, list):
            for x in node:
                fix(x, cfg_rel, keypath)

    def new_value(v, cfg_rel, kp):
        s = v.strip()
        if not s or s.startswith('/') or '\n' in s or kp[-1] == 'self_path':
            return None
        # the segmentation output folder holds the reference segmentation: the source's
        if cfg_rel == '1-segmentation/segment_config.yaml' and kp == ('output_folder',):
            return str(src / s)
        # step-4 outputs stay relative (written in the new project), except the reused reindexed masks / matches
        if s.startswith('4-traces/') and kp[-1] not in ('reindexed_masks', 'all_matches'):
            return None
        if (src / s).exists() and not (dst / s).exists():
            return str(src / s)
        return None

    for cfg in sorted(dst.rglob('*.yaml')):
        rel = str(cfg.relative_to(dst))
        if rel.startswith('snakemake/'):
            continue
        with open(cfg) as f:
            data = yaml.load(f)
        if data is None:
            continue
        n0 = len(changes)
        fix(data, rel, ())
        if rel == 'project_config.yaml':
            data['project_dir'] = str(dst)
            changes.append((rel, 'project_dir', str(src), str(dst)))
        if len(changes) > n0:
            with open(cfg, 'w') as f:
                yaml.dump(data, f)
    (dst / 'SUBPIXEL_PROJECT.md').write_text(
        f"Step-4 traces with sub-pixel mask placement and fixed voxels (made by make_subpixel_project.py, "
        f"{time.strftime('%Y-%m-%d %H:%M')}).\nLarge files are shared with the source project by absolute paths in the "
        f"configs:\n    {src}\nPath changes:\n" + ''.join(f'    {c}: {k}: {a} -> {b}\n' for c, k, a, b in changes))
    print(f'{dst.name}: copied {len(copied)} files, {len(changes)} config paths changed')
    for c in changes:
        print('   ', c)


def traces(dst):
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project import safe_cd
    from wbfm.pipeline.traces import extract_traces_using_config, calc_paper_traces_using_config
    from wbfm.utils.visualization.plot_traces import make_default_summary_plots_using_config
    import wbfm.pipeline.traces as T
    assert 'dlc_for_wbfm_flow2/' in T.__file__, T.__file__
    os.environ["BLOSC_NOLOCK"] = "1"
    os.environ["BLOSC_NTHREADS"] = "1"
    cfg = ModularProjectConfig(str(dst / 'project_config.yaml'))
    with safe_cd(dst):
        t0 = time.time()
        extract_traces_using_config(ProjectData.load_final_project_data(cfg, verbose=0), name_mode='neuron')
        print(f'{dst.name}: traces in {time.time() - t0:.0f} s', flush=True)
        try:
            calc_paper_traces_using_config(ProjectData.load_final_project_data(cfg, verbose=0))
        except Exception as e:
            print(f'{dst.name}: paper traces failed: {e!r}', flush=True)
        try:
            make_default_summary_plots_using_config(ProjectData.load_final_project_data(cfg, verbose=0))
        except Exception as e:
            print(f'{dst.name}: summary plots failed: {e!r}', flush=True)


def main():
    src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).absolute()
    mode = sys.argv[3] if len(sys.argv) > 3 else 'all'
    before = listing(src)
    if mode in ('build', 'all'):
        build(src, dst)
    if mode in ('traces', 'all'):
        traces(dst)
    after = listing(src)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        print(f'ERROR: the source project changed: {changed[:20]}', flush=True)
        sys.exit(3)
    print(f'{dst.name}: source unchanged ({len(before)} files)', flush=True)


if __name__ == '__main__':
    main()
