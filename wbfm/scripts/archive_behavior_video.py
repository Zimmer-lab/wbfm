"""
Copy the full-resolution behavior video into the project as behavior/raw_stack.zarr.zip, so that it is still
available after the raw data is deleted. Run this while the raw data (btf or ndtiff) is still present.

Usage:
    python -m wbfm.scripts.archive_behavior_video /path/to/project
    python -m wbfm.scripts.archive_behavior_video /path/to/raw_stack.btf --output /path/to/out.zarr.zip
"""
import argparse
import time
from pathlib import Path

import dask.array as da

from wbfm.utils.general.postures.behavior_video import BEHAVIOR_VIDEO_ZARR_NAME, write_behavior_video_zarr


def _load_raw_video_from_project(project_path):
    from wbfm.utils.projects.finished_project_data import ProjectData

    project_data = ProjectData.load_final_project_data(project_path)
    posture = project_data.worm_posture_class
    source = posture.behavior_video_ndtiff_fname() or posture.behavior_video_btf_fname(raw=True)
    if source is None or 'AVG' in Path(source).name:
        raise FileNotFoundError(f"No raw behavior video (raw_stack.btf or ndtiff) found in "
                                f"{posture.raw_behavior_subfolder}")
    output = Path(project_data.project_config.project_dir) / 'behavior' / BEHAVIOR_VIDEO_ZARR_NAME
    return posture.raw_behavior_video_from_raw_data(), source, output


def archive_behavior_video(source, output=None, filter_mode='nlm', num_workers=10, overwrite=False) -> Path:
    """Write the raw behavior video of a project (folder or config), or of a raw btf / ndtiff path, as zarr."""
    source = Path(source)
    if source.suffix == '.btf' or (source / 'NDTiff.index').exists():
        from imutils import MicroscopeDataReader
        if output is None:
            raise ValueError("--output is required when passing a raw video instead of a project")
        video = da.squeeze(MicroscopeDataReader(str(source)).dask_array)
    else:
        video, source, default_output = _load_raw_video_from_project(source)
        output = output or default_output
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it")
    print(f"Writing {source} (shape {video.shape}) to {output} with filter '{filter_mode}'")
    return write_behavior_video_zarr(video, output, filter_mode=filter_mode, num_workers=num_workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='Project folder or project_config.yaml, or a raw .btf file / ndtiff folder')
    parser.add_argument('--output', default=None, help='Output .zarr.zip (default: <project>/behavior/'
                                                       f'{BEHAVIOR_VIDEO_ZARR_NAME})')
    parser.add_argument('--filter', default='nlm', choices=['nlm', 'none'],
                        help="Per-frame denoising before lossless compression; 'none' keeps the exact pixels")
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)

    start = time.time()
    output = archive_behavior_video(args.source, args.output, filter_mode=args.filter, num_workers=args.workers,
                                    overwrite=args.overwrite)
    print(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB) in {time.time() - start:.1f} s")


if __name__ == '__main__':
    main()
