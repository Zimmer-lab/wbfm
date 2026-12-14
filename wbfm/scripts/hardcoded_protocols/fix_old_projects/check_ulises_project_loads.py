"""Smoke-test the 41 WBFM projects updated by migrate_ulises_paper_data.py."""

import sys
from pathlib import Path

from migrate_ulises_paper_data import ARCHIVE, LAB, config_files


def migrated_projects(root):
    return sorted({directory / "project_config.yaml"
                   for directory, config in config_files(root)
                   if config.with_name(config.name + ".before-ulises-work").is_file()})


def check_project(project_file, archive):
    from tifffile import TiffFile
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    cfg = ModularProjectConfig(str(project_file), log_to_file=False)
    project = ProjectData.load_final_project_data_from_config(cfg, verbose=0)
    details = []
    for channel in ("red", "green"):
        traces = getattr(project, channel + "_traces")
        if traces is None or traces.empty:
            raise ValueError(f"{channel} trace table is missing or empty")
        field = channel + "_bigtiff_fname"
        raw = cfg.resolve_mounted_path_in_current_os(field)
        if raw is None:
            raise FileNotFoundError(f"{field} could not be resolved: {cfg.config.get(field)}")
        raw = Path(raw).resolve(strict=True)
        if archive not in raw.parents:
            raise ValueError(f"{field} resolves outside the archive: {raw}")
        try:
            with TiffFile(raw) as tif:
                if not tif.pages[0].asarray().size:
                    raise ValueError("empty first page")
        except (OSError, ValueError, IndexError) as error:
            raise ValueError(f"Cannot read the first {channel} TIFF page at {raw}: {error}") from error
        details.append(f"{channel} traces {traces.shape[0]} x {traces.shape[1]}")

    preprocessing = cfg.get_preprocessing_config().config
    missing = []
    if preprocessing.get("do_background_subtraction"):
        for field in ("background_fname_red", "background_fname_green"):
            path = preprocessing.get(field)
            if path and not Path(path).is_file():
                missing.append(f"{field}={Path(path).name}")
    return ", ".join(details), missing


def main():
    if not ARCHIVE.is_dir():
        sys.exit(f"Archive unavailable: {ARCHIVE}. Run on a host with work mounted.")
    root = LAB / "fieseler/wbfm_projects"
    configs = migrated_projects(root)
    archive = ARCHIVE.resolve(strict=True)
    print(f"Found {len(configs)} migrated projects (expected 41).", flush=True)
    failed = warned = 0
    for index, config in enumerate(configs, 1):
        label = f"[{index}/{len(configs)}] {config.parent.relative_to(root)}"
        try:
            details, missing = check_project(config, archive)
        except Exception as error:
            failed += 1
            print(f"FAIL {label}: {type(error).__name__}: {error}", flush=True)
            continue
        print(f"PASS {label}: {details}, both raw TIFFs readable", flush=True)
        if missing:
            warned += 1
            print(f"  WARN background for reprocessing: {', '.join(missing)}", flush=True)
    print(f"{len(configs) - failed} passed, {failed} failed, "
          f"{warned} loaded with background warnings.", flush=True)
    return int(bool(failed) or len(configs) != 41)


if __name__ == "__main__":
    sys.exit(main())
