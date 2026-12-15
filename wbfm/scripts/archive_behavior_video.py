"""Archive the full-resolution behavior video before removing raw data."""
import argparse
from pathlib import Path
from time import perf_counter

from wbfm.utils.general.postures.behavior_video import archive_behavior_video
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, help='Project folder or project_config.yaml')
    parser.add_argument('--workers', type=int, help='NLM worker threads (default: up to 10 available CPUs)')
    parser.add_argument('--overwrite', action='store_true', help='Replace the project copy after a successful write')
    args = parser.parse_args(argv)
    project = ModularProjectConfig(str(args.project.resolve()))
    start = perf_counter()
    output = archive_behavior_video(project, workers=args.workers, overwrite=args.overwrite)
    print(f"Wrote {output} ({output.stat().st_size:,} bytes) in {perf_counter() - start:.2f} s")


if __name__ == '__main__':
    main()
