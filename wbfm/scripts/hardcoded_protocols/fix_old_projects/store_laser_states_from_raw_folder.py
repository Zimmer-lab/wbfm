"""
Store which excitation lasers were on (from the raw NDTiff metadata) in projects created before project creation did
this, so that the information survives deleting the raw data. Needs the raw data to still exist.

Writes the 'excitation_lasers_metadata' entry of each project's behavior/raw_data_config.yaml; see
wbfm.utils.general.utils_laser_metadata. Projects that already have it are skipped unless --overwrite is given.

Example:
    python store_laser_states_from_raw_folder.py /path/to/projects --dry_run
"""
import argparse

from tqdm.auto import tqdm

from wbfm.utils.general.utils_laser_metadata import NoLaserMetadataError, store_excitation_lasers_in_project
from wbfm.utils.projects.utils_project import iter_project_configs


def store_one(project_fname, overwrite=False, dry_run=False):
    entry = store_excitation_lasers_in_project(str(project_fname), overwrite=overwrite, dry_run=dry_run)
    if entry is None:
        return "exists"
    summary = (f"lasers on: {entry['lasers_on_nm']} nm, constant: {entry['constant']}, "
               f"unknown sources on: {entry['unknown_sources_on']}")
    return f"would store ({summary})" if dry_run else f"stored ({summary})"


def store_all(target, overwrite=False, dry_run=False) -> dict:
    """store_one for every project in target; a failure is reported for its project and the others go on"""
    results = {}
    for fname in tqdm(list(iter_project_configs(target))):
        try:
            result = store_one(fname, overwrite=overwrite, dry_run=dry_run)
        except FileNotFoundError as e:
            result = f"skipped, no local raw data config or raw NDTiff ({e})"
        except PermissionError as e:
            result = f"skipped, permission error ({e})"
        except NoLaserMetadataError as e:
            result = f"skipped, nothing stored ({e})"
        except Exception as e:
            # e.g. an unreadable NDTiff (the reader raises a plain Exception)
            result = f"FAILED, could not read the laser states ({type(e).__name__}: {e})"
        print(f"{fname.parent.name}: {result}")
        results[fname.parent.name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description="Store the excitation laser states of the raw NDTiff data in each "
                                                 "project's behavior/raw_data_config.yaml")
    parser.add_argument("target", help="project_config.yaml, single project folder, or parent folder of projects")
    parser.add_argument("--overwrite", action="store_true", help="replace laser states that are already stored")
    parser.add_argument("--dry_run", action="store_true", help="read the raw data, but do not write anything")
    args = parser.parse_args()
    store_all(args.target, overwrite=args.overwrite, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
