"""Verify the six archived acquisition batches and repoint WBFM raw-data paths.

Run on LiSC with Python 3.7+. The config commands also require PyYAML.
verify reads the recordings; plan and apply only inspect paths and file sizes.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


LAB = Path("/lisc/data/scratch/neurobiology/zimmer")
SOURCE = LAB / "ulises/wbfm"
ARCHIVE = Path("/lisc/data/work/neurobiology/zimmer/ulises/wbfm/wbfm_paper_datasets")
BATCHES = ("20221123", "20221127", "20221130", "20221205", "20221210", "20221210_GFP")
OLD_ROOTS = tuple(Path(p) / "neurobiology/zimmer/ulises/wbfm"
                  for p in ("/scratch", "/lisc/scratch", "/lisc/data/scratch"))
FIELDS = {
    "project_config.yaml": {
        "parent_data_folder", "red_bigtiff_fname", "green_bigtiff_fname",
        "behavior_bigtiff_fname", "red_fname", "green_fname", "behavior_fname",
        "red_background_fname", "green_background_fname",
    },
    "preprocessing_config.yaml": {"background_fname_red", "background_fname_green"},
}


def verify(args):
    pairs = [(args.source_root / batch, args.archive_root / batch) for batch in BATCHES]
    for source, dest in pairs:
        if not source.is_dir() or not dest.is_dir():
            raise ValueError(f"Both batch directories must be accessible: {source} and {dest}")
        if source.samefile(dest):
            raise ValueError(f"Source and archive are the same directory: {source}")

    def compare(pair):
        source, dest = pair
        start = time.monotonic()
        print(f"{source.name}: starting checksum comparison", flush=True)
        cmd = ["rsync", "--checksum", "--dry-run", "--recursive", "--links",
               "--prune-empty-dirs", "--itemize-changes", "--out-format=DIFF %i %n%L",
               "--exclude=.snakemake*", "--exclude=._*", "--exclude=log_snakejob*.out",
               "--stats", "--", str(source) + "/", str(dest) + "/"]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=dict(os.environ, LC_ALL="C"))
        changes = [s for s in result.stdout.splitlines() if s.startswith("DIFF ")]
        size = re.search(r"^Total file size: ([\d,]+) bytes", result.stdout, re.MULTILINE)
        if result.returncode or not size:
            print(f"{source.name}: rsync exit {result.returncode}\n{result.stdout}", flush=True)
            return False
        nbytes = int(size[1].replace(",", ""))
        ok = nbytes > 0 and not changes
        report = [f"{source.name}: {'PASS' if ok else 'CHECK'}; {nbytes:,} source bytes; "
                  f"{len(changes)} differences; {time.monotonic() - start:.1f} seconds"]
        print("\n".join(report + changes), flush=True)
        return ok

    print(f"rsync --checksum --dry-run, {args.jobs} parallel batches\n"
          f"Scratch: {args.source_root}\nArchive: {args.archive_root}", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compare, pairs))
    return all(results)


def raw_relative_path(value, source_root):
    for root in (source_root,) + OLD_ROOTS:
        try:
            rel = Path(value).relative_to(root)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] in BATCHES and ".." not in rel.parts:
            return rel
    return None


def config_files(root):
    def on_error(error):
        raise error

    if not root.is_dir():
        raise ValueError(f"Projects directory is unavailable: {root}")
    for directory, children, names in os.walk(root, onerror=on_error):
        if "project_config.yaml" in names:
            children.clear()
            for name in FIELDS:
                if name in names:
                    yield Path(directory), Path(directory) / name
            nested = Path(directory) / "dat/preprocessing_config.yaml"
            if nested.is_file():
                yield Path(directory), nested
        else:
            children[:] = sorted(n for n in children if not n.startswith(".") and not n.endswith(".zarr"))


def plan_one(path, args, online):
    import yaml

    original = path.read_bytes()
    text = original.decode("utf-8")
    doc = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(doc, yaml.MappingNode):
        raise ValueError(f"Expected a YAML mapping in {path}")
    edits = []
    for key, node in doc.value:
        if key.value not in FIELDS[path.name] or node.tag != "tag:yaml.org,2002:str":
            continue
        rel = raw_relative_path(node.value, args.source_root)
        if rel is None:
            continue
        source, dest = args.source_root / rel, args.archive_root / rel
        if online:
            exists = dest.is_dir() if key.value == "parent_data_folder" else dest.is_file()
            if not exists:
                # Some old background timestamps were already broken on scratch.
                if (key.value in FIELDS["preprocessing_config.yaml"] and
                        (args.source_root / rel.parts[0]).is_dir() and not source.exists()
                        and not dest.exists()):
                    print(f"Unresolved background (kept): {path}  {key.value}  {node.value}")
                    continue
                raise ValueError(f"Archive target missing or wrong type: {dest} ({path}, {key.value})")
            if source.is_file() and source.stat().st_size != dest.stat().st_size:
                raise ValueError(f"Size mismatch for {dest} ({path}, {key.value})")
        start, end = node.start_mark.index, node.end_mark.index
        token = text[start:end]
        if node.value not in token:
            raise ValueError(f"Cannot safely edit the YAML spelling of {key.value} in {path}")
        edits.append((start, end, token.replace(node.value, str(dest), 1)))
        print(f"{path}  {key.value}\n  {node.value}\n  -> {dest}")
    if not edits:
        return None
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    # Check that any quoting in the new path still parses to the intended value.
    before = yaml.safe_load(original)
    after = yaml.safe_load(text)
    for field in FIELDS[path.name]:
        if before.get(field) != after.get(field):
            rel = raw_relative_path(before[field], args.source_root)
            if rel is None or after[field] != str(args.archive_root / rel):
                raise ValueError(f"Invalid remapping of {field} in {path}")
            before[field] = after[field]
    if before != after:
        raise ValueError(f"YAML changed outside the raw-data fields in {path}")
    return path, original, text.encode("utf-8"), len(edits)


def write_config(path, original, updated):
    if path.is_symlink() or path.read_bytes() != original:
        raise ValueError(f"Config is a symlink or has changed since planning: {path}")
    backup = path.with_name(path.name + ".before-ulises-work")
    try:
        with backup.open("xb") as f:
            f.write(original)
        shutil.copystat(path, backup)
    except FileExistsError:
        if backup.read_bytes() != original:
            raise ValueError(f"Existing backup differs from the current config: {backup}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(updated)
        shutil.copystat(path, tmp)
        if path.read_bytes() != original:
            raise ValueError(f"Config changed while preparing update: {path}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "plan", "apply"))
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE,
                        help="Directory on work containing the six date directories")
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--projects-root", type=Path, default=LAB / "fieseler/wbfm_projects")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 7),
                        help="Number of parallel batches in verify mode (default: 2)")
    args = parser.parse_args()
    if not args.archive_root.is_absolute():
        parser.error("--archive-root must be an absolute path")
    if args.mode == "verify":
        return 0 if verify(args) else 1
    if args.archive_root in OLD_ROOTS or args.archive_root == args.source_root:
        parser.error("Choose the migrated archive as --archive-root")
    online = args.archive_root.is_dir()
    if args.mode == "apply" and not online:
        raise ValueError(f"Archive unavailable: {args.archive_root}")
    if not online:
        print(f"Offline preview; archive targets are unverified: {args.archive_root}")
    changes = []
    projects = set()
    for project, path in config_files(args.projects_root):
        plan = plan_one(path, args, online)
        if plan:
            changes.append(plan)
            projects.add(project)
    if args.mode == "apply":
        for path, original, updated, _ in changes:
            write_config(path, original, updated)
    print(f"{args.mode}: {sum(p[3] for p in changes)} fields in {len(changes)} configs "
          f"across {len(projects)} projects.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
