"""
Experimental reader for WBFM NWB files. Selected with full_pynwb_read=False.

Opening a wbfm NWB file with plain ``NWBHDF5IO(...).read()`` took ~90 s for a 38 MB Zimmer file. Main cause:
hdmf 3.14 / pynwb 2.8 call ``get_type_map()`` in every field setter of every container that is constructed
(``AbstractContainer._setter`` -> ``_get_type_map()`` -> ``_field_config``). ``get_type_map()`` returns a
*deepcopy* of the global type map, which merges and re-registers every type: ~20 ms per call, ~1000s of calls
per file. ``_field_config`` only reads ``type_map.type_config`` (the TermSet configuration), so one copy per
read gives the same result. hdmf fixed this upstream in 4.2.0 ("Fixed a performance regression that affected
calling setters of HDMF Common data types"; ``get_type_map(copy=...)``), which needs a newer Python than ours.
See :func:`single_type_map_copy`.

The second cause is the file layout: the writer (``convert_traces_and_tracking_to_nwb``) stores one
``PlaneSegmentation`` per volume ('Seg_tpoint_<t>' in the ImageSegmentation 'CalciumSeriesSegmentationCoords').
hdmf builds and constructs each of these small tables (5 builders + 5 containers, each through docval) at ~20 ms
per time point, i.e. ~35 s for 1667 volumes, even after the fix above. The only thing wbfm reads from them is the
centroid table ``voxel_mask``. :class:`NWBHDF5IOSkipPerTimepointTables` therefore lets pynwb read everything
except these per-time-point tables, and :func:`read_plane_segmentation_voxel_masks` reads their ``voxel_mask``
datasets directly (one h5py dataset read each, which is also what pynwb does under the hood).

Third, on files with image data (25 GB): hdmf asks h5py for the ``.name`` of the cached spec group, which it opens by
dereferencing an object reference. Such objects have no known path, so HDF5 searches the whole file for one: ~55 s
per call on the 25 GB Zimmer file, 5 calls per open. :class:`H5FileWithPathReferences` returns root-level reference
targets opened by path instead.
"""
import contextlib
import logging
import threading
from typing import Dict, Optional

import h5py
from pynwb import NWBHDF5IO

logger = logging.getLogger(__name__)

# ImageSegmentation holding one PlaneSegmentation (centroid table) per time point; see convert_traces_and_tracking_to_nwb
PER_TIMEPOINT_SEGMENTATION_PATH = '/processing/CalciumActivity/CalciumSeriesSegmentationCoords'

_patch_lock = threading.RLock()
_patch_depth = 0
_patch_originals = {}


def _type_map_owner_classes():
    """(class, module-level get_type_map function) pairs whose ``_get_type_map`` deepcopies a global type map"""
    owners = []
    try:
        import pynwb
        import pynwb.core
        if '_get_type_map' in vars(pynwb.core.NWBMixin):
            owners.append((pynwb.core.NWBMixin, pynwb.get_type_map))
    except (ImportError, AttributeError):
        pass
    try:
        import hdmf.common
        import hdmf.container
        if '_get_type_map' in vars(hdmf.container.AbstractContainer):
            owners.append((hdmf.container.AbstractContainer, hdmf.common.get_type_map))
    except (ImportError, AttributeError):
        pass
    return owners


@contextlib.contextmanager
def single_type_map_copy():
    """
    Within this context, containers reuse one copy of the global pynwb / hdmf type map instead of deep-copying it
    on every attribute assignment.

    Equivalence: ``Container._get_type_map()`` is only used by the field setters, which pass it to
    ``_field_config``; that reads ``type_map.type_config`` (empty unless ``pynwb.load_type_config`` was called)
    and, only when a configuration is loaded, looks up object mappers. One copy taken at entry is identical to a
    fresh copy as long as nobody loads or unloads a type configuration while the context is open (the context only
    wraps a single ``read()`` call). Nested / concurrent use is reference counted; the original methods are
    restored when the outermost context exits.

    Only class attributes that exist are patched, so on hdmf/pynwb versions without ``_get_type_map`` this is a
    no-op.
    """
    global _patch_depth
    with _patch_lock:
        if _patch_depth == 0:
            for cls, get_type_map in _type_map_owner_classes():
                cached = get_type_map()
                _patch_originals[cls] = vars(cls)['_get_type_map']
                cls._get_type_map = (lambda tm: (lambda self: tm))(cached)
        _patch_depth += 1
    try:
        yield
    finally:
        with _patch_lock:
            _patch_depth -= 1
            if _patch_depth == 0:
                for cls, original in _patch_originals.items():
                    cls._get_type_map = original
                _patch_originals.clear()


class H5FileWithPathReferences(h5py.File):
    """
    h5py.File whose ``file[reference]`` returns the target opened by its path when the target is a direct child of
    the root group (e.g. the cached spec group '/specifications').

    Why: an object opened by dereferencing an object reference has no known path, so h5py's ``.name`` (HDF5's
    H5Iget_name) searches the whole file for it, for that object and every child opened from it. hdmf does this
    for the cached spec group on every open (once in read_builder, once per namespace in load_namespaces): ~1 s
    each on the 38 MB Zimmer file and ~10-55 s each on the 25 GB file with image data. The object returned is
    the same HDF5 object (same id); only its path is known.

    Pass it to NWBHDF5IO via ``file=``; see open_h5_file_for_reading.
    """

    def __getitem__(self, name):
        obj = super().__getitem__(name)
        if isinstance(name, h5py.Reference) and not isinstance(name, h5py.RegionReference):
            for key in super().__getitem__('/'):
                if isinstance(self.get(key, getlink=True), h5py.HardLink) and self.get(key).id == obj.id:
                    return super().__getitem__('/' + key)
        return obj


def open_h5_file_for_reading(path) -> H5FileWithPathReferences:
    """Open an NWB file read-only the way hdmf's HDF5IO does (same chunk cache size), for NWBHDF5IO(file=...)"""
    from hdmf.backends.hdf5.h5tools import RDCC_NBYTES
    return H5FileWithPathReferences(path, 'r', rdcc_nbytes=RDCC_NBYTES)


def _referenced_addresses(obj, exclude: str = None) -> set:
    """
    HDF5 addresses of the targets of object-reference attributes of obj or anything below it, not descending into
    the group at path exclude (nor following soft/external links). Uses addresses, not names: the name of a
    dereferenced object is expensive (see H5FileWithPathReferences).
    """
    targets = set()
    stack = [obj]
    while stack:
        o = stack.pop()
        for value in o.attrs.values():
            if isinstance(value, h5py.Reference) and not isinstance(value, h5py.RegionReference) and value:
                targets.add(h5py.h5o.get_info(o.file[value].id).addr)
        if isinstance(o, h5py.Group):
            for key in o:
                if not isinstance(o.get(key, getlink=True), h5py.HardLink):
                    continue
                sub = o[key]
                if sub.name != exclude:
                    stack.append(sub)
    return targets


def find_per_timepoint_tables(h5_file: h5py.File, path: str = PER_TIMEPOINT_SEGMENTATION_PATH) -> Dict[str, str]:
    """
    PlaneSegmentation groups (name -> absolute path) inside the ImageSegmentation at path that can be left out of
    the pynwb object: all hard-linked children except the targets of object references from elsewhere in the same
    processing module (Seg_tpoint_0, which the RoiResponseSeries 'rois' DynamicTableRegions point to).

    The children are not opened (opening 1667 groups costs ~25 s on the 25 GB file with image data): by the NWB
    schema an ImageSegmentation only holds PlaneSegmentations, and the link table gives each child's address.
    A reference from outside the processing module to a skipped table would still work: hdmf builds the target of a
    reference on demand.
    """
    group = h5_file.get(path)
    if not isinstance(group, h5py.Group) or group.attrs.get('neurodata_type') != 'ImageSegmentation':
        return {}
    # Each table's voxel_mask_index references its own voxel_mask, so do not look inside the tables
    referenced = _referenced_addresses(group.parent, exclude=group.name)
    out = {}
    for key in group:
        link = group.id.links.get_info(key.encode())
        if link.type != h5py.h5l.TYPE_HARD or link.u in referenced:
            continue
        out[key] = f"{group.name}/{key}"
    return out


class NWBHDF5IOSkipPerTimepointTables(NWBHDF5IO):
    """
    NWBHDF5IO that does not build or construct the per-time-point PlaneSegmentation tables of a wbfm file
    (see find_per_timepoint_tables); everything else is read by pynwb as usual.

    The resulting NWBFile's 'CalciumSeriesSegmentationCoords' then holds only the referenced table(s) (Seg_tpoint_0).
    The skipped tables are listed in ``skipped_per_timepoint_tables`` (name -> HDF5 path), and
    read_plane_segmentation_voxel_masks merges them back in for wbfm's own readers.

    Meant for mode='r' (the pynwb object is incomplete, so do not write it back).

    This overrides HDF5IO.read_builder to pass extra paths to hdmf's own 'ignore' mechanism (used by hdmf for the
    cached spec group). It needs the private HDF5IO attributes ``__read`` and ``__read_group`` (hdmf 3.x); if
    they are missing, it falls back to the normal full read.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skipped_per_timepoint_tables: Dict[str, str] = {}

    def read_builder(self):
        read_cache = getattr(self, '_HDF5IO__read', None)
        read_group = getattr(self, '_HDF5IO__read_group', None)
        h5_file = self._file
        if read_cache is None or read_group is None or h5_file is None:
            logger.warning("hdmf internals changed (HDF5IO.__read / __read_group not found); "
                           "reading the NWB file fully, which is slow for files with per-time-point tables")
            self.skipped_per_timepoint_tables = {}
            return super().read_builder()
        f_builder = read_cache.get(h5_file)
        if f_builder is None:
            from hdmf.backends.hdf5.h5tools import ROOT_NAME, SPEC_LOC_ATTR
            # Same as HDF5IO.read_builder, plus the per-time-point tables
            skipped = find_per_timepoint_tables(h5_file)
            ignore = set(skipped.values())
            specloc = h5_file.attrs.get(SPEC_LOC_ATTR)
            if specloc is not None:
                ignore.add(h5_file[specloc].name)
            f_builder = read_group(h5_file, ROOT_NAME, ignore=ignore)
            read_cache[h5_file] = f_builder
            self.skipped_per_timepoint_tables = skipped
        return f_builder


def read_plane_segmentation_voxel_masks(image_segmentation, read_io: Optional[NWBHDF5IO] = None) -> dict:
    """
    voxel_mask tables (name -> numpy structured array, one row per voxel) of all PlaneSegmentations in an
    ImageSegmentation, including the ones NWBHDF5IOSkipPerTimepointTables left out of the pynwb object.

    Order: HDF5 group order (that is also pynwb's order) when tables were skipped, otherwise pynwb's order.
    """
    from_pynwb = {name: ps.voxel_mask.data[:] for name, ps in image_segmentation.plane_segmentations.items()}
    skipped = getattr(read_io, 'skipped_per_timepoint_tables', None) or {}
    if not skipped or image_segmentation.name != PER_TIMEPOINT_SEGMENTATION_PATH.split('/')[-1]:
        return from_pynwb
    h5_file = read_io._file
    group = h5_file[PER_TIMEPOINT_SEGMENTATION_PATH]
    out = {}
    for key in group:
        if key in from_pynwb:
            out[key] = from_pynwb[key]
        elif key in skipped:
            try:
                voxel_mask = h5_file[f"{skipped[key]}/voxel_mask"]
            except KeyError as e:
                raise KeyError(f"{skipped[key]} has no voxel_mask; read with full_pynwb_read=True") from e
            out[key] = voxel_mask[:]
    missing = set(from_pynwb) - set(out)
    if missing:
        raise ValueError(f"PlaneSegmentations {sorted(missing)} are in the pynwb object but not in "
                         f"{PER_TIMEPOINT_SEGMENTATION_PATH}")
    return out


def read_experimental_nwb(path):
    """Open a read-only, partial NWBFile using the version-specific WBFM shortcuts."""
    with single_type_map_copy():
        h5_file = open_h5_file_for_reading(path)
        try:
            io = NWBHDF5IOSkipPerTimepointTables(path, mode='r', load_namespaces=True, file=h5_file)
            return io, io.read()
        except BaseException:
            h5_file.close()
            raise
