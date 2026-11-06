"""
Faster reading of wbfm NWB files through pynwb.

Opening a wbfm NWB file with plain ``NWBHDF5IO(...).read()`` took ~90 s for a 38 MB Zimmer file. Main cause:
hdmf 3.14 / pynwb 2.8 call ``get_type_map()`` in every field setter of every container that is constructed
(``AbstractContainer._setter`` -> ``_get_type_map()`` -> ``_field_config``). ``get_type_map()`` returns a
*deepcopy* of the global type map, which merges and re-registers every type: ~20 ms per call, ~1000s of calls
per file. ``_field_config`` only reads ``type_map.type_config`` (the TermSet configuration), so one copy per
read gives the same result. hdmf fixed this upstream in 4.2.0 ("Fixed a performance regression that affected
calling setters of HDMF Common data types"; ``get_type_map(copy=...)``), which needs a newer Python than ours.
See :func:`single_type_map_copy`.
"""
import contextlib
import threading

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
