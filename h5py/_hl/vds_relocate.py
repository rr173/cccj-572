# This file is part of h5py, a Python interface to the HDF5 library.
#
# http://www.h5py.org
#
# License:  Standard 3-clause BSD; see "license.txt" for full license terms
#           and contributor agreement.

"""
Relocation and verification of virtual dataset (VDS) observation matrices.

The two entry points are:

* :func:`relocate_virtual_dataset` -- rebuild a (possibly multi-layer) virtual
  dataset in a new archive file, redirecting every leaf dataset from its old
  file path to a caller-supplied new path.
* :func:`verify_window` -- read a 1-D segment or 2-D rectangle out of a
  relocated product and distinguish real source values, intentionally empty
  positions and positions whose source could not be read.

Only fixed-size, one or two dimensional 32-bit signed integer datasets are
supported.  Virtual mappings may point at further virtual datasets, in the
same file or in other files, and ultimately resolve to regular leaf datasets.
Mappings are single, regular (contiguous or evenly strided) hyperslabs; the
target selections inside one virtual dataset do not overlap.
"""

from __future__ import annotations

import enum
import os
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .. import h5d, h5p, h5s
from ..h5t import py_create
from .dataset import Dataset
from .files import File
from .vds import VDSmap


__all__ = [
    "RelocationError",
    "ReadStatus",
    "ReadIssue",
    "WindowReport",
    "relocate_virtual_dataset",
    "verify_window",
]


SUPPORTED_DTYPE = np.dtype(np.int32)
MAX_RANK = 2
# Group inside the product file holding the recreated intermediate virtual
# datasets (every layer below the root).  The root keeps its original path.
_INTERMEDIATE_GROUP = "/__h5py_relocated_vds__"

# Sentinel spec meaning "these are flat C-order ordinals; expand with the
# child dataset's own shape once it is open".
_FLAT = object()


class RelocationError(Exception):
    """Raised when a virtual dataset cannot be relocated or opened.

    Typical causes are truncated or unreadable index files, reference cycles,
    selections that are not regular hyperslabs, overlapping target selections,
    an unknown leaf file path, or a dataset whose type or dimensions are not
    supported.  The product file is never replaced when relocation raises this.
    """


class ReadStatus(enum.IntEnum):
    """Classification of each position returned by :func:`verify_window`.

    Members are plain integers, so result arrays compare and serialise
    without custom handling; the names can also be looked up from a value.
    """

    SOURCE = 0
    """The position is backed by a leaf dataset and was read successfully.

    A source value equal to a fill value is still delivered as
    :attr:`SOURCE`: the value is the genuine observation.
    """

    EMPTY = 1
    """The position is not mapped at the layer where resolution stops.

    The delivered value is that layer's fill value; this is an intentionally
    blank measurement position.
    """

    ERROR = 2
    """The position has a source, but the source could not be read.

    The delivered value is the root dataset's fill value; details are in
    :attr:`WindowReport.issues`.
    """


@dataclass
class ReadIssue:
    """One reason a set of matrix positions could not be read."""

    coordinates: np.ndarray
    """Absolute matrix coordinates (relative to the root dataset), shape
    ``(n, rank)``."""

    file_name: str
    """The new-location file that failed to provide the data."""

    dataset_name: str
    """The dataset within *file_name* that should have provided the data."""

    reason: str
    """Human readable explanation (missing file, truncation, checksum ...)."""

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"ReadIssue(n={len(self.coordinates)}, file={self.file_name!r}, "
            f"dataset={self.dataset_name!r}, reason={self.reason!r})"
        )


@dataclass
class WindowReport:
    """Result of verifying one window of a relocated product."""

    values: np.ndarray
    """Observation values for the window, shaped like the requested window."""

    status: np.ndarray
    """Per-position :class:`ReadStatus`, same shape as :attr:`values`."""

    issues: list = field(default_factory=list)
    """Every unreadable source touching the window (may be empty)."""

    @property
    def ok(self) -> bool:
        """True when no position in the window had an unreadable source."""
        return not self.issues

    @property
    def source_mask(self) -> np.ndarray:
        return self.status == ReadStatus.SOURCE

    @property
    def empty_mask(self) -> np.ndarray:
        return self.status == ReadStatus.EMPTY

    @property
    def error_mask(self) -> np.ndarray:
        return self.status == ReadStatus.ERROR


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _as_tuple(shape):
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(x) for x in shape)


def _check_supported(dtype, shape, maxshape, where):
    """Validate the fixed-size 1/2-D int32 restriction."""
    if np.dtype(dtype) != SUPPORTED_DTYPE:
        raise RelocationError(
            f"{where}: only int32 datasets are supported, got {dtype!r}"
        )
    rank = len(shape)
    if rank < 1 or rank > MAX_RANK:
        raise RelocationError(
            f"{where}: only 1-D or 2-D datasets are supported, rank {rank}"
        )
    if (maxshape is None or None in maxshape
            or tuple(maxshape) != tuple(shape)):
        raise RelocationError(
            f"{where}: only fixed-size datasets are supported"
        )


def _regular_hyperslab(space, where):
    """Return ``(start, stride, count, block)`` for a single regular slab.

    A whole-dataset selection (``SEL_ALL``) is reported as one block.
    """
    sel_type = space.get_select_type()
    if sel_type == h5s.SEL_ALL:
        shape = space.get_simple_extent_dims()
        zeros = tuple(0 for _ in shape)
        ones = tuple(1 for _ in shape)
        return zeros, ones, ones, tuple(int(x) for x in shape)
    if sel_type != h5s.SEL_HYPERSLABS \
            or not space.is_regular_hyperslab():
        raise RelocationError(
            f"{where}: only regular (contiguous or evenly strided) hyperslab "
            "mappings are supported"
        )
    start, stride, count, block = space.get_regular_hyperslab()
    return (
        tuple(int(x) for x in start),
        tuple(int(x) for x in stride),
        tuple(int(x) for x in count),
        tuple(int(x) for x in block),
    )


def _check_bounds(shape, start, stride, count, block, where):
    for dim, (n, s, st, c, b) in enumerate(
        zip(shape, start, stride, count, block)
    ):
        if c < 1 or b < 1 or st < 1 or s < 0:
            raise RelocationError(f"{where}: illegal hyperslab selection")
        if s + (c - 1) * st + (b - 1) >= n:
            raise RelocationError(
                f"{where}: hyperslab selection exceeds dataset extent on "
                f"axis {dim}"
            )


def _check_disjoint(mappings, shape, where):
    """Check that virtual selections of one layer do not overlap, using
    HDF5's own union bookkeeping."""
    union = None
    total = 0
    for mapping in mappings:
        npoints = mapping.vspace.get_select_npoints()
        total += npoints
        if union is None:
            union = mapping.vspace.copy()
        else:
            union.modify_select(mapping.vspace, h5s.SELECT_OR)
    if union is not None and union.get_select_npoints() != total:
        raise RelocationError(
            f"{where}: overlapping target selections in a virtual dataset"
        )
    if union is not None:
        lo_bounds, hi_bounds = union.get_select_bounds()
        for dim, hi in enumerate(hi_bounds):
            if int(hi) >= shape[dim]:
                raise RelocationError(
                    f"{where}: virtual selection exceeds dataset extent"
                )


def _fill_value(dset):
    """Python-int fill value configured on a dataset (HDF5 default is 0)."""
    plist = dset.id.get_create_plist()
    if plist.fill_value_defined() == h5d.FILL_VALUE_UNDEFINED:
        return 0
    buf = np.empty((), dtype=SUPPORTED_DTYPE)
    plist.get_fill_value(buf)
    return int(buf.item())


def _flatten(coords, shape):
    """Row-major flat indices; *coords* has shape ``(n, rank)``."""
    flat = np.zeros(len(coords), dtype=np.int64)
    multiplier = 1
    for axis in range(len(shape) - 1, -1, -1):
        flat += coords[:, axis].astype(np.int64) * multiplier
        multiplier *= shape[axis]
    return flat


def _unflatten(flat, shape):
    """Inverse of :func:`_flatten`."""
    flat = np.asarray(flat, dtype=np.int64).copy()
    coords = np.empty((len(flat), len(shape)), dtype=np.int64)
    for axis, dim in enumerate(shape):
        divisor = int(np.prod(shape[axis + 1:])) if axis + 1 < len(shape) \
            else 1
        coords[:, axis] = flat // divisor
        flat %= divisor
    return coords


def _regular_coords(start, stride, count, block):
    """All coordinates covered by a regular hyperslab, C order, shape
    ``(n, rank)``."""
    axis_values = []
    for s, st, c, b in zip(start, stride, count, block):
        starts = s + np.arange(c, dtype=np.int64) * st
        axis_values.append(
            (starts[:, None] + np.arange(b, dtype=np.int64)).reshape(-1)
        )
    grids = np.meshgrid(*axis_values, indexing="ij")
    return np.stack([g.reshape(-1) for g in grids], axis=1)


def _slab_coords(start, stride, count, block):
    """The selection's coordinates in C-order enumeration (shape n x rank)."""
    return _regular_coords(start, stride, count, block)


# ---------------------------------------------------------------------------
# Virtual graph inspection
# ---------------------------------------------------------------------------


@dataclass
class _Node:
    file_name: str
    dataset_name: str
    shape: tuple
    maxshape: tuple
    fill_value: int
    mappings: list  # list of VDSmap with absolute file names


def _resolve_ref(container_file, stored_name):
    """Absolute path for the file name stored in a virtual mapping."""
    if stored_name == ".":
        return container_file
    if os.path.isabs(stored_name):
        return os.path.abspath(stored_name)
    return os.path.abspath(
        os.path.join(os.path.dirname(container_file), stored_name)
    )


@contextmanager
def _open_ro(path):
    try:
        handle = File(path, mode="r")
    except Exception as exc:
        raise RelocationError(
            f"cannot open file {path!r}: {exc}"
        ) from exc
    try:
        yield handle
    finally:
        handle.close()


def _read_mappings(dset, container_file):
    dcpl = dset.id.get_create_plist()
    mappings = []
    for i in range(dcpl.get_virtual_count()):
        mappings.append(
            VDSmap(
                dcpl.get_virtual_vspace(i),
                _resolve_ref(container_file, dcpl.get_virtual_filename(i)),
                dcpl.get_virtual_dsetname(i),
                dcpl.get_virtual_srcspace(i),
            )
        )
    return mappings


def _open_node(file_name, dataset_name, where):
    with _open_ro(file_name) as f:
        try:
            obj = f[dataset_name]
        except Exception as exc:
            raise RelocationError(
                f"{where}: dataset {dataset_name!r} cannot be read in "
                f"{file_name!r}: {exc}"
            ) from exc
        if not isinstance(obj, Dataset):
            raise RelocationError(
                f"{where}: {dataset_name!r} in {file_name!r} is not a dataset"
            )
        if obj.id.get_create_plist().get_layout() != h5d.VIRTUAL:
            raise RelocationError(
                f"{where}: {dataset_name!r} in {file_name!r} is not a "
                "virtual dataset"
            )
        return _Node(
            file_name=file_name,
            dataset_name=dataset_name,
            shape=obj.shape,
            maxshape=obj.maxshape,
            fill_value=_fill_value(obj),
            mappings=_read_mappings(obj, file_name),
        )


def _slab_npoints(count, block):
    return int(np.prod(count)) * int(np.prod(block))


def _source_selection(mapping, where):
    """Interpret the source-side selection of one virtual mapping.

    HDF5 stores two equivalent shapes:

    * an explicit regular hyperslab over the source dataset, or
    * a rank-0 "all" selection (used by the high-level API when an entire
      source dataset is mapped), whose real extent is that of the
      referenced dataset.

    Returns ``(slab, src_extent_or_None)``.  The extent is ``None`` for the
    all-selection and is filled in once the referenced dataset is opened.
    """
    space = mapping.src_space
    if space.get_simple_extent_ndims() == 0 \
            and space.get_select_type() == h5s.SEL_ALL:
        return None, None
    slab = _regular_hyperslab(space, where)
    return slab, space.get_simple_extent_dims()


def _check_source_against_child(mapping, src_slab, child_shape, where):
    """Validate a source selection against the real referenced dataset.

    The read-back source space may be enlarged to the selection's bounding
    box, so per-space bounds checks alone cannot detect a selection that
    runs past the actual dataset extent.  The all-selection must cover the
    whole child dataset exactly.
    """
    if src_slab is None:
        n_selected = int(mapping.vspace.get_select_npoints())
        if n_selected != int(np.prod(child_shape)):
            raise RelocationError(
                f"{where}: whole-dataset source selects {n_selected} "
                f"elements but referenced dataset has "
                f"{int(np.prod(child_shape))}"
            )
        return
    s_start, s_stride, s_count, s_block = src_slab
    if len(s_start) != len(child_shape):
        # Rank-changing mappings are expressed as a whole-dataset source; a
        # clipped hyperslab always keeps the child rank.
        raise RelocationError(
            f"{where}: source selection rank does not match referenced "
            "dataset"
        )
    _check_bounds(
        child_shape, s_start, s_stride, s_count, s_block,
        where + " (source vs referenced dataset)",
    )


def _validate_node(node):
    """Validate type/size and every mapping selection in one virtual layer.

    Returns ``[(mapping, v_slab, src_slab, src_extent), ...]`` where
    ``src_slab``/``src_extent`` may be ``None`` for an all-source mapping.
    """
    where = f"{node.file_name!r}:{node.dataset_name}"
    _check_supported(
        SUPPORTED_DTYPE, node.shape, node.maxshape, where
    )
    parsed = []
    for index, mapping in enumerate(node.mappings):
        mwhere = f"{where} mapping {index}"
        v_slab = _regular_hyperslab(mapping.vspace, mwhere)
        src_slab, src_extent = _source_selection(mapping, mwhere)
        v_start, v_stride, v_count, v_block = v_slab
        _check_bounds(
            node.shape, v_start, v_stride, v_count, v_block, mwhere
        )
        if src_slab is not None:
            s_start, s_stride, s_count, s_block = src_slab
            # Real-extent bounds are checked once the referenced dataset is
            # opened; here only the element counts must agree.
            if _slab_npoints(s_count, s_block) != \
                    _slab_npoints(v_count, v_block):
                raise RelocationError(
                    f"{mwhere}: source and target selections select a "
                    "different number of elements"
                )
        parsed.append((mapping, v_slab, src_slab, src_extent))
    _check_disjoint(node.mappings, node.shape, where)
    return parsed


# ---------------------------------------------------------------------------
# Relocation
# ---------------------------------------------------------------------------

def _validate_leaf(dset, file_name, dataset_name):
    where = f"{file_name!r}:{dataset_name!r}"
    _check_supported(dset.dtype, dset.shape, dset.maxshape, where)
    if dset.id.get_create_plist().get_layout() == h5d.VIRTUAL:
        raise RelocationError(f"{where}: expected a terminal leaf dataset")


def _create_virtual(handle, name, shape, fill_value, entries):
    """Create a virtual dataset from ``(vspace, file, dset, srcspace)``."""
    # HDF5 does not create missing parent groups for H5Dcreate2.
    parent = name.rsplit("/", 1)[0] if "/" in name else ""
    if parent:
        handle.require_group(parent)
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_layout(h5d.VIRTUAL)
    dcpl.set_fill_value(np.array([fill_value], dtype=SUPPORTED_DTYPE))
    for vspace, file_name, dset_name, srcspace in entries:
        dcpl.set_virtual(
            vspace,
            os.fsencode(file_name),
            dset_name.encode("utf-8"),
            srcspace,
        )
    space = h5s.create_simple(shape)
    type_id = py_create(SUPPORTED_DTYPE, logical=True)
    h5d.create(
        handle.id,
        name=name.encode("utf-8"),
        tid=type_id,
        space=space,
        dcpl=dcpl,
    )


def _topological_order(nodes, root_key):
    """Post-order DFS: referenced layers before their parents."""
    order = []
    visited = set()

    def visit(key):
        if key in visited:
            return
        visited.add(key)
        _node, parsed = nodes[key]
        for mapping, _v, _s, _ext in parsed:
            child = (mapping.file_name, mapping.dset_name)
            if child in nodes:
                visit(child)
        order.append(key)

    visit(root_key)
    return order


def relocate_virtual_dataset(root_file, root_dataset, path_map, target_file):
    """Relocate a virtual dataset graph into *target_file*.

    Parameters
    ----------
    root_file : str
        File containing the existing root virtual dataset.
    root_dataset : str
        Path of the root virtual dataset inside *root_file*.
    path_map : dict
        Mapping from the absolute old path of every terminal leaf data file
        to its new absolute path.  Leaf files in different directories may
        share a name: they are distinguished by their absolute old paths.
        Intermediate index files need not appear -- their virtual layers are
        recreated inside *target_file*.
    target_file : str
        Product file to write.  It is replaced atomically only after the
        whole relocation succeeds; an existing product is left untouched on
        any error.

    Returns
    -------
    str
        The path of the written product file.
    """
    root_file = os.path.abspath(root_file)
    target_file = os.path.abspath(target_file)
    norm_map = {
        os.path.abspath(old): os.path.abspath(new)
        for old, new in path_map.items()
    }
    if len(norm_map) != len(path_map):
        raise RelocationError("duplicate old paths in path_map")
    if not norm_map:
        raise RelocationError("path_map must contain at least one leaf file")

    root_key = (root_file, root_dataset)

    # 1. Walk the whole graph with a recursive depth-first search.  The gray
    #    set marks nodes whose expansion is in progress, so any edge back
    #    into it is a reference cycle; black nodes are fully validated.
    nodes = {}          # key -> (node, parsed mappings)
    gray = set()
    black = set()
    leaf_info = {}      # (file, dset) -> (old_file, dset_name)

    def visit(key):
        if key in black:
            return
        if key in gray:
            raise RelocationError(
                "reference cycle detected through virtual dataset "
                f"{key[0]!r}:{key[1]!r}"
            )
        gray.add(key)
        node = _open_node(
            key[0], key[1],
            where=f"root {root_file!r}:{root_dataset!r}",
        )
        parsed = _validate_node(node)
        nodes[key] = (node, parsed)
        for mapping, _v, src_slab, _ext in parsed:
            child = (mapping.file_name, mapping.dset_name)
            with _open_ro(mapping.file_name) as cf:
                try:
                    child_obj = cf[mapping.dset_name]
                except Exception as exc:
                    raise RelocationError(
                        f"reference {mapping.dset_name!r} in "
                        f"{mapping.file_name!r} cannot be read: {exc}"
                    ) from exc
                if not isinstance(child_obj, Dataset):
                    raise RelocationError(
                        f"reference {mapping.dset_name!r} in "
                        f"{mapping.file_name!r} is not a dataset"
                    )
                _check_source_against_child(
                    mapping, src_slab, child_obj.shape,
                    f"{key[0]!r}:{key[1]!r}",
                )
                if child_obj.id.get_create_plist().get_layout() == h5d.VIRTUAL:
                    visit(child)
                else:
                    _validate_leaf(
                        child_obj, mapping.file_name, mapping.dset_name
                    )
                    leaf_info[child] = (
                        mapping.file_name, mapping.dset_name,
                        child_obj.shape,
                    )
        gray.remove(key)
        black.add(key)

    visit(root_key)

    # 2. Every terminal leaf file needs an explicit new location.
    leaf_files = {old for old, _d, _shape in leaf_info.values()}
    missing = sorted(leaf_files - set(norm_map))
    if missing:
        raise RelocationError(
            "no new path supplied for leaf data file(s): "
            + ", ".join(repr(p) for p in missing)
        )
    unused = sorted(set(norm_map) - leaf_files)
    if unused:
        raise RelocationError(
            "path_map entries are not referenced by any leaf dataset: "
            + ", ".join(repr(p) for p in unused)
        )

    # 3. New-location leaves must exist and keep path, dtype and dimensions.
    leaf_targets = {}
    for (old_file, dset_name), (_of, _dn, old_shape) in leaf_info.items():
        new_file = norm_map[old_file]
        with _open_ro(new_file) as nf:
            try:
                nd = nf[dset_name]
            except Exception as exc:
                raise RelocationError(
                    f"new leaf file {new_file!r} cannot provide dataset "
                    f"{dset_name!r}: {exc}"
                ) from exc
            _validate_leaf(nd, new_file, dset_name)
            if nd.shape != old_shape:
                raise RelocationError(
                    f"new leaf dataset {dset_name!r} in {new_file!r} has "
                    f"shape {nd.shape}, expected {old_shape} from "
                    f"{old_file!r}"
                )
            leaf_targets[(old_file, dset_name)] = (new_file, nd.shape)

    # 4. Build into a temporary sibling file, then atomically replace.
    target_dir = os.path.dirname(target_file) or "."
    os.makedirs(target_dir, exist_ok=True)
    tmp_path = os.path.join(
        target_dir, f".{os.path.basename(target_file)}.tmp-{os.getpid()}"
    )
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    name_for_key = {root_key: root_dataset}
    index = 0
    for key in nodes:
        if key == root_key:
            continue
        name_for_key[key] = f"{_INTERMEDIATE_GROUP}/layer_{index:04d}"
        index += 1

    try:
        with File(tmp_path, mode="w") as out:
            for key in _topological_order(nodes, root_key):
                node, parsed = nodes[key]
                entries = []
                for mapping, _v, src_slab, src_extent in parsed:
                    child = (mapping.file_name, mapping.dset_name)
                    if child in name_for_key:
                        # Recreated intermediate layer living in this file.
                        out_file = "."
                        out_dset = name_for_key[child]
                        real_child_shape = nodes[child][0].shape
                    else:
                        out_file, real_child_shape = leaf_targets[child]
                        out_dset = mapping.dset_name
                    if src_slab is None:
                        # Rank-0 all placeholder: the source selection covers
                        # the referenced dataset entirely, so its element count
                        # must equal the real dataset size.
                        n_selected = int(mapping.vspace.get_select_npoints())
                        real_size = int(np.prod(real_child_shape))
                        if n_selected != real_size:
                            raise RelocationError(
                                f"whole-dataset source for {out_dset!r} in "
                                f"{out_file!r} selects {n_selected} elements "
                                f"but the dataset has {real_size}"
                            )
                        src_space = h5s.create_simple(real_child_shape)
                    else:
                        # Explicit slab: the read-back space is clipped to the
                        # selection's bounding box, and its slab parameters are
                        # relative to that box.  Recreate that exact space.
                        src_space = h5s.create_simple(src_extent)
                        s_start, s_stride, s_count, s_block = src_slab
                        src_space.select_hyperslab(
                            start=s_start, stride=s_stride,
                            count=s_count, block=s_block,
                        )
                    entries.append(
                        (
                            mapping.vspace.copy(),
                            out_file,
                            out_dset,
                            src_space,
                        )
                    )
                _create_virtual(
                    out, name_for_key[key], node.shape,
                    node.fill_value, entries,
                )
        os.replace(tmp_path, target_file)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return target_file


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _parse_window(window, rank, shape):
    if isinstance(window, slice):
        window = (window,)
    if not isinstance(window, (tuple, list)) or len(window) != rank:
        raise ValueError(
            f"window must contain {rank} slice(s) for this dataset"
        )
    bounds = []
    for axis, sl in enumerate(window):
        if not isinstance(sl, slice):
            raise ValueError("each window component must be a slice")
        if sl.step is not None and sl.step != 1:
            raise ValueError("only contiguous windows (step 1) are supported")
        lo = 0 if sl.start is None else sl.start
        hi = shape[axis] if sl.stop is None else sl.stop
        if not (0 <= lo <= hi <= shape[axis]):
            raise ValueError(
                f"window axis {axis} out of bounds for shape {shape}"
            )
        bounds.append((int(lo), int(hi)))
    return tuple(bounds)


def _window_ordinals(bounds, shape):
    axes = [np.arange(lo, hi, dtype=np.int64) for lo, hi in bounds]
    grids = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([g.reshape(-1) for g in grids], axis=1)
    return np.sort(_flatten(coords, shape))


def _read_leaf(dset, src_shape, src_coords, root_coords,
               file_name, dset_name):
    """Read *src_coords* (shape ``(n, rank)``) from a leaf dataset, isolating
    unreadable chunks or regions.

    Returns ``(values, ReadIssue | None)``.  Values for failed positions are
    zero; the issue carries the affected root coordinates and the reason.
    Good and bad points may share a physical dataset or chunk: the good ones
    are still delivered.
    """
    values = np.zeros(len(src_coords), dtype=SUPPORTED_DTYPE)
    layout = dset.id.get_create_plist().get_layout()

    if layout == h5d.CHUNKED:
        chunk_shape = _as_tuple(dset.id.get_create_plist().get_chunk())
        coords = src_coords
        chunk_ids = np.stack(
            [coords[:, a] // chunk_shape[a] for a in range(len(chunk_shape))],
            axis=1,
        )
        bad = np.zeros(len(coords), dtype=bool)
        reasons = []
        for chunk_id in np.unique(chunk_ids, axis=0):
            mask = np.all(chunk_ids == chunk_id, axis=1)
            lo = tuple(int(c) * chunk_shape[a]
                       for a, c in enumerate(chunk_id))
            block_shape = tuple(
                min(lo[a] + chunk_shape[a], src_shape[a]) - lo[a]
                for a in range(len(chunk_shape))
            )
            try:
                slab = h5s.create_simple(src_shape)
                slab.select_hyperslab(
                    start=lo,
                    stride=tuple(1 for _ in lo),
                    count=tuple(1 for _ in lo),
                    block=block_shape,
                )
                buf = np.empty(block_shape, dtype=SUPPORTED_DTYPE)
                dset.id.read(h5s.create_simple(block_shape), slab, buf)
            except Exception as exc:
                bad[mask] = True
                reasons.append(str(exc))
                continue
            inner = coords[mask] - np.array(lo, dtype=np.int64)
            values[mask] = buf.reshape(-1)[_flatten(inner, block_shape)]
        if bad.any():
            return values, ReadIssue(
                coordinates=root_coords[bad].copy(),
                file_name=file_name,
                dataset_name=dset_name,
                reason="; ".join(sorted(set(reasons))) or "unreadable chunk",
            )
        return values, None

    # Contiguous / compact: try all points at once, then isolate per element.
    coords = src_coords
    try:
        fspace = h5s.create_simple(src_shape)
        fspace.select_elements(coords)
        dset.id.read(
            h5s.create_simple((len(coords),)), fspace, values
        )
        return values, None
    except Exception as first_exc:
        bad = np.zeros(len(coords), dtype=bool)
        reasons = []
        for i, point in enumerate(coords):
            try:
                fs = h5s.create_simple(src_shape)
                fs.select_elements(point.reshape(1, -1))
                one = np.empty(1, dtype=SUPPORTED_DTYPE)
                dset.id.read(h5s.create_simple((1,)), fs, one)
                values[i] = one[0]
            except Exception as exc:
                bad[i] = True
                reasons.append(str(exc))
        if not bad.any():
            return values, None
        return values, ReadIssue(
            coordinates=root_coords[bad].copy(),
            file_name=file_name,
            dataset_name=dset_name,
            reason="; ".join(sorted(set(reasons))) or str(first_exc),
        )


def verify_window(product_file, dataset, window):
    """Read and verify one window of a relocated virtual dataset.

    Parameters
    ----------
    product_file : str
        File written by :func:`relocate_virtual_dataset`.
    dataset : str
        Path of the root virtual dataset inside *product_file*.
    window : slice or tuple of slices
        One slice for a 1-D dataset, two for a 2-D dataset; contiguous only.

    Returns
    -------
    WindowReport
        Values plus a per-position :class:`ReadStatus`.  Unreadable sources
        are listed in ``report.issues`` with matrix coordinates, the new
        file and dataset names, and the reason.  Calls are independent: after
        replacing a broken file with a complete one, re-calling with the same
        window succeeds.
    """
    product_file = os.path.abspath(product_file)

    try:
        root_f = File(product_file, mode="r")
    except Exception as exc:
        raise RelocationError(
            f"cannot open product file {product_file!r}: {exc}"
        ) from exc
    with root_f:
        try:
            root_dset = root_f[dataset]
        except Exception as exc:
            raise RelocationError(
                f"root dataset {dataset!r} cannot be read in "
                f"{product_file!r}: {exc}"
            ) from exc
        if not isinstance(root_dset, Dataset) \
                or root_dset.id.get_create_plist().get_layout() != h5d.VIRTUAL:
            raise RelocationError(
                f"{dataset!r} in {product_file!r} is not a virtual dataset"
            )
        _check_supported(
            root_dset.dtype, root_dset.shape, root_dset.maxshape,
            f"{product_file!r}:{dataset!r}",
        )
        root_shape = root_dset.shape
        root_fill = _fill_value(root_dset)

    rank = len(root_shape)
    bounds = _parse_window(window, rank, root_shape)
    window_shape = tuple(hi - lo for lo, hi in bounds)
    ordinals = _window_ordinals(bounds, root_shape)
    root_coords = _unflatten(ordinals, root_shape)

    status = np.full(len(ordinals), ReadStatus.EMPTY, dtype=np.int64)
    values = np.full(len(ordinals), root_fill, dtype=SUPPORTED_DTYPE)
    issues = []

    # Each pending item carries the file/dataset to open, either the
    # coordinates inside that dataset or (for a whole-dataset source) a
    # (_FLAT, ordinals) spec, and the matching root coordinates anchoring
    # every global result write.
    pending = [(
        product_file, dataset,
        root_coords,     # coordinates (or (_FLAT, ordinals)) in the dataset
        root_coords,     # corresponding root coordinates
    )]
    open_files = {}

    def get_file(path):
        if path not in open_files:
            open_files[path] = File(path, mode="r")
        return open_files[path]

    def root_mask(some_root_coords):
        return np.isin(
            ordinals, _flatten(some_root_coords, root_shape)
        )

    try:
        while pending:
            (file_name, dset_name, layer_spec, layer_root) = pending.pop()

            # Normalise whole-source flat ordinals to real coordinates using
            # the dataset's actual shape, available only once it is open.
            try:
                handle = get_file(file_name)
                layer = handle[dset_name]
            except Exception as exc:
                issues.append(ReadIssue(
                    coordinates=layer_root.copy(),
                    file_name=file_name,
                    dataset_name=dset_name,
                    reason=str(exc),
                ))
                status[root_mask(layer_root)] = ReadStatus.ERROR
                continue

            if isinstance(layer_spec, tuple) and len(layer_spec) == 2 \
                    and layer_spec[0] is _FLAT:
                layer_coords = _unflatten(layer_spec[1], layer.shape)
            else:
                layer_coords = layer_spec
            global_mask = root_mask(layer_root)

            if layer.id.get_create_plist().get_layout() != h5d.VIRTUAL:
                if np.dtype(layer.dtype) != SUPPORTED_DTYPE \
                        or len(layer.shape) not in (1, MAX_RANK):
                    issues.append(ReadIssue(
                        coordinates=layer_root.copy(),
                        file_name=file_name,
                        dataset_name=dset_name,
                        reason=f"unsupported leaf: {layer.dtype!r}, "
                               f"rank {len(layer.shape)}",
                    ))
                    status[global_mask] = ReadStatus.ERROR
                    continue
                leaf_vals, issue = _read_leaf(
                    layer, layer.shape, layer_coords, layer_root,
                    file_name, dset_name,
                )
                if issue is None:
                    values[global_mask] = leaf_vals
                    status[global_mask] = ReadStatus.SOURCE
                else:
                    # issue.coordinates is a subset of this item's root coords.
                    bad_belongs = np.isin(
                        _flatten(layer_root, root_shape),
                        _flatten(issue.coordinates, root_shape),
                    )
                    good_belongs = ~bad_belongs
                    if good_belongs.any():
                        good_glob = root_mask(layer_root[good_belongs])
                        values[good_glob] = leaf_vals[good_belongs]
                        status[good_glob] = ReadStatus.SOURCE
                    status[root_mask(issue.coordinates)] = ReadStatus.ERROR
                    issues.append(issue)
                continue

            # Virtual layer: route coordinates through its mappings.
            layer_shape = layer.shape
            layer_fill = _fill_value(layer)
            dcpl = layer.id.get_create_plist()
            mappings = [
                VDSmap(
                    dcpl.get_virtual_vspace(i),
                    _resolve_ref(
                        file_name, dcpl.get_virtual_filename(i)
                    ),
                    dcpl.get_virtual_dsetname(i),
                    dcpl.get_virtual_srcspace(i),
                )
                for i in range(dcpl.get_virtual_count())
            ]
            layer_flat = _flatten(layer_coords, layer_shape)
            routed = np.zeros(len(layer_coords), dtype=bool)
            for mapping in mappings:
                where = f"{file_name!r}:{dset_name!r}"
                v_slab = _regular_hyperslab(mapping.vspace, where)
                src_slab, _src_extent = _source_selection(mapping, where)
                v_start, v_stride, v_count, v_block = v_slab
                v_coords = _slab_coords(
                    v_start, v_stride, v_count, v_block
                )
                v_flat = np.sort(_flatten(v_coords, layer_shape))
                hit = np.isin(layer_flat, v_flat)
                if not hit.any():
                    continue
                positions = np.searchsorted(v_flat, layer_flat[hit])
                if src_slab is None:
                    # Whole child dataset: pass flat positions; expanded with
                    # the child's real shape when that dataset is opened.
                    child_spec = (_FLAT, positions.astype(np.int64))
                else:
                    s_start, s_stride, s_count, s_block = src_slab
                    child_spec = _slab_coords(
                        s_start, s_stride, s_count, s_block
                    )[positions]
                pending.append((
                    mapping.file_name,
                    mapping.dset_name,
                    child_spec,
                    layer_root[hit],
                ))
                routed[hit] = True

            unmapped = ~routed
            if unmapped.any():
                # No mapping at this layer: intentional blank.  Deliver the
                # fill value of the layer where resolution stops.
                blank = root_mask(layer_root[unmapped])
                values[blank] = layer_fill
                status[blank] = ReadStatus.EMPTY
    finally:
        for handle in open_files.values():
            handle.close()

    return WindowReport(
        values=values.reshape(window_shape),
        status=status.reshape(window_shape),
        issues=issues,
    )
