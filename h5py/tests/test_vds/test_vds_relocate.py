"""Comprehensive tests for virtual dataset relocation and verification."""
import os
import shutil

import numpy as np
import pytest

import h5py
from h5py import h5d, h5p, h5s, h5t
from h5py._hl.vds_relocate import (
    ReadIssue,
    ReadStatus,
    RelocationError,
    relocate_virtual_dataset,
    verify_window,
)


def test_public_api_is_exported():
    assert h5py.relocate_virtual_dataset is relocate_virtual_dataset
    assert h5py.verify_window is verify_window
    assert h5py.ReadStatus is ReadStatus
    assert h5py.ReadIssue is ReadIssue
    assert h5py.WindowReport.__name__ == "WindowReport"
    assert h5py.RelocationError is RelocationError


# --------------------------------------------------------------------------
# Fixtures / builders
# --------------------------------------------------------------------------

def make_leaf(path, name, data, chunked=True, fletcher=True, chunks=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        kw = {}
        if chunked:
            kw["chunks"] = chunks or data.shape
            if fletcher:
                kw["fletcher32"] = True
        f.create_dataset(name, data=data.astype(np.int32), **kw)


def make_vds(path, name, shape, maps, fillvalue, dtype=np.int32):
    """maps: list of (vslice, src_file, src_name, src_shape, src_slice|None)."""
    with h5py.File(path, "w") as f:
        layout = h5py.VirtualLayout(shape=shape, dtype=dtype)
        for vsl, src_file, src_name, src_shape, ssl in maps:
            source = h5py.VirtualSource(src_file, src_name, shape=src_shape)
            if ssl is not None:
                source = source[ssl]
            layout[vsl] = source
        f.create_virtual_dataset(name, layout, fillvalue=fillvalue)


def corrupt_chunk(path, dset_name, chunk_index=0):
    with h5py.File(path, "r") as f:
        did = f[dset_name].id
        info = did.get_chunk_info(chunk_index)
        offset = info.byte_offset
    assert offset is not None
    with open(path, "r+b") as fh:
        fh.seek(offset + 1)
        b = fh.read(1)
        fh.seek(offset + 1)
        fh.write(bytes([b[0] ^ 0xFF]))


class Tree:
    """A small two-directory, two-layer virtual dataset tree."""

    def __init__(self, root):
        self.root = root
        self.old = os.path.join(root, "old")
        self.new = os.path.join(root, "new")
        os.makedirs(self.old)
        for sub in ("dirA", "dirB"):
            os.makedirs(os.path.join(self.old, sub))
            os.makedirs(os.path.join(self.new, sub))

        self.oldA = os.path.abspath(os.path.join(self.old, "dirA", "obs.h5"))
        self.oldB = os.path.abspath(os.path.join(self.old, "dirB", "obs.h5"))
        self.newA = os.path.abspath(os.path.join(self.new, "dirA", "obs.h5"))
        self.newB = os.path.abspath(os.path.join(self.new, "dirB", "obs.h5"))

        # identical basenames, identical dataset paths, distinct directories
        self.dataA = np.arange(8, dtype=np.int32)
        self.dataB = (np.arange(8, dtype=np.int32) + 100)
        make_leaf(self.oldA, "meas/x", self.dataA, chunks=(4,))
        make_leaf(self.oldB, "meas/x", self.dataB, chunks=(4,))
        shutil.copy(self.oldA, self.newA)
        shutil.copy(self.oldB, self.newB)

        self.idx = os.path.join(self.old, "index.h5")
        make_vds(
            self.idx, "mid/v", (12,),
            [
                (np.s_[0:8], self.oldA, "meas/x", (8,), None),
                (np.s_[8:12], self.oldB, "meas/x", (8,), np.s_[0:4]),
            ],
            fillvalue=-11,
        )
        self.root_file = os.path.join(self.old, "root.h5")
        make_vds(
            self.root_file, "matrix/obs", (16,),
            [(np.s_[0:12], self.idx, "mid/v", (12,), None)],
            fillvalue=-77,
        )
        self.product = os.path.join(root, "archive", "product.h5")
        self.path_map = {self.oldA: self.newA, self.oldB: self.newB}

    def relocate(self):
        return relocate_virtual_dataset(
            self.root_file, "/matrix/obs", self.path_map, self.product
        )


@pytest.fixture
def tree(tmp_path):
    return Tree(str(tmp_path))


# --------------------------------------------------------------------------
# Relocation basics
# --------------------------------------------------------------------------

def test_relocate_keeps_path_shape_dtype_fill(tree):
    tree.relocate()
    with h5py.File(tree.product, "r") as f:
        d = f["/matrix/obs"]
        assert d.shape == (16,)
        assert d.dtype == np.int32
        assert d.fillvalue == -77
        # intermediate layer kept its own fill value
        inter = f["/__h5py_relocated_vds__/layer_0000"]
        assert inter.fillvalue == -11


def test_plain_read_after_old_removed(tree):
    tree.relocate()
    expected = np.array(
        [0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103, -77, -77, -77, -77],
        dtype=np.int32,
    )
    with h5py.File(tree.product, "r") as f:
        np.testing.assert_array_equal(f["/matrix/obs"][:], expected)
    shutil.rmtree(tree.old)
    with h5py.File(tree.product, "r") as f:
        np.testing.assert_array_equal(f["/matrix/obs"][:], expected)


def test_same_named_files_distinct_dirs(tree):
    assert os.path.basename(tree.oldA) == os.path.basename(tree.oldB)
    tree.relocate()
    shutil.rmtree(tree.old)
    rep = verify_window(tree.product, "/matrix/obs", np.s_[0:12])
    np.testing.assert_array_equal(
        rep.values,
        [0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103],
    )


def test_leaf_update_is_visible_after_reopen(tree):
    tree.relocate()
    shutil.rmtree(tree.old)
    with h5py.File(tree.newA, "r+") as f:
        f["meas/x"][:] = np.arange(8, dtype=np.int32) * 1000
    with h5py.File(tree.product, "r") as f:
        np.testing.assert_array_equal(
            f["/matrix/obs"][0:8], [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000]
        )


def test_source_value_equal_to_fill_is_still_source(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    # genuine observation value equals the root fill value -77
    make_leaf(oldf, "d", np.array([-77, 5, -77], dtype=np.int32), chunks=(3,))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (4,), [(np.s_[0:3], oldf, "d", (3,), None)], -77)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    rep = verify_window(product, "/v", np.s_[0:4])
    # the -77 entries are real source values, not blanks
    assert rep.status.tolist() == [
        ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.EMPTY
    ]
    assert rep.values.tolist() == [-77, 5, -77, -77]


# --------------------------------------------------------------------------
# 2-D, strided and cross-rank
# --------------------------------------------------------------------------

def test_2d_strided_and_rectangle(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "g.h5"); newf = os.path.join(new, "g.h5")
    leaf = np.arange(36, dtype=np.int32).reshape(6, 6)
    make_leaf(oldf, "g", leaf, chunks=(2, 2))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(6, 6), dtype=np.int32)
        # strided rows: virtual rows 0,2,4 <- source rows 1,3,5, all columns
        layout[0:6:2, :] = h5py.VirtualSource(oldf, "g", (6, 6))[1:6:2, :]
        f.create_virtual_dataset("v", layout, fillvalue=-3)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/v", (np.s_[1:5], np.s_[2:5]))
    assert rep.values.shape == (4, 3)
    with h5py.File(product, "r") as f:
        np.testing.assert_array_equal(rep.values, f["v"][1:5, 2:5])
    # rows 1 and 3 were never mapped -> intentional blanks with root fill
    assert (rep.status[0, :] == ReadStatus.EMPTY).all()
    assert (rep.status[2, :] == ReadStatus.EMPTY).all()
    assert (rep.status[[1, 3], :] == ReadStatus.SOURCE).all()
    assert rep.ok


def test_cross_rank_1d_vds_to_2d_leaf(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "c.h5"); newf = os.path.join(new, "c.h5")
    leaf = np.arange(12, dtype=np.int32).reshape(3, 4)
    make_leaf(oldf, "c", leaf, chunked=False)
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "flat", (12,), [(np.s_[0:12], oldf, "c", (3, 4), None)], -9)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/flat", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/flat", np.s_[2:10])
    np.testing.assert_array_equal(rep.values, leaf.reshape(-1)[2:10])
    assert (rep.status == ReadStatus.SOURCE).all()


def test_cross_rank_explicit_hyperslab_1d_vds_to_2d_leaf(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "g.h5"); newf = os.path.join(new, "g.h5")
    leaf = np.arange(12, dtype=np.int32).reshape(3, 4)
    make_leaf(oldf, "g", leaf, chunks=(2, 2))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    # 1-D virtual dataset of 8 points <- the 2x4 = 8 element 2-D block
    with h5py.File(root, "w") as f:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_layout(h5d.VIRTUAL)
        vspace = h5s.create_simple((8,))
        vspace.select_hyperslab((0,), (1,), (1,), (8,))
        sspace = h5s.create_simple((3, 4))
        sspace.select_hyperslab((0, 0), (1, 1), (1, 1), (2, 4))
        dcpl.set_virtual(vspace, oldf.encode(), b"g", sspace)
        h5d.create(
            f.id, b"flat", tid=h5t.NATIVE_INT32,
            space=h5s.create_simple((8,)), dcpl=dcpl,
        )
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/flat", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/flat", np.s_[1:7])
    np.testing.assert_array_equal(rep.values, leaf.reshape(-1)[1:7])
    assert (rep.status == ReadStatus.SOURCE).all()


def test_same_file_virtual_reference(tmp_path):
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    make_leaf(leaf_f, "x", np.arange(6, dtype=np.int32), chunks=(3,))
    # a product file whose intermediate VDS lives in the same file as root
    product = os.path.join(d, "p.h5")
    with h5py.File(product, "w") as f:
        mid = h5py.VirtualLayout(shape=(6,), dtype=np.int32)
        mid[:] = h5py.VirtualSource(leaf_f, "x", shape=(6,))
        f.create_virtual_dataset("mid", mid, fillvalue=-1)
        root = h5py.VirtualLayout(shape=(6,), dtype=np.int32)
        root[:] = h5py.VirtualSource(product, "mid", shape=(6,))
        f.create_virtual_dataset("root", root, fillvalue=-2)
    out = os.path.join(d, "out.h5")
    relocate_virtual_dataset(
        product, "/root", {leaf_f: leaf_f}, out
    )
    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(f["root"][:], np.arange(6))


# --------------------------------------------------------------------------
# Verification: three states and fault isolation
# --------------------------------------------------------------------------

def test_verify_missing_file_marks_error_keeps_good(tree):
    tree.relocate()
    shutil.rmtree(tree.old)
    os.rename(tree.newB, tree.newB + ".gone")
    rep = verify_window(tree.product, "/matrix/obs", np.s_[4:14])
    # positions 4..7 from A (good), 8..11 from B (missing), 12..13 blank
    assert rep.status.tolist() == [
        ReadStatus.SOURCE] * 4 + [ReadStatus.ERROR] * 4 + [ReadStatus.EMPTY] * 2
    np.testing.assert_array_equal(rep.values[:4], tree.dataA[4:8])
    # error cells carry the root fill, blanks too
    assert rep.values[4:].tolist() == [-77] * 6
    assert len(rep.issues) == 1
    issue = rep.issues[0]
    assert issue.file_name == tree.newB
    assert issue.dataset_name == "meas/x"
    assert issue.coordinates.tolist() == [[8], [9], [10], [11]]
    assert "open" in issue.reason.lower() or "file" in issue.reason.lower()


def test_verify_missing_dataset(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(4, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (4,), [(np.s_[0:4], oldf, "d", (4,), None)], -1)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    with h5py.File(newf, "r+") as f:
        del f["d"]
    rep = verify_window(product, "/v", np.s_[0:4])
    assert (rep.status == ReadStatus.ERROR).all()
    assert rep.issues[0].dataset_name == "d"
    assert rep.issues[0].file_name == newf


def test_verify_truncated_file(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(8, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (8,), [(np.s_[0:8], oldf, "d", (8,), None)], -1)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    size = os.path.getsize(newf)
    with open(newf, "r+b") as fh:
        fh.truncate(size - 100)
    rep = verify_window(product, "/v", np.s_[0:8])
    assert (rep.status == ReadStatus.ERROR).all()
    assert "truncat" in rep.issues[0].reason.lower()


def test_verify_checksum_failure_isolates_chunks(tree):
    tree.relocate()
    shutil.rmtree(tree.old)
    # corrupt the second chunk (elements 4,5,6,7) of leaf A, fletcher32 on
    corrupt_chunk(tree.newA, "meas/x", chunk_index=1)
    rep = verify_window(tree.product, "/matrix/obs", np.s_[0:8])
    assert rep.status.tolist() == [
        ReadStatus.SOURCE, ReadStatus.SOURCE,
        ReadStatus.SOURCE, ReadStatus.SOURCE,
        ReadStatus.ERROR, ReadStatus.ERROR,
        ReadStatus.ERROR, ReadStatus.ERROR,
    ]
    np.testing.assert_array_equal(
        rep.values[[0, 1, 2, 3]], [0, 1, 2, 3],
    )
    assert (rep.values[4:] == -77).all()
    issue = rep.issues[0]
    assert issue.file_name == tree.newA and issue.dataset_name == "meas/x"
    assert issue.coordinates.tolist() == [[4], [5], [6], [7]]


def test_good_and_bad_from_same_physical_dataset_in_one_window(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(8, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (8,), [(np.s_[0:8], oldf, "d", (8,), None)], -1)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    corrupt_chunk(newf, "d", chunk_index=1)  # elements 2,3
    rep = verify_window(product, "/v", np.s_[0:8])
    assert (rep.status[[2, 3]] == ReadStatus.ERROR).all()
    assert (rep.status[[0, 1, 4, 5, 6, 7]] == ReadStatus.SOURCE).all()
    # replace the broken file with a complete one and re-verify
    make_leaf(newf, "d", np.arange(8, dtype=np.int32), chunks=(2,))
    rep2 = verify_window(product, "/v", np.s_[0:8])
    assert rep2.ok
    np.testing.assert_array_equal(rep2.values, np.arange(8))


def test_repeated_windows_same_process(tree):
    tree.relocate()
    shutil.rmtree(tree.old)
    r1 = verify_window(tree.product, "/matrix/obs", np.s_[0:4])
    r2 = verify_window(tree.product, "/matrix/obs", np.s_[10:16])
    r3 = verify_window(tree.product, "/matrix/obs", np.s_[6:10])
    np.testing.assert_array_equal(r1.values, [0, 1, 2, 3])
    assert r2.status.tolist() == [
        ReadStatus.SOURCE, ReadStatus.SOURCE,
        ReadStatus.EMPTY, ReadStatus.EMPTY, ReadStatus.EMPTY, ReadStatus.EMPTY,
    ]
    np.testing.assert_array_equal(r3.values, [6, 7, 100, 101])


def test_intermediate_layer_unmapped_uses_that_layer_fill(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(4, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    idx = os.path.join(old, "idx.h5")
    # intermediate maps only its first 4 of 6 slots
    make_vds(idx, "mid", (6,), [(np.s_[0:4], oldf, "d", (4,), None)], -55)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (6,), [(np.s_[0:6], idx, "mid", (6,), None)], -77)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/v", np.s_[0:6])
    # last two are blank at the intermediate layer -> its fill -55, not root -77
    assert rep.status.tolist() == [ReadStatus.SOURCE] * 4 + [ReadStatus.EMPTY] * 2
    assert rep.values[4:].tolist() == [-55, -55]


# --------------------------------------------------------------------------
# Relocation error handling
# --------------------------------------------------------------------------

def test_cycle_is_rejected(tmp_path):
    d = str(tmp_path)
    fa = os.path.join(d, "a.h5"); fb = os.path.join(d, "b.h5")
    # datasets referenced need not exist while building the index files
    make_vds(fa, "v", (4,), [(np.s_[0:4], fb, "v", (4,), None)], -1)
    make_vds(fb, "v", (4,), [(np.s_[0:4], fa, "v", (4,), None)], -1)
    with pytest.raises(RelocationError, match="cycle"):
        relocate_virtual_dataset(
            fa, "/v", {os.path.join(d, "x.h5"): os.path.join(d, "y.h5")},
            os.path.join(d, "out.h5"),
        )


def test_self_cycle_is_rejected(tmp_path):
    d = str(tmp_path)
    fa = os.path.join(d, "a.h5")
    make_vds(fa, "v", (4,), [(np.s_[0:4], fa, "v", (4,), None)], -1)
    with pytest.raises(RelocationError, match="cycle"):
        relocate_virtual_dataset(
            fa, "/v", {os.path.join(d, "x.h5"): os.path.join(d, "y.h5")},
            os.path.join(d, "out.h5"),
        )


def test_shared_subgraph_without_cycle_is_accepted(tmp_path):
    # diamond DAG: root -> (layer1, layer2) -> shared leaf, no cycle
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    make_leaf(leaf_f, "x", np.arange(4, dtype=np.int32), chunks=(2,))
    l1 = os.path.join(d, "l1.h5"); l2 = os.path.join(d, "l2.h5")
    make_vds(l1, "v", (4,), [(np.s_[0:4], leaf_f, "x", (4,), None)], -1)
    make_vds(l2, "v", (4,), [(np.s_[0:4], leaf_f, "x", (4,), None)], -1)
    root = os.path.join(d, "root.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(8,), dtype=np.int32)
        layout[0:4] = h5py.VirtualSource(l1, "v", shape=(4,))
        layout[4:8] = h5py.VirtualSource(l2, "v", shape=(4,))
        f.create_virtual_dataset("v", layout, fillvalue=-1)
    out = os.path.join(d, "out.h5")
    relocate_virtual_dataset(root, "/v", {leaf_f: leaf_f}, out)
    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(f["v"][:], np.tile(np.arange(4), 2))


def test_truncated_index_rejected_and_product_preserved(tree):
    tree.relocate()
    before = os.path.getmtime(tree.product)
    # build a second, broken root whose index file is truncated
    bad_root = os.path.join(tree.root, "bad_root.h5")
    make_vds(
        bad_root, "matrix/obs", (12,),
        [(np.s_[0:12], tree.idx, "mid/v", (12,), None)], -1,
    )
    size = os.path.getsize(tree.idx)
    with open(tree.idx, "r+b") as fh:
        fh.truncate(size // 2)
    with pytest.raises(RelocationError):
        relocate_virtual_dataset(
            bad_root, "/matrix/obs", tree.path_map, tree.product
        )
    # original product untouched
    assert os.path.getmtime(tree.product) == before
    with h5py.File(tree.product, "r") as f:
        assert f["/matrix/obs"].shape == (16,)


def test_overlapping_target_selections_rejected(tmp_path):
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    make_leaf(leaf_f, "x", np.arange(8, dtype=np.int32), chunks=(2,))
    root = os.path.join(d, "root.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(8,), dtype=np.int32)
        source = h5py.VirtualSource(leaf_f, "x", shape=(8,))
        layout[0:6] = source[0:6]
        layout[4:8] = source[4:8]   # overlaps 4..5
        f.create_virtual_dataset("v", layout, fillvalue=-1)
    with pytest.raises(RelocationError, match="overlap"):
        relocate_virtual_dataset(
            root, "/v", {leaf_f: leaf_f}, os.path.join(d, "out.h5")
        )


def test_out_of_bounds_source_selection_rejected(tmp_path):
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    make_leaf(leaf_f, "x", np.arange(4, dtype=np.int32), chunks=(2,))
    root = os.path.join(d, "root.h5")
    with h5py.File(root, "w") as f:
        dcpl = h5p.create(h5p.DATASET_CREATE)
        dcpl.set_layout(h5d.VIRTUAL)
        vspace = h5s.create_simple((4,))
        vspace.select_hyperslab((0,), (1,), (1,), (4,))
        # source slab 2..5 exceeds the 4-element source extent; HDF5 stores
        # it but it is not a legal selection for relocation
        sspace = h5s.create_simple((4,))
        sspace.select_hyperslab((2,), (1,), (1,), (4,))
        dcpl.set_virtual(vspace, leaf_f.encode(), b"x", sspace)
        h5d.create(
            f.id, b"v", tid=h5t.NATIVE_INT32,
            space=h5s.create_simple((4,)), dcpl=dcpl,
        )
    with pytest.raises(RelocationError, match="exceeds"):
        relocate_virtual_dataset(
            root, "/v", {leaf_f: leaf_f}, os.path.join(d, "out.h5")
        )


def test_missing_and_extra_path_map_entries(tree):
    with pytest.raises(RelocationError, match="no new path"):
        relocate_virtual_dataset(
            tree.root_file, "/matrix/obs",
            {tree.oldA: tree.newA}, tree.product,
        )
    extra = os.path.join(tree.root, "ghost.h5")
    with pytest.raises(RelocationError, match="not referenced"):
        relocate_virtual_dataset(
            tree.root_file, "/matrix/obs",
            {**tree.path_map, extra: extra}, tree.product,
        )


def test_unsupported_dtype_rejected(tmp_path):
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    os.makedirs(d, exist_ok=True)
    with h5py.File(leaf_f, "w") as f:
        f.create_dataset("x", data=np.arange(4, dtype=np.int64))
    root = os.path.join(d, "root.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(4,), dtype=np.int64)
        layout[:] = h5py.VirtualSource(leaf_f, "x", shape=(4,))
        f.create_virtual_dataset("v", layout, fillvalue=np.int64(-1))
    with pytest.raises(RelocationError, match="int32"):
        relocate_virtual_dataset(
            root, "/v", {leaf_f: leaf_f}, os.path.join(d, "out.h5")
        )


def test_process_continues_after_failed_relocation(tree):
    # first a failure
    with pytest.raises(RelocationError):
        relocate_virtual_dataset(
            tree.root_file, "/matrix/obs",
            {tree.oldA: tree.newA},  # missing B
            tree.product,
        )
    # then a legal relocation in the same process succeeds
    tree.relocate()
    rep = verify_window(tree.product, "/matrix/obs", np.s_[0:12])
    assert rep.ok


def test_new_leaf_missing_dataset_rejected(tree):
    with h5py.File(tree.newA, "r+") as f:
        del f["meas/x"]
    with pytest.raises(RelocationError, match="cannot provide dataset"):
        tree.relocate()
    assert not os.path.exists(tree.product)


def test_new_leaf_wrong_shape_rejected(tree):
    # replace newA's leaf with a dataset of a different size
    with h5py.File(tree.newA, "w") as f:
        f.create_dataset(
            "meas/x", data=np.arange(5, dtype=np.int32), chunks=(5,)
        )
    with pytest.raises(RelocationError, match="shape"):
        tree.relocate()
    assert not os.path.exists(tree.product)


def test_new_leaf_wrong_dtype_rejected(tree):
    with h5py.File(tree.newA, "w") as f:
        f.create_dataset(
            "meas/x", data=np.arange(8, dtype=np.int64), chunks=(4,)
        )
    with pytest.raises(RelocationError, match="int32"):
        tree.relocate()
    assert not os.path.exists(tree.product)


# --------------------------------------------------------------------------
# Additional edge cases
# --------------------------------------------------------------------------

def test_2d_checksum_isolates_one_chunk(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "g.h5"); newf = os.path.join(new, "g.h5")
    leaf = np.arange(16, dtype=np.int32).reshape(4, 4)
    make_leaf(oldf, "g", leaf, chunks=(2, 2))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (4, 4), [(np.s_[:, :], oldf, "g", (4, 4), None)], -2)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    # chunk index 1 covers rows 0..1, cols 2..3
    corrupt_chunk(newf, "g", chunk_index=1)
    rep = verify_window(product, "/v", (np.s_[0:3], np.s_[0:4]))
    expected_status = np.array([
        [ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.ERROR, ReadStatus.ERROR],
        [ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.ERROR, ReadStatus.ERROR],
        [ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.SOURCE, ReadStatus.SOURCE],
    ])
    np.testing.assert_array_equal(rep.status, expected_status)
    np.testing.assert_array_equal(rep.values[2, :], leaf[2, :])
    assert (rep.values[0:2, 2:4] == -2).all()
    coords = rep.issues[0].coordinates
    np.testing.assert_array_equal(
        coords, [[0, 2], [0, 3], [1, 2], [1, 3]]
    )


def test_broken_intermediate_index_file_reports_coordinates(tmp_path):
    d = str(tmp_path)
    leaf_f = os.path.join(d, "leaf.h5")
    make_leaf(leaf_f, "x", np.arange(4, dtype=np.int32), chunks=(2,))
    product = os.path.join(d, "p.h5")
    # build a product with an in-file intermediate virtual layer
    with h5py.File(product, "w") as f:
        mid = h5py.VirtualLayout(shape=(4,), dtype=np.int32)
        mid[:] = h5py.VirtualSource(leaf_f, "x", shape=(4,))
        f.create_virtual_dataset("mid", mid, fillvalue=-1)
        root = h5py.VirtualLayout(shape=(4,), dtype=np.int32)
        root[:] = h5py.VirtualSource(product, "mid", shape=(4,))
        f.create_virtual_dataset("root", root, fillvalue=-2)
    # remove the leaf so the intermediate layer cannot resolve anything;
    # plain h5py would silently return fill values, verify must flag it
    os.remove(leaf_f)
    rep = verify_window(product, "/root", np.s_[0:4])
    assert (rep.status == ReadStatus.ERROR).all()
    assert rep.issues[0].file_name == leaf_f
    assert rep.issues[0].coordinates.tolist() == [[0], [1], [2], [3]]


def test_dataset_without_any_mapping(tmp_path):
    d = str(tmp_path)
    product = os.path.join(d, "p.h5")
    with h5py.File(product, "w") as f:
        layout = h5py.VirtualLayout(shape=(5,), dtype=np.int32)
        f.create_virtual_dataset("blank", layout, fillvalue=-42)
    rep = verify_window(product, "/blank", np.s_[:])
    assert (rep.status == ReadStatus.EMPTY).all()
    assert rep.values.tolist() == [-42] * 5
    assert rep.ok and rep.issues == []


def test_contiguous_leaf_corruption_isolated_per_element(tmp_path):
    old = os.path.join(str(tmp_path), "old"); new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "c.h5"); newf = os.path.join(new, "c.h5")
    leaf = np.arange(6, dtype=np.int32)
    make_leaf(oldf, "c", leaf, chunked=False)
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    make_vds(root, "v", (6,), [(np.s_[0:6], oldf, "c", (6,), None)], -1)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    # truncate a contiguous file badly: every read may fail uniformly
    size = os.path.getsize(newf)
    with open(newf, "r+b") as fh:
        fh.truncate(size - 60)
    rep = verify_window(product, "/v", np.s_[0:6])
    assert (rep.status == ReadStatus.ERROR).all()
    assert rep.issues
    # restore and re-verify the same window in the same process
    make_leaf(newf, "c", leaf, chunked=False)
    rep2 = verify_window(product, "/v", np.s_[0:6])
    assert rep2.ok
    np.testing.assert_array_equal(rep2.values, leaf)


def test_window_partial_overlap_of_strided_mapping(tmp_path):
    old = os.path.join(str(tmp_path), "old")
    new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(10, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "root.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(10,), dtype=np.int32)
        # virtual positions 0,2,4,6,8 <- source 0..4
        layout[0:10:2] = h5py.VirtualSource(oldf, "d", (10,))[0:5]
        f.create_virtual_dataset("v", layout, fillvalue=-9)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/v", np.s_[3:9])
    # positions 3,5,7 unmapped (blank); 4,6,8 mapped
    assert rep.status.tolist() == [
        ReadStatus.EMPTY, ReadStatus.SOURCE,
        ReadStatus.EMPTY, ReadStatus.SOURCE,
        ReadStatus.EMPTY, ReadStatus.SOURCE,
    ]
    assert rep.values.tolist() == [-9, 2, -9, 3, -9, 4]



def test_default_fill_value_and_empty_window(tmp_path):
    old = os.path.join(str(tmp_path), "old")
    new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "s.h5"); newf = os.path.join(new, "s.h5")
    make_leaf(oldf, "d", np.arange(4, dtype=np.int32), chunks=(2,))
    shutil.copy(oldf, newf)
    root = os.path.join(str(tmp_path), "r.h5")
    with h5py.File(root, "w") as f:
        layout = h5py.VirtualLayout(shape=(6,), dtype=np.int32)
        layout[0:4] = h5py.VirtualSource(oldf, "d", shape=(4,))
        f.create_virtual_dataset("v", layout)  # no explicit fill value
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    with h5py.File(product, "r") as f:
        assert f["v"].fillvalue == 0  # HDF5 default
    rep = verify_window(product, "/v", np.s_[:])
    assert rep.status[4:].tolist() == [ReadStatus.EMPTY, ReadStatus.EMPTY]
    assert rep.values[4:].tolist() == [0, 0]

    empty = verify_window(product, "/v", np.s_[3:3])
    assert empty.values.shape == (0,)
    assert empty.status.shape == (0,)
    assert empty.ok


def test_empty_2d_window(tmp_path):
    old = os.path.join(str(tmp_path), "old")
    new = os.path.join(str(tmp_path), "new")
    os.makedirs(old); os.makedirs(new)
    oldf = os.path.join(old, "g.h5"); newf = os.path.join(new, "g.h5")
    g = np.arange(16, dtype=np.int32).reshape(4, 4)
    make_leaf(oldf, "g", g, chunks=(2, 2))
    shutil.copy(oldf, newf)
    root = os.path.join(old, "r.h5")
    make_vds(root, "v", (4, 4), [(np.s_[:, :], oldf, "g", (4, 4), None)], -1)
    product = os.path.join(str(tmp_path), "p.h5")
    relocate_virtual_dataset(root, "/v", {oldf: newf}, product)
    shutil.rmtree(old)
    rep = verify_window(product, "/v", (np.s_[2:2], np.s_[0:4]))
    assert rep.values.shape == (0, 4)
    assert rep.status.shape == (0, 4)
    assert rep.ok


def test_verify_raises_when_product_missing(tmp_path):
    with pytest.raises(RelocationError, match="cannot open product file"):
        verify_window(
            os.path.join(str(tmp_path), "absent.h5"), "/v", np.s_[:]
        )
