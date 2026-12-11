"""Tests for h5py.ElevationArchive (h5py/_hl/elevation.py)."""

import os
import zlib

import numpy as np
import pytest

import h5py
from h5py import ElevationArchive, InvalidTileError
from h5py._hl.elevation import (
    REASON_TRUNCATED, REASON_UNDECODABLE, REASON_FLETCHER32, REASON_SIZE,
    REASON_MASK,
)


# --------------------------------------------------------------------------
# Tile crafting helpers (the inverse of the archive's decoder)
# --------------------------------------------------------------------------

def shuffle_bytes(b, esize=4):
    a = np.frombuffer(b, dtype=np.uint8).reshape(-1, esize)
    return a.T.copy().reshape(-1).tobytes()


def fletcher32_checksum(buf):
    body = np.frombuffer(buf, dtype=np.uint8)
    nodd = len(body) & 1
    even = body[:-1] if nodd else body
    w = even.view(">u2").astype(np.uint64)
    n = w.shape[0]
    sum1 = int(w.sum()) if n else 0
    sum2 = int((w * np.arange(n, 0, -1, dtype=np.uint64)).sum()) if n else 0
    if nodd:
        sum1 += int(body[-1]) << 8
        sum2 += sum1

    def fold(x):
        r = x % 65535
        return 65535 if (r == 0 and x != 0) else r

    return ((fold(sum2) << 16) | fold(sum1)) & 0xFFFFFFFF


def encode_chunk(payload, use_shuffle=True, use_deflate=True,
                 use_fletcher32=True):
    out = shuffle_bytes(payload) if use_shuffle else payload
    if use_deflate:
        out = zlib.compress(out, 6)
    if use_fletcher32:
        out += fletcher32_checksum(out).to_bytes(4, "little")
    return out


def mask_for(use_shuffle, use_deflate, use_fletcher32):
    return ((0 if use_shuffle else 1) | (0 if use_deflate else 2)
            | (0 if use_fletcher32 else 4))


def craft_tile(array, valid=None, **filters):
    """Build (chunk_bytes, chunk_h, chunk_w, filter_mask) for an int32 array.

    The full chunk is `array`; the valid region is array[:vh, :vw].
    """
    array = np.ascontiguousarray(array, dtype="<i4")
    if valid is None:
        valid = array.shape
    opts = dict(use_shuffle=True, use_deflate=True, use_fletcher32=True)
    opts.update(filters)
    chunk = encode_chunk(array.tobytes(), **opts)
    return chunk, array.shape[0], array.shape[1], mask_for(**opts)


def make_hdf5_chunk(tmp_path, array, name="src.h5"):
    """Produce a raw chunk with HDF5 itself (all filters active)."""
    array = np.ascontiguousarray(array, dtype="<i4")
    path = os.path.join(tmp_path, name)
    with h5py.File(path, "w") as f:
        f.create_dataset("d", data=array, chunks=array.shape, shuffle=True,
                         compression="gzip", fletcher32=True)
    with h5py.File(path, "r") as f:
        mask, raw = f["d"].id.read_direct_chunk((0, 0))
    return raw, array.shape[0], array.shape[1], mask


def reference_mosaic(shape, fill, tiles):
    """Oracle: tiles = [(survey, row, col, valid_array), ...], any order."""
    out = np.full(shape, fill, dtype=np.int32)
    owner = np.zeros(shape, dtype=np.int64)
    for survey, row, col, arr in tiles:
        h, w = arr.shape
        region = out[row:row + h, col:col + w]
        own = owner[row:row + h, col:col + w]
        newer = survey > own
        region[newer] = arr[newer]
        own[newer] = survey
    return out


def read_export(path, dataset_path="/elev"):
    with h5py.File(path, "r") as f:
        return f[dataset_path][:]


# --------------------------------------------------------------------------
# Basic construction / validation
# --------------------------------------------------------------------------

def test_construct_defaults():
    a = ElevationArchive((10, 20), "/elev")
    assert a.shape == (10, 20)
    assert a.dataset_path == "/elev"
    assert a.fill_value == 0
    assert len(a) == 0
    assert a.surveys == ()
    a.close()


def test_construct_bad_args():
    with pytest.raises((TypeError, ValueError)):
        ElevationArchive((10,), "/e")
    with pytest.raises(ValueError):
        ElevationArchive((0, 10), "/e")
    with pytest.raises(ValueError):
        ElevationArchive((10, 10), "/")
    with pytest.raises(TypeError):
        ElevationArchive((10, 10), 3)
    with pytest.raises(ValueError):
        ElevationArchive((10, 10), "/e", fill_value=2 ** 31)
    with pytest.raises(TypeError):
        ElevationArchive((10, 10), "/e", fill_value=1.5)


def test_submit_and_export_single(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(-100, 100, size=(6, 8), dtype=np.int32)
    chunk, ch, cw, mask = make_hdf5_chunk(tmp_path, data)
    out = os.path.join(tmp_path, "out.h5")
    with ElevationArchive((12, 16), "/elev", fill_value=-5) as a:
        a.submit_tile(7, 3, 4, 6, 8, chunk, ch, cw, mask)
        assert len(a) == 1
        assert a.surveys == (7,)
        a.export(out)
    got = read_export(out)
    expect = np.full((12, 16), -5, dtype=np.int32)
    expect[3:9, 4:12] = data
    np.testing.assert_array_equal(got, expect)


def test_export_file_properties(tmp_path):
    out = os.path.join(tmp_path, "out.h5")
    with ElevationArchive((10, 12), "/grp/elev", fill_value=-9) as a:
        a.export(out)
    # independent of the (now closed) archive session
    with h5py.File(out, "r") as f:
        d = f["/grp/elev"]
        assert d.shape == (10, 12)
        assert d.dtype == np.dtype("int32")
        assert d.fillvalue == -9
        np.testing.assert_array_equal(d[:], np.full((10, 12), -9, np.int32))


# --------------------------------------------------------------------------
# Mosaic rules
# --------------------------------------------------------------------------

def test_overlap_highest_survey_wins_either_order(tmp_path):
    rng = np.random.default_rng(1)
    a_data = rng.integers(0, 1000, size=(8, 8), dtype=np.int32)
    b_data = rng.integers(0, 1000, size=(8, 8), dtype=np.int32)
    for first, second in ((1, 2), (2, 1)):
        out = os.path.join(tmp_path, "o%d.h5" % first)
        with ElevationArchive((12, 12), "/elev", fill_value=0) as a:
            tiles = {1: a_data, 2: b_data}
            for s in (first, second):
                d = tiles[s]
                a.submit_tile(s, 2, 2, 8, 8, *craft_tile(d))
            a.export(out)
        got = read_export(out)
        expect = np.full((12, 12), 0, np.int32)
        expect[2:10, 2:10] = b_data  # survey 2 always wins
        np.testing.assert_array_equal(got, expect)


def test_partial_overlap_and_valid_region(tmp_path):
    rng = np.random.default_rng(2)
    # chunk is 8x8 but only the top-left 5x6 is valid
    full = rng.integers(0, 1000, size=(8, 8), dtype=np.int32)
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((10, 10), "/elev", fill_value=3) as a:
        a.submit_tile(1, 4, 4, 5, 6, *craft_tile(full, valid=(5, 6)))
        a.export(out)
    got = read_export(out)
    expect = np.full((10, 10), 3, np.int32)
    expect[4:9, 4:10] = full[:5, :6]
    np.testing.assert_array_equal(got, expect)


def test_chunk_may_extend_past_map_edge(tmp_path):
    # the valid region stays inside the map, but the full chunk may
    # conceptually extend beyond it
    rng = np.random.default_rng(8)
    full = rng.integers(0, 1000, size=(4, 4), dtype=np.int32)
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((10, 10), "/elev", fill_value=0) as a:
        a.submit_tile(1, 8, 8, 2, 2, *craft_tile(full))  # chunk 4x4, valid 2x2
        a.export(out)
    got = read_export(out)
    expect = np.zeros((10, 10), np.int32)
    expect[8:10, 8:10] = full[:2, :2]
    np.testing.assert_array_equal(got, expect)


def test_fill_value_elevation_still_overrides(tmp_path):
    # a genuine elevation equal to the fill value must cover older tiles
    older = np.full((4, 4), 77, np.int32)
    newer = np.full((4, 4), -1, np.int32)  # == fill value
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((4, 4), "/elev", fill_value=-1) as a:
        a.submit_tile(1, 0, 0, 4, 4, *craft_tile(older))
        a.submit_tile(2, 0, 0, 4, 4, *craft_tile(newer))
        a.export(out)
    got = read_export(out)
    np.testing.assert_array_equal(got, newer)


def test_withdraw_restores_previous(tmp_path):
    rng = np.random.default_rng(3)
    d1 = rng.integers(0, 100, size=(6, 6), dtype=np.int32)
    d2 = rng.integers(0, 100, size=(6, 6), dtype=np.int32)
    d3 = rng.integers(0, 100, size=(6, 6), dtype=np.int32)
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((6, 6), "/elev", fill_value=0) as a:
        a.submit_tile(11, 0, 0, 6, 6, *craft_tile(d1))
        a.submit_tile(22, 0, 0, 6, 6, *craft_tile(d2))
        a.submit_tile(33, 0, 0, 6, 6, *craft_tile(d3))
        a.withdraw_tile(33)
        a.export(out)
        np.testing.assert_array_equal(read_export(out), d2)
        a.withdraw_tile(22)
        a.export(out)
        np.testing.assert_array_equal(read_export(out), d1)
        a.withdraw_tile(11)
        a.export(out)
        np.testing.assert_array_equal(read_export(out),
                                      np.zeros((6, 6), np.int32))
        assert len(a) == 0


def test_withdraw_unknown_raises():
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(KeyError):
            a.withdraw_tile(99)
        a.submit_tile(5, 0, 0, 2, 2, *craft_tile(np.ones((2, 2), np.int32)))
        with pytest.raises(KeyError):
            a.withdraw_tile(99)
        a.withdraw_tile(5)
        with pytest.raises(KeyError):
            a.withdraw_tile(5)


def test_duplicate_survey_rejected():
    with ElevationArchive((4, 4), "/e") as a:
        t = craft_tile(np.ones((2, 2), np.int32))
        a.submit_tile(5, 0, 0, 2, 2, *t)
        with pytest.raises(ValueError):
            a.submit_tile(5, 0, 0, 2, 2, *t)
        # after withdrawal the number is free again
        a.withdraw_tile(5)
        a.submit_tile(5, 0, 0, 2, 2, *t)
        assert a.surveys == (5,)


def test_geometry_contract_violations():
    good = craft_tile(np.ones((4, 4), np.int32))
    with ElevationArchive((8, 8), "/e") as a:
        with pytest.raises(ValueError):
            a.submit_tile(0, 0, 0, 4, 4, *good)       # survey not positive
        with pytest.raises(ValueError):
            a.submit_tile(1, -1, 0, 4, 4, *good)      # negative origin
        with pytest.raises(ValueError):
            a.submit_tile(1, 6, 6, 4, 4, *good)       # outside the map
        with pytest.raises(ValueError):
            a.submit_tile(1, 0, 0, 0, 4, *good)       # empty valid region
        with pytest.raises(ValueError):
            a.submit_tile(1, 0, 0, 5, 4, *good)       # valid > chunk
        with pytest.raises(TypeError):
            a.submit_tile(1, 0, 0, 4, 4, 12345, 4, 4, 0)  # bad chunk type
        assert len(a) == 0  # nothing was accepted


# --------------------------------------------------------------------------
# Filter mask handling
# --------------------------------------------------------------------------

@pytest.mark.parametrize("use_shuffle", [True, False])
@pytest.mark.parametrize("use_deflate", [True, False])
@pytest.mark.parametrize("use_fletcher32", [True, False])
def test_all_filter_mask_combinations(tmp_path, use_shuffle, use_deflate,
                                      use_fletcher32):
    rng = np.random.default_rng(4)
    data = rng.integers(-2 ** 31, 2 ** 31 - 1, size=(9, 7), dtype=np.int32)
    chunk, ch, cw, mask = craft_tile(
        data, use_shuffle=use_shuffle, use_deflate=use_deflate,
        use_fletcher32=use_fletcher32)
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((9, 7), "/elev") as a:
        a.submit_tile(1, 0, 0, 9, 7, chunk, ch, cw, mask)
        a.export(out)
    np.testing.assert_array_equal(read_export(out), data)


def test_unknown_mask_bits():
    chunk, ch, cw, _ = craft_tile(np.ones((4, 4), np.int32))
    with ElevationArchive((4, 4), "/e") as a:
        for bad_mask in (8, 16, 0x80000000, -1):
            with pytest.raises(InvalidTileError) as ei:
                a.submit_tile(3, 0, 0, 4, 4, chunk, ch, cw, bad_mask)
            assert ei.value.survey == 3
            assert ei.value.reason == REASON_MASK
            assert "3" in str(ei.value)
        assert len(a) == 0


# --------------------------------------------------------------------------
# Corrupt tiles
# --------------------------------------------------------------------------

def test_truncated_chunk_with_checksum():
    chunk, ch, cw, _ = craft_tile(np.arange(16, dtype=np.int32).reshape(4, 4))
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, chunk[:2], ch, cw, 0)
        assert ei.value.reason == REASON_TRUNCATED
        assert ei.value.survey == 9


def test_truncated_deflate_stream():
    data = np.arange(16, dtype=np.int32).reshape(4, 4)
    chunk, ch, cw, mask = craft_tile(data, use_fletcher32=False)
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, chunk[:len(chunk) // 2], ch, cw,
                          mask)
        assert ei.value.reason == REASON_TRUNCATED


def test_undecodable_chunk():
    # deflate active, shuffle and fletcher32 skipped: garbage is not zlib
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, b"\x99" * 50, 4, 4, 0b101)
        assert ei.value.reason == REASON_UNDECODABLE


def test_fletcher32_mismatch():
    data = np.arange(16, dtype=np.int32).reshape(4, 4)
    chunk, ch, cw, mask = craft_tile(data)
    bad = bytearray(chunk)
    bad[len(bad) // 2] ^= 0xFF
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, bytes(bad), ch, cw, mask)
        assert ei.value.reason == REASON_FLETCHER32


def test_decoded_size_mismatch():
    # payload decodes fine but has the wrong length for the declared chunk
    payload = np.arange(10, dtype=np.int32).tobytes()  # 40 bytes, chunk 4x4
    chunk = encode_chunk(payload, use_shuffle=False, use_deflate=True,
                         use_fletcher32=False)
    mask = mask_for(False, True, False)
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, chunk, 4, 4, mask)
        assert ei.value.reason == REASON_SIZE
    # oversized decompressed payload is also caught (without ballooning)
    big = encode_chunk(np.zeros(1000, np.int32).tobytes(),
                       use_shuffle=False, use_deflate=True,
                       use_fletcher32=False)
    with ElevationArchive((4, 4), "/e") as a:
        with pytest.raises(InvalidTileError) as ei:
            a.submit_tile(9, 0, 0, 4, 4, big, 4, 4, mask)
        assert ei.value.reason == REASON_SIZE


def test_bad_tile_contributes_nothing_and_session_continues(tmp_path):
    rng = np.random.default_rng(5)
    good_data = rng.integers(0, 100, size=(4, 4), dtype=np.int32)
    bad_data = rng.integers(0, 100, size=(4, 4), dtype=np.int32)
    bad = bytearray(craft_tile(bad_data)[0])
    bad[3] ^= 0xAA
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive((4, 4), "/elev", fill_value=2) as a:
        with pytest.raises(InvalidTileError):
            a.submit_tile(1, 0, 0, 4, 4, bytes(bad), 4, 4, 0)
        # the session keeps accepting good tiles
        a.submit_tile(2, 0, 0, 4, 4, *craft_tile(good_data))
        a.export(out)
    np.testing.assert_array_equal(read_export(out), good_data)


# --------------------------------------------------------------------------
# Randomized oracle comparison
# --------------------------------------------------------------------------

def test_randomized_with_real_hdf5_chunks(tmp_path):
    """Tiles produced by HDF5 itself (read_direct_chunk), random mosaic."""
    rng = np.random.default_rng(77)
    shape = (40, 36)
    fill = 5
    live = {}
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive(shape, "/elev", fill_value=fill) as a:
        for i, s in enumerate(rng.choice(range(1, 300), 8, replace=False)):
            h = int(rng.integers(4, 12))
            w = int(rng.integers(4, 12))
            r = int(rng.integers(0, shape[0] - h + 1))
            c = int(rng.integers(0, shape[1] - w + 1))
            data = rng.integers(-500, 500, size=(h, w), dtype=np.int32)
            chunk, ch, cw, mask = make_hdf5_chunk(tmp_path, data,
                                                  name="src%d.h5" % i)
            a.submit_tile(int(s), r, c, h, w, chunk, ch, cw, mask)
            live[int(s)] = (r, c, data)
        gone = rng.choice(list(live), size=2, replace=False)
        for s in gone:
            a.withdraw_tile(int(s))
            del live[int(s)]
        a.export(out)
    expect = reference_mosaic(shape, fill, [(s, *live[s]) for s in live])
    np.testing.assert_array_equal(read_export(out), expect)


@pytest.mark.parametrize("seed", range(6))
def test_randomized_against_oracle(tmp_path, seed):
    rng = np.random.default_rng(100 + seed)
    shape = (48, 40)
    fill = -7
    tiles = []
    live = {}
    out = os.path.join(tmp_path, "o.h5")
    with ElevationArchive(shape, "/elev", fill_value=fill) as a:
        surveys = rng.choice(range(1, 500), size=12, replace=False)
        for i, s in enumerate(surveys):
            h = int(rng.integers(3, 15))
            w = int(rng.integers(3, 15))
            r = int(rng.integers(0, shape[0] - h + 1))
            c = int(rng.integers(0, shape[1] - w + 1))
            ch = h + int(rng.integers(0, 4))
            cw = w + int(rng.integers(0, 4))
            full = rng.integers(-50, 50, size=(ch, cw), dtype=np.int32)
            a.submit_tile(int(s), r, c, h, w, *craft_tile(full))
            arr = full[:h, :w].copy()
            tiles.append((int(s), r, c, arr))
            live[int(s)] = (r, c, arr)
            if i == 6:  # withdraw a few mid-stream
                for s_gone in rng.choice(surveys[:7], size=3, replace=False):
                    a.withdraw_tile(int(s_gone))
                    del live[int(s_gone)]
        a.export(out)
    expect = reference_mosaic(shape, fill, [(s, *live[s]) for s in live])
    np.testing.assert_array_equal(read_export(out), expect)


def test_export_anytime_and_closed_archive(tmp_path):
    out1 = os.path.join(tmp_path, "a.h5")
    out2 = os.path.join(tmp_path, "b.h5")
    a = ElevationArchive((4, 4), "/e", fill_value=1)
    a.export(out1)  # empty mosaic
    a.submit_tile(1, 0, 0, 2, 2, *craft_tile(np.full((2, 2), 5, np.int32)))
    a.export(out2)
    np.testing.assert_array_equal(read_export(out1, "/e"),
                                  np.full((4, 4), 1, np.int32))
    got = read_export(out2, "/e")
    assert got[0, 0] == 5 and got[3, 3] == 1
    a.close()
    a.close()  # idempotent
    with pytest.raises(ValueError):
        a.submit_tile(2, 0, 0, 1, 1, *craft_tile(np.ones((1, 1), np.int32)))
    with pytest.raises(ValueError):
        a.export(out1)
    with pytest.raises(ValueError):
        a.withdraw_tile(1)
