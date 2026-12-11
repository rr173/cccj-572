# This file is part of h5py, a Python interface to the HDF5 library.
#
# http://www.h5py.org
#
# License:  Standard 3-clause BSD; see "license.txt" for full license terms
#           and contributor agreement.

"""
Archival of elevation survey tiles into a mosaic elevation map.

This module provides :class:`ElevationArchive`, which lets an archivist
submit elevation survey tiles one at a time and export, at any moment, a
plain two-dimensional ``int32`` HDF5 dataset that any h5py installation can
reopen on its own.

Each tile is delivered as the *raw HDF5 chunk bytes* of a two-dimensional,
chunked, little-endian ``int32`` dataset whose filter pipeline is, in order:
shuffle, gzip (deflate) and Fletcher32.  A per-chunk filter mask records
which of those filters were actually skipped when the chunk was written
(bit 0: shuffle, bit 1: deflate, bit 2: Fletcher32).

Mosaic rules
------------
* Every tile carries a globally unique, positive *survey number*.  Where
  the valid regions of several tiles overlap, the elevation from the tile
  with the highest survey number wins -- arrival order is irrelevant.
* The fill value is only used for pixels that no valid tile covers.  A
  genuine elevation that happens to equal the fill value still overrides
  older elevations.
* Any received tile can be withdrawn by survey number.  Positions it used
  to cover fall back to the highest remaining elevation, or to the fill
  value when nothing else covers them.  All other positions are unchanged.
  There is no need to resubmit old tiles.
* Tiles that fail validation are rejected wholesale -- no coordinate of a
  bad tile ever enters the mosaic -- and the archive session keeps
  accepting further tiles.

The archive keeps decoded tiles in a temporary file, so its in-memory
footprint stays small even for very large maps.
"""

import operator
import tempfile
import zlib

import numpy as np

from .files import File

__all__ = ["ElevationArchive", "InvalidTileError"]


# The filter pipeline of the source datasets is, in order:
#   shuffle (filter index 0), deflate (index 1), fletcher32 (index 2).
# In the per-chunk filter mask, bit N corresponds to the N-th filter in the
# pipeline and is set when that filter was skipped for the chunk.
_MASK_SHUFFLE = 0x1
_MASK_DEFLATE = 0x2
_MASK_FLETCHER32 = 0x4
_KNOWN_MASK = _MASK_SHUFFLE | _MASK_DEFLATE | _MASK_FLETCHER32

_ITEMSIZE = 4  # bytes per int32 elevation

# Rejection reasons for invalid tiles (see InvalidTileError.reason).
REASON_TRUNCATED = "truncated chunk data"
REASON_UNDECODABLE = "chunk data cannot be decompressed"
REASON_FLETCHER32 = "fletcher32 checksum mismatch"
REASON_SIZE = "decoded byte count does not match chunk dimensions"
REASON_MASK = "filter mask has unknown bits"

_INT32_MIN = -(2 ** 31)
_INT32_MAX = 2 ** 31 - 1

# Target size of one compositing band (and of one HDF5 chunk) at export.
_BAND_BYTES = 8 * 1024 * 1024


class InvalidTileError(ValueError):
    """A submitted tile failed validation and was rejected.

    Attributes
    ----------
    survey : int
        Survey number of the offending tile.
    reason : str
        Why the tile was rejected.  One of:

        * ``"truncated chunk data"``
        * ``"chunk data cannot be decompressed"``
        * ``"fletcher32 checksum mismatch"``
        * ``"decoded byte count does not match chunk dimensions"``
        * ``"filter mask has unknown bits"``
    """

    def __init__(self, survey, reason):
        self.survey = survey
        self.reason = reason
        super().__init__("tile %d: %s" % (survey, reason))


def _fletcher32_checksum(buf):
    """HDF5's Fletcher32 checksum of *buf* as a 32-bit integer.

    This reproduces H5_checksum_fletcher32(): big-endian 16-bit words,
    sums folded modulo 65535, result ``(sum2 << 16) | sum1``.
    """
    body = np.frombuffer(buf, dtype=np.uint8)
    nodd = len(body) & 1
    even = body[:-1] if nodd else body
    words = even.view(">u2").astype(np.uint64)
    n = words.shape[0]
    if n:
        sum1 = int(words.sum())
        sum2 = int((words * np.arange(n, 0, -1, dtype=np.uint64)).sum())
    else:
        sum1 = sum2 = 0
    if nodd:
        sum1 += int(body[-1]) << 8
        sum2 += sum1

    def fold(x):
        # (x & 0xffff) + (x >> 16) applied until 16 bits: values congruent
        # to 0 mod 65535 are represented as 65535, except zero itself.
        r = x % 65535
        return 65535 if (r == 0 and x != 0) else r

    sum1 = fold(sum1)
    sum2 = fold(sum2)
    return ((sum2 << 16) | sum1) & 0xFFFFFFFF


def _unshuffle(data):
    """Reverse the HDF5 shuffle filter for 4-byte elements."""
    n = len(data) // _ITEMSIZE
    planes = np.frombuffer(data, dtype=np.uint8).reshape(_ITEMSIZE, n)
    return planes.T.copy().reshape(-1).tobytes()


def _decode_chunk(chunk, chunk_height, chunk_width, filter_mask, survey):
    """Decode raw chunk bytes to the little-endian int32 payload.

    Raises InvalidTileError (carrying *survey* and the reason) on any
    inconsistency.
    """
    if filter_mask & ~_KNOWN_MASK:
        raise InvalidTileError(survey, REASON_MASK)

    expected = chunk_height * chunk_width * _ITEMSIZE
    data = chunk

    # Filters are undone in reverse pipeline order: fletcher32, deflate,
    # shuffle.  Each is applied unless its mask bit says it was skipped.
    if not filter_mask & _MASK_FLETCHER32:
        if len(data) < 4:
            raise InvalidTileError(survey, REASON_TRUNCATED)
        body, tail = data[:-4], data[-4:]
        stored = int.from_bytes(tail, "little")
        computed = _fletcher32_checksum(body)
        # HDF5 also tolerates the byte-reversed checksum written by
        # library versions before 1.6.3; match that behaviour.
        packed = computed.to_bytes(4, "little")
        reversed_ = int.from_bytes(
            bytes((packed[1], packed[0], packed[3], packed[2])), "little"
        )
        if stored != computed and stored != reversed_:
            raise InvalidTileError(survey, REASON_FLETCHER32)
        data = body

    if not filter_mask & _MASK_DEFLATE:
        dobj = zlib.decompressobj()
        try:
            # Bound the output so a bogus stream cannot balloon in memory;
            # the restored payload may never exceed the expected size.
            data = dobj.decompress(data, expected + 1)
        except zlib.error as exc:
            msg = str(exc)
            if msg.startswith("Error -5") or "incomplete" in msg \
                    or "truncated" in msg:
                raise InvalidTileError(survey, REASON_TRUNCATED) from None
            raise InvalidTileError(survey, REASON_UNDECODABLE) from None
        if len(data) > expected:
            raise InvalidTileError(survey, REASON_SIZE)
        if not dobj.eof:
            # The compressed stream ended before its logical end.
            raise InvalidTileError(survey, REASON_TRUNCATED)

    if not filter_mask & _MASK_SHUFFLE:
        if len(data) % _ITEMSIZE:
            raise InvalidTileError(survey, REASON_SIZE)
        data = _unshuffle(data)

    if len(data) != expected:
        raise InvalidTileError(survey, REASON_SIZE)
    return data


class _Tile:
    """Bookkeeping for one archived tile (decoded data lives on disk)."""

    __slots__ = ("survey", "row", "col", "height", "width", "offset", "nbytes")

    def __init__(self, survey, row, col, height, width, offset, nbytes):
        self.survey = survey
        self.row = row
        self.col = col
        self.height = height
        self.width = width
        self.offset = offset
        self.nbytes = nbytes


def _index(value, name):
    """Coerce *value* to a Python int via __index__ or raise TypeError."""
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError("%s must be an integer, got %r" % (name, value)) \
            from None


class ElevationArchive:
    """Collect elevation survey tiles and export a mosaic elevation map.

    Parameters
    ----------
    shape : (int, int)
        ``(rows, cols)`` of the full elevation map.
    dataset_path : str
        Path of the dataset to create inside exported HDF5 files, e.g.
        ``"/elevation"`` or ``"survey/elevation"``.  Intermediate groups
        are created on export.
    fill_value : int, optional
        Elevation written where no valid tile covers a pixel (default 0).
        Also stored as the dataset's fill value.

    The archive is a context manager; closing it discards the temporary
    tile storage.  Exported files do not depend on the archive session.
    """

    def __init__(self, shape, dataset_path, fill_value=0):
        try:
            rows, cols = shape
        except (TypeError, ValueError):
            raise TypeError(
                "shape must be a (rows, cols) pair, got %r" % (shape,)
            ) from None
        rows = _index(rows, "shape[0]")
        cols = _index(cols, "shape[1]")
        if rows < 1 or cols < 1:
            raise ValueError("shape entries must be positive, got %r"
                             % ((rows, cols),))

        if not isinstance(dataset_path, str):
            raise TypeError("dataset_path must be a string, got %r"
                            % (dataset_path,))
        dataset_path = dataset_path.rstrip("/")
        if not dataset_path or dataset_path == "/":
            raise ValueError("dataset_path must name a dataset, got %r"
                             % (dataset_path,))

        fill_value = _index(fill_value, "fill_value")
        if not _INT32_MIN <= fill_value <= _INT32_MAX:
            raise ValueError("fill_value %d does not fit in int32"
                             % fill_value)

        self._shape = (rows, cols)
        self._dataset_path = dataset_path
        self._fill_value = fill_value
        self._tiles = {}            # survey number -> _Tile
        self._data_file = tempfile.TemporaryFile(
            mode="w+b", prefix="h5py-elevation-")
        self._data_end = 0

    # -- introspection ----------------------------------------------------

    @property
    def shape(self):
        """Shape ``(rows, cols)`` of the full elevation map."""
        return self._shape

    @property
    def dataset_path(self):
        """Path of the dataset created inside exported files."""
        return self._dataset_path

    @property
    def fill_value(self):
        """Fill value used for pixels no valid tile covers."""
        return self._fill_value

    @property
    def surveys(self):
        """Sorted tuple of the survey numbers currently archived."""
        return tuple(sorted(self._tiles))

    def __len__(self):
        return len(self._tiles)

    def __repr__(self):
        return ("<ElevationArchive shape=%s tiles=%d dataset=%r>"
                % (self._shape, len(self._tiles), self._dataset_path))

    def _check_open(self):
        if self._data_file is None:
            raise ValueError("archive is closed")

    # -- tile intake ------------------------------------------------------

    def submit_tile(self, survey, row, col, height, width, chunk,
                    chunk_height, chunk_width, filter_mask):
        """Validate and archive one survey tile.

        Parameters
        ----------
        survey : int
            Globally unique, positive survey number of this tile.
        row, col : int
            Coordinates of the tile's top-left corner in the full map.
        height, width : int
            Valid extent of the tile.  The valid region starts at the
            chunk's top-left corner and may be smaller than the full
            chunk; only the valid region takes part in the mosaic.  It
            must lie inside the full map.
        chunk : bytes-like
            Raw HDF5 chunk bytes as stored in the source file.
        chunk_height, chunk_width : int
            Full dimensions of the source chunk.
        filter_mask : int
            HDF5 filter mask of the chunk: bit 0, 1 and 2 mark the
            shuffle, deflate and Fletcher32 filters as skipped,
            respectively.  Any other bit is an error.

        Raises
        ------
        InvalidTileError
            If the chunk bytes fail validation (truncated data,
            undecodable compression, Fletcher32 mismatch, wrong decoded
            size or unknown mask bits).  The tile is rejected and the
            session stays usable.
        ValueError
            If the geometry or the survey number violate the archive's
            contract (e.g. duplicate survey number, tile reaching outside
            the map).
        """
        self._check_open()
        survey = _index(survey, "survey")
        if survey < 1:
            raise ValueError("tile %d: survey number must be positive"
                             % survey)
        if survey in self._tiles:
            raise ValueError("tile %d: survey number already archived"
                             % survey)

        row = _index(row, "row")
        col = _index(col, "col")
        height = _index(height, "height")
        width = _index(width, "width")
        chunk_height = _index(chunk_height, "chunk_height")
        chunk_width = _index(chunk_width, "chunk_width")
        filter_mask = _index(filter_mask, "filter_mask")
        rows, cols = self._shape
        if row < 0 or col < 0:
            raise ValueError("tile %d: negative origin (%d, %d)"
                             % (survey, row, col))
        if height < 1 or width < 1:
            raise ValueError("tile %d: valid extent must be positive, got "
                             "(%d, %d)" % (survey, height, width))
        if row + height > rows or col + width > cols:
            raise ValueError("tile %d: valid region (%d:%d, %d:%d) reaches "
                             "outside the map %s"
                             % (survey, row, row + height, col,
                                col + width, self._shape))
        if chunk_height < 1 or chunk_width < 1:
            raise ValueError("tile %d: chunk dimensions must be positive, "
                             "got (%d, %d)"
                             % (survey, chunk_height, chunk_width))
        if height > chunk_height or width > chunk_width:
            raise ValueError("tile %d: valid extent (%d, %d) exceeds chunk "
                             "dimensions (%d, %d)"
                             % (survey, height, width, chunk_height,
                                chunk_width))

        try:
            chunk = memoryview(chunk).tobytes()
        except TypeError:
            raise TypeError("tile %d: chunk must be a bytes-like object"
                            % survey) from None

        payload = _decode_chunk(chunk, chunk_height, chunk_width,
                                filter_mask, survey)
        block = np.frombuffer(payload, dtype="<i4") \
            .reshape(chunk_height, chunk_width)[:height, :width]
        block = np.ascontiguousarray(block)

        offset = self._data_end
        self._data_file.seek(offset)
        self._data_file.write(block.data)
        self._data_end = offset + block.nbytes
        self._tiles[survey] = _Tile(survey, row, col, height, width,
                                    offset, block.nbytes)

    def withdraw_tile(self, survey):
        """Withdraw a previously received tile by survey number.

        Positions the tile used to cover revert to the highest remaining
        elevation, or to the fill value when no other valid tile covers
        them.  Raises KeyError if no tile with that number is archived.
        """
        self._check_open()
        survey = _index(survey, "survey")
        try:
            del self._tiles[survey]
        except KeyError:
            raise KeyError("no tile with survey number %d" % survey) \
                from None

    # -- export -----------------------------------------------------------

    def _band_rows(self):
        rows, cols = self._shape
        return max(1, min(rows, _BAND_BYTES // (cols * _ITEMSIZE)))

    def _read_rows(self, tile, r0, r1):
        """Read rows [r0, r1) of a tile's valid region from the spill file."""
        self._data_file.seek(tile.offset + r0 * tile.width * _ITEMSIZE)
        buf = self._data_file.read((r1 - r0) * tile.width * _ITEMSIZE)
        return np.frombuffer(buf, dtype="<i4").reshape(r1 - r0, tile.width)

    def export(self, filename):
        """Write the current mosaic to *filename* as a standalone HDF5 file.

        The file contains one two-dimensional ``int32`` dataset of the
        archive's shape at the configured dataset path, with the fill
        value recorded as the dataset's fill value.  Every pixel covered
        by at least one valid tile takes the elevation of the covering
        tile with the highest survey number; all other pixels take the
        fill value.  The returned file does not depend on this archive
        session nor on the original tiles.  Returns *filename*.
        """
        self._check_open()
        rows, cols = self._shape
        band_rows = self._band_rows()
        # Highest survey number paints last and therefore wins.
        tiles = sorted(self._tiles.values(),
                       key=operator.attrgetter("survey"))
        with File(filename, "w") as f:
            dset = f.create_dataset(self._dataset_path, shape=self._shape,
                                    dtype=np.dtype("<i4"),
                                    chunks=(band_rows, cols),
                                    fillvalue=self._fill_value)
            for r0 in range(0, rows, band_rows):
                r1 = min(r0 + band_rows, rows)
                band = np.full((r1 - r0, cols), self._fill_value,
                               dtype=np.dtype("<i4"))
                for tile in tiles:
                    if tile.row >= r1 or tile.row + tile.height <= r0:
                        continue
                    tr0 = max(tile.row, r0)
                    tr1 = min(tile.row + tile.height, r1)
                    band[tr0 - r0:tr1 - r0,
                         tile.col:tile.col + tile.width] = \
                        self._read_rows(tile, tr0 - tile.row,
                                        tr1 - tile.row)
                dset[r0:r1, :] = band
        return filename

    # -- lifecycle ----------------------------------------------------------

    def close(self):
        """Discard the temporary tile storage (exported files are kept)."""
        if self._data_file is not None:
            self._data_file.close()
            self._data_file = None
            self._tiles.clear()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc_info):
        self.close()
