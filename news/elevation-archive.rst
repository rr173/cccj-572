New features
------------

* Added :class:`h5py.ElevationArchive`, an archival helper for elevation
  survey tiles.  Tiles are submitted one at a time as raw HDF5 chunk bytes
  from a 2-D chunked little-endian ``int32`` dataset whose filter pipeline
  is shuffle, gzip and Fletcher32, together with a per-chunk filter mask.
  Each tile carries a globally unique positive survey number, a top-left
  coordinate and a valid extent (which may be smaller than the full chunk).
  The archive decodes and validates every tile on arrival -- truncated
  data, undecodable compression, Fletcher32 mismatches, wrong decoded
  sizes and unknown mask bits are rejected with the survey number and the
  reason, and the session keeps accepting further tiles.  Overlapping
  positions resolve to the tile with the highest survey number regardless
  of arrival order; uncovered positions use the configured fill value, and
  genuine elevations equal to the fill value still override older ones.
  Received tiles can be withdrawn by survey number, restoring the next
  best elevation (or the fill value) underneath.  ``export()`` writes the
  current mosaic as a plain 2-D ``int32`` HDF5 file that reopens
  independently of the archive session, and decoded tiles are kept in
  temporary on-disk storage so the in-memory footprint stays small even
  for very large maps.
* Added :class:`h5py.InvalidTileError`, raised when a submitted tile fails
  validation; it carries the offending tile's ``survey`` number and the
  rejection ``reason``.
