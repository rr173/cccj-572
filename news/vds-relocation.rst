New features
------------

* Added :func:`h5py.relocate_virtual_dataset` to rebuild a (possibly
  multi-layer, cross-file) virtual dataset in a new archive file, redirecting
  every terminal leaf dataset from its old file path to a caller-supplied new
  path, while preserving the root dataset's path, shape, dtype and the fill
  values of every virtual layer.
* Added :func:`h5py.verify_window` to read a 1-D segment or 2-D rectangle of a
  relocated virtual dataset and distinguish genuine source values,
  intentionally unmapped (fill-value) positions, and positions whose source
  could not be read.  Unreadable sources are reported with their matrix
  coordinates, the new file and dataset names, and the reason; readable
  observations in the same window are still delivered.
