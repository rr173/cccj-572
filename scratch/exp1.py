import sys, os, shutil
sys.path.insert(0, '/workspace/.pylibs')
import h5py, numpy as np

D = '/workspace/scratch/data1'
shutil.rmtree(D, ignore_errors=True); os.makedirs(D)
src = os.path.join(D, 'src.h5')
with h5py.File(src, 'w') as f:
    f.create_dataset('d', data=np.arange(10, dtype=np.int32), chunks=(5,), fletcher32=True)

vds = os.path.join(D, 'vds.h5')
with h5py.File(vds, 'w') as f:
    layout = h5py.VirtualLayout(shape=(10,), dtype=np.int32)
    layout[:] = h5py.VirtualSource(src, 'd', shape=(10,))
    f.create_virtual_dataset('v', layout, fillvalue=-7)

# 1. healthy read
with h5py.File(vds, 'r') as f:
    print('healthy:', f['v'][:])

# 2. missing source file
os.rename(src, src + '.gone')
with h5py.File(vds, 'r') as f:
    try:
        out = f['v'][:]
        print('missing-file read OK ->', out)
    except Exception as e:
        print('missing-file read RAISES:', type(e).__name__, e)
    # single element
    try:
        print('missing elem:', f['v'][3])
    except Exception as e:
        print('missing elem RAISES:', type(e).__name__, str(e)[:120])
os.rename(src + '.gone', src)

# 3. truncated file (cut tail)
sz = os.path.getsize(src)
with open(src, 'r+b') as fh:
    fh.truncate(sz - 200)
with h5py.File(vds, 'r') as f:
    try:
        print('truncated read ->', f['v'][:])
    except Exception as e:
        print('truncated RAISES:', type(e).__name__, str(e)[:160])
    # can we still open dataset and read first chunk?
    try:
        print('truncated elem0:', f['v'][0])
    except Exception as e:
        print('truncated elem0 RAISES:', type(e).__name__, str(e)[:120])
