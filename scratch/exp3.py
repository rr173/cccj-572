import sys, os, shutil
sys.path.insert(0, '/workspace/.pylibs')
import h5py, numpy as np
from h5py import h5d, h5s, h5p, h5f

D = '/workspace/scratch/data3'
shutil.rmtree(D, ignore_errors=True); os.makedirs(D)
f1 = os.path.join(D,'a.h5')
with h5py.File(f1,'w') as f:
    d = f.create_dataset('d', shape=(6,4), dtype=np.int32, chunks=(2,2), fletcher32=True)
    d[0:2] = np.arange(8,dtype=np.int32).reshape(2,4)   # chunks (0,0),(0,1) allocated; row 2+ unallocated
    c = f.create_dataset('c', data=np.arange(12,dtype=np.int32).reshape(3,4))  # contiguous
    f.create_group('g')
    v = f.create_dataset('vshape', shape=(6,4), dtype=np.int32)  # compact? no storage written

with h5py.File(f1,'r') as f:
    for name in ('d','c','vshape'):
        pl = f[name].id.get_create_plist()
        print(name, 'layout=', pl.get_layout(), 'VIRTUAL=',h5d.VIRTUAL,'CONTIG=',h5d.CONTIGUOUS,'COMPACT=',h5d.COMPACT,
              'fillstatus=', pl.fill_value_defined(), 'hl fill=', f[name].fillvalue)
    did = f['d'].id
    print('chunk size:', did.get_create_plist().get_chunk())
    for coord in ((0,0),(2,0),(4,2)):
        try:
            info = did.get_chunk_info_by_coord(coord)
            print('chunk', coord, 'offset', info.byte_offset, 'size', info.size)
        except Exception as e:
            print('chunk', coord, 'RAISES', type(e).__name__, str(e)[:80])

# point-selection low-level read on chunked dataset
with h5py.File(f1,'r') as f:
    did = f['d'].id
    fspace = h5s.create_simple((6,4))
    coords = np.array([[0,0],[1,3],[3,1]], dtype=np.int64)
    fspace.select_elements(coords)
    mspace = h5s.create_simple((3,))
    out = np.empty(3, dtype=np.int32)
    did.read(mspace, fspace, out)
    print('point read chunked:', out)
    # contiguous point read
    cid = f['c'].id
    fs2 = h5s.create_simple((3,4)); fs2.select_elements(np.array([[0,0],[2,3]],dtype=np.int64))
    ms2 = h5s.create_simple((2,)); o2 = np.empty(2,dtype=np.int32)
    cid.read(ms2, fs2, o2)
    print('point read contiguous:', o2)

# missing file / missing dset / wrong object
try:
    h5py.File(os.path.join(D,'nope.h5'),'r')
except Exception as e:
    print('missing file:', type(e).__name__, str(e)[:80])
with h5py.File(f1,'r') as f:
    try:
        _ = f['ghost']
    except Exception as e:
        print('missing dset:', type(e).__name__, str(e)[:80])
    try:
        _ = f['g/x']
    except Exception as e:
        print('path via group:', type(e).__name__, str(e)[:80])
    print('group object type:', type(f['g']).__name__, 'is Dataset:', isinstance(f['g'], h5py.Dataset))

# cross-rank VDS: 1D vds -> 2D source
vds = os.path.join(D,'v.h5')
with h5py.File(vds,'w') as f:
    layout = h5py.VirtualLayout(shape=(12,), dtype=np.int32)
    layout[:12] = h5py.VirtualSource(f1,'c',shape=(3,4))
    f.create_virtual_dataset('v', layout, fillvalue=-9)
with h5py.File(vds,'r') as f:
    print('cross-rank read:', f['v'][:])
    print('fillvalue attr:', f['v'].fillvalue)
