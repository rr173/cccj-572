import sys, os, shutil
sys.path.insert(0, '/workspace/.pylibs')
import h5py, numpy as np

D = '/workspace/scratch/data2'
shutil.rmtree(D, ignore_errors=True); os.makedirs(D)
f1, f2 = [os.path.join(D, x) for x in ('a.h5','b.h5')]
with h5py.File(f1,'w') as f:
    f.create_dataset('d', data=np.arange(0,10,dtype=np.int32), chunks=(2,), fletcher32=True)
with h5py.File(f2,'w') as f:
    f.create_dataset('d', data=np.arange(100,110,dtype=np.int32), chunks=(2,), fletcher32=True)
vds = os.path.join(D,'v.h5')
with h5py.File(vds,'w') as f:
    layout = h5py.VirtualLayout(shape=(20,), dtype=np.int32)
    layout[:10] = h5py.VirtualSource(f1,'d',shape=(10,))
    layout[10:] = h5py.VirtualSource(f2,'d',shape=(10,))
    # also a mapping to a dataset that doesn't exist
    layout[0:0] = h5py.VirtualSource(f1,'missing',shape=(0,))
    f.create_virtual_dataset('v', layout, fillvalue=-7)

# missing dataset within existing file: build another vds
vds2 = os.path.join(D,'v2.h5')
with h5py.File(vds2,'w') as f:
    layout = h5py.VirtualLayout(shape=(5,), dtype=np.int32)
    layout[:5] = h5py.VirtualSource(f1,'ghost',shape=(5,))
    f.create_virtual_dataset('v', layout, fillvalue=-7)
with h5py.File(vds2,'r') as f:
    try:
        print('missing dset read ->', f['v'][:])
    except Exception as e:
        print('missing dset RAISES:', type(e).__name__, str(e)[:150])

# mixed: one whole file missing
os.rename(f2, f2+'.gone')
with h5py.File(vds,'r') as f:
    d = f['v']
    try:
        print('mixed full read ->', d[:])
    except Exception as e:
        print('mixed full RAISES:', type(e).__name__, str(e)[:150])
    try:
        print('good half only ->', d[:10])
    except Exception as e:
        print('good half RAISES:', type(e).__name__, str(e)[:150])
    try:
        print('bad half only ->', d[10:])
    except Exception as e:
        print('bad half RAISES:', type(e).__name__, str(e)[:150])
os.rename(f2+'.gone', f2)

# corrupt one chunk of f1 via low-level chunk info, check good chunks survive
with h5py.File(f1,'r+') as f:
    pass
# find chunk byte offsets
with h5py.File(f1,'r') as f:
    did = f['d'].id
    n = did.get_num_chunks()
    info = [did.get_chunk_info(i) for i in range(n)]
    for i,inf in enumerate(info):
        print('chunk', i, 'byte_offset', inf.byte_offset, 'size', inf.size, 'filter_mask', inf.filter_mask)
    target = info[2]  # chunk covering elements 4,5
# flip bytes inside that chunk (avoid the 4-byte fletcher trailer? flip mid bytes)
with open(f1,'r+b') as fh:
    fh.seek(target.byte_offset + 1)
    b = fh.read(4)
    fh.seek(target.byte_offset + 1)
    fh.write(bytes([b[0]^0xFF]))
with h5py.File(vds,'r') as f:
    d = f['v']
    for sl in ((0,2),(2,4),(4,6),(6,10),):
        try:
            print('window', sl, '->', d[sl[0]:sl[1]])
        except Exception as e:
            print('window', sl, 'RAISES:', type(e).__name__, str(e)[:120])
