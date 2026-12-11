import sys, os, shutil
sys.path.insert(0, '/workspace/.pylibs')
import h5py, numpy as np
from h5py._hl.vds_relocate import (
    relocate_virtual_dataset, verify_window, ReadStatus, RelocationError
)

ROOT = '/workspace/vds_reloc/case1'
shutil.rmtree(ROOT, ignore_errors=True); os.makedirs(ROOT)
old_dir = os.path.join(ROOT, 'old'); new_dir = os.path.join(ROOT, 'new')
os.makedirs(old_dir); os.makedirs(new_dir)

# two leaf files in different dirs, same basename, same dataset path
for sub in ('dirA', 'dirB'):
    d = os.path.join(old_dir, sub); os.makedirs(d)
    with h5py.File(os.path.join(d, 'obs.h5'), 'w') as f:
        base = 0 if sub == 'dirA' else 100
        f.create_dataset('meas/x', data=(np.arange(8, dtype=np.int32) + base),
                         chunks=(4,), fletcher32=True)

oldA = os.path.join(old_dir, 'dirA', 'obs.h5')
oldB = os.path.join(old_dir, 'dirB', 'obs.h5')
newA = os.path.join(new_dir, 'dirA', 'obs.h5')
newB = os.path.join(new_dir, 'dirB', 'obs.h5')
os.makedirs(os.path.dirname(newA)); os.makedirs(os.path.dirname(newB))
shutil.copy(oldA, newA); shutil.copy(oldB, newB)

# intermediate index file with a virtual dataset, then root on top
idx = os.path.join(old_dir, 'index.h5')
with h5py.File(idx, 'w') as f:
    layout = h5py.VirtualLayout(shape=(12,), dtype=np.int32)
    layout[:8] = h5py.VirtualSource(oldA, 'meas/x', shape=(8,))
    layout[8:12] = h5py.VirtualSource(oldB, 'meas/x', shape=(8,))[:4]
    f.create_virtual_dataset('mid/v', layout, fillvalue=-11)

root = os.path.join(old_dir, 'root.h5')
with h5py.File(root, 'w') as f:
    layout = h5py.VirtualLayout(shape=(16,), dtype=np.int32)
    layout[:12] = h5py.VirtualSource(idx, 'mid/v', shape=(12,))
    # last 4 intentionally unmapped (root fill)
    f.create_virtual_dataset('matrix/obs', layout, fillvalue=-77)

product = os.path.join(ROOT, 'archive', 'product.h5')
relocate_virtual_dataset(
    root, '/matrix/obs',
    {oldA: newA, oldB: newB},
    product,
)
print('product written:', product)

# plain h5py reads before old files removed still work; then remove old files
with h5py.File(product, 'r') as f:
    d = f['matrix/obs']
    print('shape/dtype/fill:', d.shape, d.dtype, d.fillvalue)
    print('plain read (old still present):', d[:])

shutil.rmtree(old_dir)
with h5py.File(product, 'r') as f:
    print('plain read after old removed:', f['matrix/obs'][:])

rep = verify_window(product, '/matrix/obs', np.s_[2:14])
print('verify values:', rep.values)
print('verify status:', rep.status)
print('ok:', rep.ok, 'issues:', rep.issues)
assert rep.status.tolist() == [ReadStatus.SOURCE]*10 + [ReadStatus.EMPTY]*2
assert rep.values[-2:].tolist() == [-77, -77]
print('SMOKE1 OK')
