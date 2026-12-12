"""多进程测试: 单写者互斥、更正与复核并发、跨进程快照、整理并发。"""

import os
import sys
import tempfile

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc, read_out, write_arrays  # noqa: E402

N = 2000
RNG = np.random.default_rng(77)


def build_source(path):
    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    with h5py.File(path, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    return a0, b0


def main():
    tmp = tempfile.mkdtemp(prefix="labws_mp_")
    ws = os.path.join(tmp, "ws")
    a0, b0 = build_source(os.path.join(tmp, "src.h5"))
    core.create_workspace(os.path.join(tmp, "src.h5"), ws, "reading", "calibration")

    # ---- 单写者互斥 ---------------------------------------------------- #
    w1 = Proc()
    w1.send({"cmd": "writer_open", "workdir": ws})
    w2 = Proc()
    resp = w2.send_raw({"cmd": "writer_open", "workdir": ws, "blocking": False})
    assert resp.get("locked"), "第二个写者应被拒绝, 实际: %s" % resp
    w2.stop()

    # ---- 复核进程在更正期间持续读取 ------------------------------------ #
    reader = Proc()
    reader.send({"cmd": "view_open", "workdir": ws})  # 固定 v0
    cur_reader = Proc()
    cur_reader.send({"cmd": "view_open", "workdir": ws})  # 也固定 v0

    rng = np.random.default_rng(1)
    n_corr = 12
    expected = [None] * n_corr
    for k in range(n_corr):
        lo, hi = 100 * k, 100 * k + 250
        ca = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        cb = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        expected[k] = (lo, hi, ca, cb)
        pa, pb = write_arrays(tmp, "c%d" % k, ca, cb)
        resp = w1.send(
            {"cmd": "correct", "lo": lo, "hi": hi, "a_file": pa, "b_file": pb}
        )
        assert resp["version"] == k + 1

        # 老视图始终是 v0 内容
        out = os.path.join(tmp, "rold%d" % k)
        reader.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
        ra, rb = read_out(out)
        assert np.array_equal(ra, a0) and np.array_equal(rb, b0)

    # 老视图复读稳定
    out = os.path.join(tmp, "rold_final")
    reader.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    ra, rb = read_out(out)
    assert np.array_equal(ra, a0) and np.array_equal(rb, b0)

    # 新视图看到全部更正
    fresh = Proc()
    fresh.send({"cmd": "view_open", "workdir": ws})
    out = os.path.join(tmp, "fresh")
    fresh.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    fa, fb = read_out(out)
    ea, eb = a0.copy(), b0.copy()
    for lo, hi, ca, cb in expected:
        ea[lo:hi] = ca
        eb[lo:hi] = cb
    assert np.array_equal(fa, ea) and np.array_equal(fb, eb)

    # 跨进程快照: 写者保存, 新复核进程凭标识重开
    resp = w1.send({"cmd": "snapshot"})
    sid = resp["sid"]
    snap_proc = Proc()
    resp = snap_proc.send({"cmd": "view_open", "workdir": ws, "snapshot": sid})
    assert resp["version"] == n_corr
    out = os.path.join(tmp, "snap")
    snap_proc.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    sa, sb = read_out(out)
    assert np.array_equal(sa, ea) and np.array_equal(sb, eb)
    snap_proc.stop()

    # ---- 整理期间复核可读, 整理后视图与快照仍有效 ---------------------- #
    w1.send({"cmd": "compact"})
    # 老视图 (v0) 整理后仍可读
    out = os.path.join(tmp, "rold_post")
    reader.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    ra, rb = read_out(out)
    assert np.array_equal(ra, a0) and np.array_equal(rb, b0)
    # 快照重开
    snap_proc2 = Proc()
    snap_proc2.send({"cmd": "view_open", "workdir": ws, "snapshot": sid})
    out = os.path.join(tmp, "snap2")
    snap_proc2.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    sa, sb = read_out(out)
    assert np.array_equal(sa, ea) and np.array_equal(sb, eb)
    snap_proc2.stop()

    # 整理后还能继续更正, 另一进程读到新版本
    ca = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    cb = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    pa, pb = write_arrays(tmp, "post", ca, cb)
    resp = w1.send(
        {"cmd": "correct", "lo": 5, "hi": 15, "a_file": pa, "b_file": pb}
    )
    assert resp["version"] == n_corr + 1
    after = Proc()
    after.send({"cmd": "view_open", "workdir": ws})
    out = os.path.join(tmp, "after")
    after.send({"cmd": "view_read", "lo": 5, "hi": 15, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, ca) and np.array_equal(xb, cb)
    after.stop()

    # ---- 写者正常关闭后, 新写者可以接管 -------------------------------- #
    w1.send({"cmd": "writer_close"})
    w1.stop()
    w3 = Proc()
    w3.send({"cmd": "writer_open", "workdir": ws})
    resp = w3.send({"cmd": "version"})
    assert resp["version"] == n_corr + 1
    w3.stop()

    reader.stop()
    cur_reader.stop()
    fresh.stop()
    print("multiproc: OK; workdir =", ws)


if __name__ == "__main__":
    main()


def test_multiprocess():
    main()
