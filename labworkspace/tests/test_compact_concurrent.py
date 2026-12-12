"""整理并发测试: 整理窗口内确认更正, 复核进程持续读取手中视图。"""

import os
import sys
import tempfile
import threading

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc, read_out  # noqa: E402

N = 3000
RNG = np.random.default_rng(31337)


def main():
    tmp = tempfile.mkdtemp(prefix="labws_cc_")
    ws = os.path.join(tmp, "ws")
    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    src = os.path.join(tmp, "src.h5")
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    core.create_workspace(src, ws, "reading", "calibration")

    w = core.Writer(ws)
    snap0 = w.save_snapshot()
    blocks = []
    for k in range(8):
        lo, hi = 200 * k, 200 * k + 300
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        w.correct(lo, hi, ca, cb)
        blocks.append((lo, hi, ca, cb))
    head_before = w.version
    assert head_before == 8
    snap8 = w.save_snapshot()

    # 复核进程长开 v0 与 v8 两个视图, 整理期间反复复读
    r0 = Proc()
    r0.send({"cmd": "view_open", "workdir": ws, "snapshot": snap0})
    r8 = Proc()
    r8.send({"cmd": "view_open", "workdir": ws, "snapshot": snap8})

    stop = threading.Event()

    def reader_loop(proc, tag, ref_a, ref_b):
        i = 0
        while not stop.is_set():
            out = os.path.join(tmp, "%s_%d" % (tag, i))
            proc.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
            xa, xb = read_out(out)
            assert np.array_equal(xa, ref_a) and np.array_equal(xb, ref_b)
            i += 1
        return i

    ea8, eb8 = a0.copy(), b0.copy()
    for lo, hi, ca, cb in blocks:
        ea8[lo:hi] = ca
        eb8[lo:hi] = cb

    t0 = threading.Thread(target=reader_loop, args=(r0, "r0", a0, b0))
    t8 = threading.Thread(target=reader_loop, args=(r8, "r8", ea8, eb8))
    t0.start()
    t8.start()

    # 整理 phase1 完成后、提交前, 在另一个线程确认一笔覆盖区间的更正
    done = threading.Event()

    def during_compact():
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=128)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=128)
        # 等 compact 进入 phase1 之后的钩子再动手
        fired.wait()
        v = w.correct(1000, 1128, ca, cb)
        result["version"] = v
        result["a"] = ca
        result["b"] = cb
        done.set()

    fired = threading.Event()
    result = {}

    def hook():
        fired.set()
        done.wait(timeout=10)

    core._hooks["compact_phase1_done"] = hook
    tcorr = threading.Thread(target=during_compact)
    tcorr.start()

    w.compact()  # 主线程整理
    tcorr.join(timeout=15)
    assert done.is_set(), "整理期间的更正未完成"
    core._hooks.clear()
    stop.set()
    t0.join()
    t8.join()

    new_v = result["version"]
    assert new_v == 9 and w.version == 9

    # 最新版本包含整理期间确认的更正
    cur = core.open_view(ws)
    ga, gb = cur.read(1000, 1128)
    assert np.array_equal(ga, result["a"]) and np.array_equal(gb, result["b"])
    ga, gb = cur.read(0, N)
    exp_a, exp_b = ea8.copy(), eb8.copy()
    exp_a[1000:1128] = result["a"]
    exp_b[1000:1128] = result["b"]
    assert np.array_equal(ga, exp_a) and np.array_equal(gb, exp_b)

    # 两个旧视图仍打开并可复读 (再读一轮)
    out = os.path.join(tmp, "final_r0")
    r0.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, a0) and np.array_equal(xb, b0)
    out = os.path.join(tmp, "final_r8")
    r8.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, ea8) and np.array_equal(xb, eb8)

    # 快照重开正确
    for sid, ref in ((snap0, a0), (snap8, ea8)):
        v = core.open_view(ws, snapshot=sid)
        xa, _ = v.read(0, N)
        assert np.array_equal(xa, ref)
        v.close()

    # 整理后再整理一次也稳定, 且继续更正正常
    w.compact()
    nv = w.correct(0, 5, np.ones(5, np.int32), np.full(5, 9, np.int32))
    assert nv == 10
    xa, xb = core.open_view(ws).read(0, 5)
    assert np.array_equal(xa, np.ones(5, np.int32))
    assert np.array_equal(xb, np.full(5, 9, np.int32))
    # 旧视图依然固定
    out = os.path.join(tmp, "final_r0b")
    r0.send({"cmd": "view_read", "lo": 0, "hi": 5, "out": out})
    xa, _ = read_out(out)
    assert np.array_equal(xa, a0[0:5])

    r0.stop()
    r8.stop()
    w.close()
    print("compact-concurrent: OK")


if __name__ == "__main__":
    main()


def test_compact_concurrent():
    main()
