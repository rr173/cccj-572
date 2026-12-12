"""交错压力: 多个复核进程长开不同版本, 写进程持续更正并反复整理。"""

import os
import sys
import tempfile
import threading
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc, read_out  # noqa: E402

N = 4000
RNG = np.random.default_rng(555)


def main():
    tmp = tempfile.mkdtemp(prefix="labws_stress_")
    ws = os.path.join(tmp, "ws")
    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    with h5py.File(os.path.join(tmp, "s.h5"), "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    core.create_workspace(os.path.join(tmp, "s.h5"), ws, "reading", "calibration")

    w = core.Writer(ws)
    snap_v0 = w.save_snapshot()

    # 先做 5 次更正, 在 v3 存快照并开长开视图
    state_a, state_b = a0.copy(), b0.copy()
    for k in range(1, 6):
        lo = (k * 137) % (N - 200)
        hi = lo + 200
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=200)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=200)
        w.correct(lo, hi, ca, cb)
        state_a[lo:hi] = ca
        state_b[lo:hi] = cb
        if k == 3:
            sid3 = w.save_snapshot()
            ref3_a, ref3_b = state_a.copy(), state_b.copy()

    # 复核进程: v0、v3、当前 head(v5) 各一个, 后台持续复读
    procs = []
    refs = [
        (snap_v0, a0, b0),
        (sid3, ref3_a, ref3_b),
    ]
    for sid, ra, rb in refs:
        p = Proc()
        p.send({"cmd": "view_open", "workdir": ws, "snapshot": sid})
        procs.append((p, ra, rb))
    phead = Proc()
    phead.send({"cmd": "view_open", "workdir": ws})
    procs.append((phead, state_a.copy(), state_b.copy()))

    stop = threading.Event()
    errors = []

    def loop(proc, ref_a, ref_b, tag):
        i = 0
        while not stop.is_set():
            # 每次随机一个窗口, 覆盖窗口边界行
            lo = (i * 97) % (N - 50)
            hi = min(N, lo + 50 + (i % 300))
            out = os.path.join(tmp, "%s_%d" % (tag, i))
            try:
                proc.send({"cmd": "view_read", "lo": lo, "hi": hi, "out": out})
                xa, xb = read_out(out)
                if not (np.array_equal(xa, ref_a[lo:hi])
                        and np.array_equal(xb, ref_b[lo:hi])):
                    errors.append("%s 第 %d 次读取内容漂移" % (tag, i))
                    return
            except Exception as exc:  # noqa: BLE001
                errors.append("%s: %s" % (tag, exc))
                return
            i += 1

    threads = []
    for idx, (p, ra, rb) in enumerate(procs):
        t = threading.Thread(target=loop, args=(p, ra, rb, "r%d" % idx), daemon=True)
        t.start()
        threads.append(t)

    # 写线程: 交替更正与整理
    rng2 = np.random.default_rng(888)
    for k in range(20):
        lo = int(rng2.integers(0, N - 300))
        hi = lo + 300
        ca = rng2.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=300)
        cb = rng2.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=300)
        w.correct(lo, hi, ca, cb)
        state_a[lo:hi] = ca
        state_b[lo:hi] = cb
        if k % 3 == 2:
            w.compact()
        time.sleep(0.002)
    w.compact()

    time.sleep(0.5)  # 让读者再跑若干轮
    stop.set()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors

    # 长开视图最终复读
    out = os.path.join(tmp, "end0")
    procs[0][0].send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, a0) and np.array_equal(xb, b0)
    out = os.path.join(tmp, "end3")
    procs[1][0].send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, ref3_a) and np.array_equal(xb, ref3_b)

    # 当前视图是最新内容
    cur = core.open_view(ws)
    xa, xb = cur.read(0, N)
    assert np.array_equal(xa, state_a) and np.array_equal(xb, state_b)

    # 快照仍可重开
    v = core.open_view(ws, snapshot=snap_v0)
    assert np.array_equal(v.read(0, N)[0], a0)
    v.close()
    v = core.open_view(ws, snapshot=sid3)
    assert np.array_equal(v.read(0, N)[0], ref3_a)
    v.close()

    for p, _, _ in procs:
        p.stop()
    w.close()
    print("stress: OK")


if __name__ == "__main__":
    main()


def test_stress():
    main()
