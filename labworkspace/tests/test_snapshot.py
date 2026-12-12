"""复核员侧快照: 无写者锁保存、视图保存、与整理并发的安全性。"""

import os
import sys
import tempfile
import threading

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc  # noqa: E402

N = 1500
RNG = np.random.default_rng(4242)


def main():
    tmp = tempfile.mkdtemp(prefix="labws_snap_")
    ws = os.path.join(tmp, "ws")
    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    src = os.path.join(tmp, "s.h5")
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    core.create_workspace(src, ws, "reading", "calibration")

    w = core.Writer(ws)
    seq = []
    for k in range(1, 11):
        lo = 100 * k
        hi = lo + 120
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=hi - lo)
        w.correct(lo, hi, ca, cb)
        seq.append((lo, hi, ca, cb))

    def expected(version):
        ea, eb = a0.copy(), b0.copy()
        for i, (lo, hi, ca, cb) in enumerate(seq[:version], start=1):
            ea[lo:hi] = ca
            eb[lo:hi] = cb
        return ea, eb

    # 1. 复核进程在不接触写者的情况下保存快照 (显式版本 + head)
    rev = Proc()
    rev.send({"cmd": "view_open", "workdir": ws})
    sid5 = rev.send({"cmd": "save_snapshot", "version": 5})["sid"]
    sid_head = rev.send({"cmd": "save_snapshot"})["sid"]
    sid_view = rev.send({"cmd": "view_snapshot"})["sid"]  # 视图版本是 head=10
    assert core.list_snapshots(ws)[sid5] == 5

    # 2. 复核进程释放自己保存的快照 (模块级, 不经 Writer)
    rev.send({"cmd": "release_snapshot", "sid": sid_head})
    assert sid_head not in core.list_snapshots(ws)

    # 3. 快照在多次整理后仍可重开且内容正确
    w.compact()
    # 再制造新版本并整理
    for k in range(3):
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=50)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=50)
        w.correct(700 + k * 50, 750 + k * 50, ca, cb)
    w.compact()

    e5a, e5b = expected(5)
    e10a, e10b = expected(10)
    v5 = core.open_view(ws, snapshot=sid5)
    xa, xb = v5.read(0, N)
    assert np.array_equal(xa, e5a) and np.array_equal(xb, e5b)
    v10 = core.open_view(ws, snapshot=sid_view)
    xa, xb = v10.read(0, N)
    assert np.array_equal(xa, e10a) and np.array_equal(xb, e10b)
    v5.close()
    v10.close()

    # 4. 与整理并发地狂存快照: 保存成功的快照一个都不许失效
    # 以 read_version 的真实物化结果建立全版本状态表 (覆盖当前所有版本)
    head_now = w.version
    states = {}
    for vv in range(0, head_now + 1):
        ga, gb = core.read_version(ws, vv, 0, N)
        states[vv] = (ga.copy(), gb.copy())
    next_ver = head_now + 1
    stop = threading.Event()
    saved = []
    lock = threading.Lock()

    def saver():
        rng = np.random.default_rng(1)
        while not stop.is_set():
            ver = int(rng.integers(0, w.version + 1))
            try:
                sid = core.save_snapshot(ws, ver)
            except core.WorkspaceError:
                continue  # 该版本已被上一轮整理回收, 属于预期拒绝
            with lock:
                saved.append((sid, ver))

    threads = [threading.Thread(target=saver) for _ in range(3)]
    for t in threads:
        t.start()
    for _ in range(8):
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=40)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=40)
        nv = w.correct(0, 40, ca, cb)
        assert nv == next_ver
        ga, gb = core.read_version(ws, nv, 0, N)  # 以真实物化结果为准
        states[nv] = (ga.copy(), gb.copy())
        next_ver += 1
        w.compact()
    stop.set()
    for t in threads:
        t.join()
    assert saved, "并发期间至少应成功保存一些快照"

    # 全部已保存快照都必须仍可重开且全量内容匹配
    for sid, ver in saved:
        want_a, want_b = states[ver]
        vv = core.open_view(ws, snapshot=sid)
        xa, xb = vv.read(0, N)
        assert np.array_equal(xa, want_a) and np.array_equal(xb, want_b), (sid, ver)
        vv.close()

    # 5. 视图先钉住旧版本, 之后无论怎么整理, 都能据该视图补存快照
    pinned = core.open_view(ws, snapshot=sid5)  # v5
    for _ in range(3):
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=20)
        cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=20)
        w.correct(1400, 1420, ca, cb) if 1420 <= N else w.correct(0, 20, ca, cb)
        w.compact()
    sid5b = pinned.save_snapshot()
    vv = core.open_view(ws, snapshot=sid5b)
    xa, xb = vv.read(0, N)
    assert np.array_equal(xa, e5a) and np.array_equal(xb, e5b)
    vv.close()
    pinned.close()

    # 5. 写进程重启后快照仍有效
    w.close()
    with core.Writer(ws) as w2:
        assert w2.version >= 13
    v5 = core.open_view(ws, snapshot=sid5)
    xa, xb = v5.read(0, N)
    assert np.array_equal(xa, e5a) and np.array_equal(xb, e5b)
    v5.close()

    rev.stop()
    print("snapshot: OK; 并发保存快照数 =", len(saved))


if __name__ == "__main__":
    main()


def test_reviewer_snapshots():
    main()
