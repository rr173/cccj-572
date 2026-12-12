"""崩溃恢复测试: 更正/整理各阶段的进程退出与重启。"""

import os
import sys
import tempfile

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc, read_out, write_arrays  # noqa: E402

N = 1000
RNG = np.random.default_rng(99)


def build(tmp):
    ws = os.path.join(tmp, "ws")
    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=N)
    src = os.path.join(tmp, "src.h5")
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    core.create_workspace(src, ws, "reading", "calibration")
    return ws, a0, b0


def crash_during_correct(tmp, fault_point, expect_visible):
    """在 correct 的指定故障点崩溃, 重启后核对可见性。"""
    ws, a0, b0 = build(tmp)
    seed = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=100)
    pa0, pb0 = write_arrays(tmp, "seed", seed, seed + 1)
    w = Proc()
    w.send({"cmd": "writer_open", "workdir": ws})
    w.send({"cmd": "correct", "lo": 0, "hi": 100, "a_file": pa0, "b_file": pb0})

    ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=50)
    cb = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=50)
    pa, pb = write_arrays(tmp, "fault", ca, cb)
    # 原写者先正常释放写锁, 再由故障写者接管
    w.send({"cmd": "writer_close"})
    fw = Proc(env={"LABWS_FAULT": fault_point})
    fw.send({"cmd": "writer_open", "workdir": ws, "blocking": False})
    try:
        fw.send({"cmd": "correct", "lo": 200, "hi": 250, "a_file": pa, "b_file": pb})
        raise AssertionError("%s 处应崩溃" % fault_point)
    except RuntimeError:
        rc = fw.wait_dead()
        assert rc == 42, "退出码 %s" % rc

    # 重启 (不带故障注入)
    w2 = Proc()
    w2.send({"cmd": "writer_open", "workdir": ws})
    head = w2.send({"cmd": "version"})["version"]
    if expect_visible:
        assert head == 2, "完整提交的更正应保留"
    else:
        assert head == 1, "未完整提交的更正不可见, 实际 head=%d" % head
        # tmp 与孤儿数据文件已回收
        assert os.listdir(os.path.join(ws, "tmp")) == []
        # 版本号可被复用, 后续更正继续递增
        v = w2.send(
            {"cmd": "correct", "lo": 200, "hi": 250, "a_file": pa, "b_file": pb}
        )["version"]
        assert v == 2

    # 数据核对
    out = os.path.join(tmp, "chk_%s" % fault_point)
    rv = Proc()
    rv.send({"cmd": "view_open", "workdir": ws})
    rv.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    ra, rb = read_out(out)
    ea, eb = a0.copy(), b0.copy()
    ea[0:100] = seed
    eb[0:100] = seed + 1
    # 无论故障点在提交前还是提交后, 最终 [200,250) 都应是 ca/cb:
    # 提交后崩溃 -> 更正已可见; 提交前崩溃 -> 上面重启后用相同值重新更正。
    ea[200:250] = ca
    eb[200:250] = cb
    assert np.array_equal(ra, ea) and np.array_equal(rb, eb), "两列必须同时可见"
    rv.stop()
    w2.stop()
    w.stop()


def crash_during_compact(tmp, fault_point):
    ws, a0, b0 = build(tmp)
    # 建立若干版本 + 快照 + 长开视图
    w = Proc()
    w.send({"cmd": "writer_open", "workdir": ws})
    sid0 = w.send({"cmd": "snapshot"})["sid"]
    blocks = []
    for k in range(6):
        ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=80)
        cb = ca + np.int32(7)
        pa, pb = write_arrays(tmp, "b%d" % k, ca, cb)
        lo = 50 * k
        w.send({"cmd": "correct", "lo": lo, "hi": lo + 80,
                "a_file": pa, "b_file": pb})
        blocks.append((lo, lo + 80, ca, cb))
    sid6 = w.send({"cmd": "snapshot"})["sid"]

    reader = Proc()
    reader.send({"cmd": "view_open", "workdir": ws, "snapshot": sid6})  # 长开视图 v6

    # 原写者释放锁, 由故障写者接管并在整理的指定阶段崩溃
    w.send({"cmd": "writer_close"})
    cw = Proc(env={"LABWS_FAULT": fault_point})
    cw.send({"cmd": "writer_open", "workdir": ws, "blocking": False})
    try:
        cw.send({"cmd": "compact"})
        raise AssertionError("%s 处应崩溃" % fault_point)
    except RuntimeError:
        assert cw.wait_dead() == 42

    # 重启: 已确认更正与快照仍可读
    w2 = Proc()
    w2.send({"cmd": "writer_open", "workdir": ws})
    assert w2.send({"cmd": "version"})["version"] == 6

    # 崩溃前就打开的视图仍可复读
    out = os.path.join(tmp, "live_%s" % fault_point)
    reader.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out})
    ra, rb = read_out(out)
    ea, eb = a0.copy(), b0.copy()
    for lo, hi, ca, cb in blocks:
        ea[lo:hi] = ca
        eb[lo:hi] = cb
    assert np.array_equal(ra, ea) and np.array_equal(rb, eb)

    # 两个快照都能重开
    for sid, ref in ((sid0, a0), (sid6, ea)):
        rv = Proc()
        rv.send({"cmd": "view_open", "workdir": ws, "snapshot": sid})
        o = os.path.join(tmp, "snap_%s_%s" % (sid[:8], fault_point))
        rv.send({"cmd": "view_read", "lo": 0, "hi": N, "out": o})
        xa, _ = read_out(o)
        assert np.array_equal(xa, ref)
        rv.stop()

    # 恢复后能继续更正和整理
    ca = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    cb = ca + np.int32(3)
    pa, pb = write_arrays(tmp, "recover", ca, cb)
    v = w2.send({"cmd": "correct", "lo": 900, "hi": 910,
                 "a_file": pa, "b_file": pb})["version"]
    assert v == 7
    w2.send({"cmd": "compact"})
    # 整理后长开视图、快照依旧正确
    reader.send({"cmd": "view_read", "lo": 0, "hi": N, "out": out + "2"})
    ra, rb = read_out(out + "2")
    assert np.array_equal(ra, ea) and np.array_equal(rb, eb)
    rv = Proc()
    rv.send({"cmd": "view_open", "workdir": ws, "snapshot": sid0})
    o = os.path.join(tmp, "snap_post_%s" % fault_point)
    rv.send({"cmd": "view_read", "lo": 0, "hi": N, "out": o})
    xa, _ = read_out(o)
    assert np.array_equal(xa, a0)
    rv.stop()

    reader.stop()
    w2.stop()
    w.stop()


def main():
    # 1. 更正各阶段崩溃
    crash_during_correct(tempfile.mkdtemp(prefix="labws_crash_mw_"),
                         "seg_midwrite", expect_visible=False)
    crash_during_correct(tempfile.mkdtemp(prefix="labws_crash_dr_"),
                         "delta_renamed", expect_visible=False)
    crash_during_correct(tempfile.mkdtemp(prefix="labws_crash_mt_"),
                         "manifest_tmp", expect_visible=False)
    crash_during_correct(tempfile.mkdtemp(prefix="labws_crash_ac_"),
                         "after_commit", expect_visible=True)

    # 2. 整理各阶段崩溃
    crash_during_compact(tempfile.mkdtemp(prefix="labws_crash_p1_"),
                         "compact_phase1")
    crash_during_compact(tempfile.mkdtemp(prefix="labws_crash_pc_"),
                         "compact_committed")

    # 3. SIGKILL: 内核自动释放 flock, 新写者可接管
    tmp = tempfile.mkdtemp(prefix="labws_crash_kill_")
    ws, _, _ = build(tmp)
    w = Proc()
    w.send({"cmd": "writer_open", "workdir": ws})
    w.crash()  # SIGKILL, 无任何清理
    w2 = Proc()
    w2.send({"cmd": "writer_open", "workdir": ws})  # 不应阻塞
    assert w2.send({"cmd": "version"})["version"] == 0
    ca = np.ones(10, np.int32)
    pa, pb = write_arrays(tmp, "k", ca, ca)
    assert w2.send({"cmd": "correct", "lo": 0, "hi": 10,
                    "a_file": pa, "b_file": pb})["version"] == 1
    w2.stop()

    print("crash: OK")


if __name__ == "__main__":
    main()


def test_crash_recovery():
    main()
