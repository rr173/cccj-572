"""进程内语义测试: 原子更正、MVCC、快照、整理。"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labws import core  # noqa: E402

N = 4096
RNG = np.random.default_rng(20261212)


def make_source(path: str, n: int = N) -> None:
    import h5py

    a0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=n)
    b0 = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=n)
    with h5py.File(path, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    return a0, b0


def check_equal(x, y):
    assert np.array_equal(x, y), "数组不一致"


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="labws_unit_")
    src = os.path.join(tmp, "source.h5")
    ws = os.path.join(tmp, "ws")
    a0, b0 = make_source(src)

    core.create_workspace(src, ws, "reading", "calibration")
    # 导入后源文件即可移走
    os.unlink(src)
    assert not os.path.exists(src)

    w = core.Writer(ws)
    assert w.version == 0

    # 初始视图
    v0 = core.open_view(ws)
    assert v0.version == 0
    ra, rb = v0.read(0, N)
    check_equal(ra, a0)
    check_equal(rb, b0)
    # 分多次读取任意合法区间, 含空区间
    x1, y1 = v0.read(10, 100)
    check_equal(x1, a0[10:100])
    check_equal(y1, b0[10:100])
    x2, y2 = v0.read(N - 5, N)
    check_equal(x2, a0[N - 5:])
    check_equal(y2, b0[N - 5:])
    e1, e2 = v0.read(100, 100)
    assert e1.shape == (0,) and e2.shape == (0,)

    # 快照: 初始版本
    snap0 = w.save_snapshot()

    # 更正 1: [100, 500)
    c1a = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=400)
    c1b = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=400)
    v1 = w.correct(100, 500, c1a, c1b)
    assert v1 == 1 and w.version == 1

    # 旧视图仍读到打开时那一版
    check_equal(v0.read(100, 500)[0], a0[100:500])
    # 新当前视图看到更正
    cur = core.open_view(ws)
    assert cur.version == 1
    ga, gb = cur.read(0, N)
    exp_a, exp_b = a0.copy(), b0.copy()
    exp_a[100:500] = c1a
    exp_b[100:500] = c1b
    check_equal(ga, exp_a)
    check_equal(gb, exp_b)
    # 两列同时生效 (不会出现新 a 配旧 b)
    check_equal(cur.read(100, 500)[1], c1b)

    # 同一区间再更正, 旧版本继续可读
    c2a = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=400)
    c2b = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=400)
    v2 = w.correct(100, 500, c2a, c2b)
    assert v2 == 2
    check_equal(cur.read(100, 500)[0], c1a)  # v1 视图固定
    cur2 = core.open_view(ws)
    check_equal(cur2.read(100, 500)[0], c2a)
    check_equal(v0.read(0, N)[0], a0)

    # 不相交区间更正 + 部分重叠更正
    c3a = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    c3b = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    assert w.correct(0, 10, c3a, c3b) == 3
    c4a = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=40)
    c4b = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=40)
    assert w.correct(480, 520, c4a, c4b) == 4
    exp_a[0:10] = c3a
    exp_a[100:500] = c2a
    exp_a[480:520] = c4a
    exp_b[0:10] = c3b
    exp_b[100:500] = c2b
    exp_b[480:520] = c4b
    ga, gb = core.open_view(ws).read(0, N)
    check_equal(ga, exp_a)
    check_equal(gb, exp_b)

    # 非法用法
    for bad in (lambda: w.correct(-1, 10, np.zeros(11, np.int32), np.zeros(11, np.int32)),
                lambda: w.correct(0, N + 1, np.zeros(1, np.int32), np.zeros(1, np.int32)),
                lambda: w.correct(0, 5, np.zeros(4, np.int32), np.zeros(4, np.int32)),
                lambda: w.correct(5, 5, np.zeros(0, np.int32), np.zeros(0, np.int32))):
        try:
            bad()
        except core.WorkspaceError:
            pass
        else:
            raise AssertionError("应拒绝非法更正")
    try:
        v0.read(0, N + 1)
    except core.WorkspaceError:
        pass
    else:
        raise AssertionError("应拒绝非法读取区间")

    # 快照保存/重开/释放
    snap1 = w.save_snapshot()  # head == 4
    sv = core.open_view(ws, snapshot=snap1)
    check_equal(sv.read(0, N)[0], exp_a)
    w.release_snapshot(snap1)
    try:
        core.open_view(ws, snapshot=snap1)
    except (FileNotFoundError, core.WorkspaceError):
        pass
    else:
        raise AssertionError("释放后不应再重开")
    sv.close()

    # 整理: 保留初始快照 + 两个仍打开的旧视图 (v0=0, cur=v1) + head
    w.compact()
    assert w.version == 4
    # 旧视图在整理后仍可复读
    check_equal(v0.read(0, N)[0], a0)
    check_equal(v0.read(100, 500)[0], a0[100:500])
    check_equal(cur.read(100, 500)[0], c1a)
    check_equal(cur2.read(100, 500)[0], c2a)
    check_equal(core.open_view(ws).read(0, N)[0], exp_a)
    # 快照重开
    snap0v = core.open_view(ws, snapshot=snap0)
    check_equal(snap0v.read(0, N)[0], a0)
    snap0v.close()

    # 整理后仍能继续更正, 版本号继续递增
    c5a = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=20)
    c5b = RNG.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=20)
    assert w.correct(2000, 2020, c5a, c5b) == 5
    v5 = core.open_view(ws)
    exp_a[2000:2020] = c5a
    exp_b[2000:2020] = c5b
    check_equal(v5.read(0, N)[0], exp_a)
    # 再次整理 (此时只剩 head + 初始快照; 旧视图仍开着 -> v1/v2 也保留)
    w.compact()
    check_equal(v0.read(0, N)[0], a0)
    check_equal(cur.read(100, 500)[0], c1a)
    check_equal(cur2.read(100, 500)[0], c2a)
    check_equal(v5.read(0, N)[0], exp_a)

    # 关闭视图后再整理, 未被快照引用的版本被回收
    cur.close()
    cur2.close()
    v5.close()
    w.compact()
    check_equal(v0.read(0, N)[0], a0)  # v0 视图仍开
    check_equal(core.open_view(ws).read(0, N)[0], exp_a)
    check_equal(core.open_view(ws, snapshot=snap0).read(0, N)[0], a0)

    v0.close()
    w.close()
    print("unit: OK; workdir =", ws)


if __name__ == "__main__":
    main()


def test_unit_semantics():
    main()
