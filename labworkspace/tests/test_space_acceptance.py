"""空间验收测试 (题面规模)。

* 两列各 2,097,152 行;
* 连续 48 次更正覆盖同一个 131,072 行区间, 全部近不可压缩 int32;
* 保留初始版本与第 8 次更正后的快照;
* 整理期间再确认一笔覆盖该区间的更正;
* 整理返回时: 两个旧视图仍打开并可复读, 最新版本含整理期间的更正,
  工作目录内全部文件逻辑大小之和 <= 24 MiB;
* 此后只凭工作目录重开, 仍能读出三个版本各自对应的结果。
"""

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

ROWS = 2_097_152
BLOCK = 131_072
N_CORR = 48
LIMIT = 24 * 1024 * 1024
SEED = 0xB0BAFE77


def draw_pair(rng):
    a = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=BLOCK)
    b = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=BLOCK)
    return a, b


def expected_at(version, init_a, init_b, seq):
    """按确定性 RNG 序列重算某版本的全量两列 (仅区间内变化)。"""
    a, b = init_a.copy(), init_b.copy()
    if version > 0:
        ca, cb = seq[version - 1]
        a[0:BLOCK] = ca
        b[0:BLOCK] = cb
    return a, b


def main():
    tmp = tempfile.mkdtemp(prefix="labws_accept_")
    ws = os.path.join(tmp, "ws")
    src = os.path.join(tmp, "source.h5")

    rng = np.random.default_rng(SEED)
    init_a = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=ROWS)
    init_b = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=ROWS)
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=init_a)
        f.create_dataset("calibration", data=init_b)
    size_src = os.path.getsize(src)

    # 导入, 随后移走源文件
    core.create_workspace(src, ws, "reading", "calibration")
    os.unlink(src)
    assert not os.path.exists(src)

    w = core.Writer(ws)
    assert w.version == 0
    snap_init = w.save_snapshot()          # 固定 v0
    seq = []
    for i in range(1, N_CORR + 1):
        ca, cb = draw_pair(rng)
        seq.append((ca, cb))
        v = w.correct(0, BLOCK, ca, cb)
        assert v == i
        if i == 8:
            snap_8 = w.save_snapshot()     # 固定 v8
    assert w.version == N_CORR

    # 复核进程各自打开视图并持有
    rev_init = Proc()
    rev_init.send({"cmd": "view_open", "workdir": ws, "snapshot": snap_init})
    rev_8 = Proc()
    rev_8.send({"cmd": "view_open", "workdir": ws, "snapshot": snap_8})

    # 整理期间确认第 49 笔更正 (同一区间)
    extra_a, extra_b = draw_pair(rng)
    fired = threading.Event()
    done = threading.Event()
    info = {}

    def hook():
        fired.set()
        done.wait(timeout=60)

    def during():
        fired.wait(timeout=10)
        info["v"] = w.correct(0, BLOCK, extra_a, extra_b)
        done.set()

    core._hooks["compact_phase1_done"] = hook
    t = threading.Thread(target=during)
    t.start()
    w.compact()
    t.join(timeout=60)
    core._hooks.clear()
    assert done.is_set() and info["v"] == N_CORR + 1

    # ---- 整理返回时的验收条件 ------------------------------------------ #
    # 1) 两个旧视图仍打开并可复读
    out = os.path.join(tmp, "v_init")
    rev_init.send({"cmd": "view_read", "lo": 0, "hi": ROWS, "out": out})
    xa, xb = read_out(out)
    assert np.array_equal(xa, init_a) and np.array_equal(xb, init_b)

    out = os.path.join(tmp, "v_8")
    rev_8.send({"cmd": "view_read", "lo": 0, "hi": ROWS, "out": out})
    xa, xb = read_out(out)
    e8a, e8b = expected_at(8, init_a, init_b, seq)
    assert np.array_equal(xa, e8a) and np.array_equal(xb, e8b)

    # 2) 最新版本包含整理期间确认的更正 (两列同时)
    cur = core.open_view(ws)
    assert cur.version == N_CORR + 1
    ga, gb = cur.read(0, ROWS)
    assert np.array_equal(ga[0:BLOCK], extra_a)
    assert np.array_equal(gb[0:BLOCK], extra_b)
    assert np.array_equal(ga[BLOCK:], init_a[BLOCK:])
    assert np.array_equal(gb[BLOCK:], init_b[BLOCK:])
    cur.close()

    # 3) 逻辑大小上限
    total = core.workspace_size(ws)
    print("workspace logical size: %.2f MiB (limit 24 MiB; source was %.2f MiB)"
          % (total / 1048576, size_src / 1048576))
    assert total <= LIMIT, "%.2f MiB 超过 24 MiB" % (total / 1048576)

    # 4) 只凭工作目录重开 (全新进程), 读出三个版本
    w.close()
    rev_init.stop()
    rev_8.stop()

    opener = Proc()
    opener.send({"cmd": "writer_open", "workdir": ws})
    assert opener.send({"cmd": "version"})["version"] == N_CORR + 1

    checks = [
        (snap_init, 0, init_a, init_b),
        (snap_8, 8, e8a, e8b),
    ]
    for sid, ver, want_a, want_b in checks:
        rv = Proc()
        rv.send({"cmd": "view_open", "workdir": ws, "snapshot": sid})
        o = os.path.join(tmp, "reopen_%d" % ver)
        rv.send({"cmd": "view_read", "lo": 0, "hi": ROWS, "out": o})
        xa, xb = read_out(o)
        assert np.array_equal(xa, want_a) and np.array_equal(xb, want_b)
        # 再抽读两个任意区间
        o2 = os.path.join(tmp, "reopen_%d_part" % ver)
        rv.send({"cmd": "view_read", "lo": BLOCK - 3, "hi": BLOCK + 3, "out": o2})
        xa, xb = read_out(o2)
        assert np.array_equal(xa, want_a[BLOCK - 3:BLOCK + 3])
        assert np.array_equal(xb, want_b[BLOCK - 3:BLOCK + 3])
        rv.stop()

    # 最新版本 (无快照, 打开当前视图)
    rv = Proc()
    rv.send({"cmd": "view_open", "workdir": ws})
    o = os.path.join(tmp, "reopen_head")
    rv.send({"cmd": "view_read", "lo": 0, "hi": ROWS, "out": o})
    xa, xb = read_out(o)
    assert np.array_equal(xa[0:BLOCK], extra_a) and np.array_equal(xb[0:BLOCK], extra_b)
    assert np.array_equal(xa[BLOCK:], init_a[BLOCK:])
    rv.stop()

    # 恢复后能继续更正与整理
    ca2 = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    cb2 = rng.integers(-(2**31), 2**31 - 1, dtype=np.int32, size=10)
    ca2.tofile(os.path.join(tmp, "c2.a.bin"))
    cb2.tofile(os.path.join(tmp, "c2.b.bin"))
    v = opener.send({
        "cmd": "correct", "lo": ROWS - 10, "hi": ROWS,
        "a_file": os.path.join(tmp, "c2.a.bin"),
        "b_file": os.path.join(tmp, "c2.b.bin"),
    })["version"]
    assert v == N_CORR + 2
    opener.send({"cmd": "compact"})
    total2 = opener.send({"cmd": "size"})["size"]
    assert total2 <= LIMIT
    opener.stop()

    print("space acceptance: OK")


if __name__ == "__main__":
    main()


def test_space_acceptance():
    main()
