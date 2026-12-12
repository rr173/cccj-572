"""分支/会审的多进程与崩溃恢复验收 (经 labws.worker JSON 协议驱动)。

覆盖:

* 一个写进程 (worker) 管理分支/会审, 另一个复核进程不持写锁即可持有
  分支固定版本视图并读取;
* 经 worker 完成 建分支 -> 分次更正 -> 出单 -> 裁决 -> 确认 全链路;
* 合并各故障点 os._exit(42) 后重开: 提交前崩溃主线无半单、单不结案,
  同单号再确认成功; 提交后/结案后崩溃, 同单号再确认幂等返回原合并版本,
  不写第二版、不覆盖崩溃后采集员的后续更正。
"""

import os
import sys
import tempfile

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labws import core  # noqa: E402
from _proc import Proc, read_out, write_arrays  # noqa: E402

N = 256


def build_workspace(tmp: str):
    os.makedirs(tmp, exist_ok=True)
    a0 = np.arange(N, dtype=np.int32)
    b0 = (np.arange(N, dtype=np.int32) * 2).astype(np.int32)
    src = os.path.join(tmp, "src.h5")
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    ws = os.path.join(tmp, "ws")
    core.create_workspace(src, ws, "reading", "calibration")
    return ws, a0, b0


def setup_resolved_order(tmp: str, tag: str):
    """用正常写进程搭好“v0 快照 -> 主线 v1 -> 分支 -> 已裁决单”。

    返回 dict(ws, rid, bid, setup Proc (已退出), 期望数组)。
    """
    ws, a0, b0 = build_workspace(os.path.join(tmp, tag))
    w = Proc()
    w.send({"cmd": "writer_open", "workdir": ws})
    sid0 = w.send({"cmd": "snapshot"})["sid"]  # 共同版本 C = v0

    ma = np.arange(100, 110, dtype=np.int32)    # 主线 v1: [0,10)
    mb = np.arange(200, 210, dtype=np.int32)
    pa, pb = write_arrays(tmp, "%s_main" % tag, ma, mb)
    assert w.send({"cmd": "correct", "lo": 0, "hi": 10,
                   "a_file": pa, "b_file": pb})["version"] == 1

    bc = w.send({"cmd": "branch_create", "snapshot": sid0})
    bid = bc["branch_id"]
    assert bc["base_version"] == 0 and bc["version"] == 0

    ba = np.arange(300, 310, dtype=np.int32)    # 分支值, 三向不同
    bb = np.arange(400, 410, dtype=np.int32)
    pba, pbb = write_arrays(tmp, "%s_branch" % tag, ba, bb)
    rv = w.send({"cmd": "branch_correct", "branch_id": bid, "lo": 0, "hi": 10,
                 "a_file": pba, "b_file": pbb})
    assert rv["version"] == 1

    sub = w.send({"cmd": "review_submit", "branch_id": bid})
    rid = sub["rid"]
    order = sub["order"]
    assert order["main_version"] == 1 and order["common_version"] == 0
    assert [it["row"] for it in order["items"]] == list(range(10))
    assert all(it["kind"] == "conflict" for it in order["items"])

    res = w.send({"cmd": "review_resolve", "rid": rid,
                  "decisions": {str(r): "branch" for r in range(10)}})
    assert res["ok"]
    assert all(res["order"]["decisions"].get(str(r)) == "branch" for r in range(10))
    w.stop()  # 正常退出并释放写锁
    return {"ws": ws, "rid": rid, "bid": bid, "a0": a0, "b0": b0,
            "main_a": ma, "main_b": mb, "br_a": ba, "br_b": bb}


def run_worker_happy_and_reader_proc(tmp):
    ws, a0, b0 = build_workspace(os.path.join(tmp, "happy_mp"))
    w = Proc()
    w.send({"cmd": "writer_open", "workdir": ws})
    sid = w.send({"cmd": "snapshot"})["sid"]
    ma = np.full(12, 1000, np.int32)
    mb = np.full(12, 2000, np.int32)
    pa, pb = write_arrays(tmp, "h_main", ma, mb)
    w.send({"cmd": "correct", "lo": 20, "hi": 32, "a_file": pa, "b_file": pb})

    bc = w.send({"cmd": "create_branch", "snapshot": sid, "name": "mp分支"})
    bid = bc["branch_id"]
    ba = np.full(12, -11, np.int32)
    bb = np.full(12, -22, np.int32)
    pba, pbb = write_arrays(tmp, "h_br", ba, bb)
    w.send({"cmd": "branch_correct", "lo": 20, "hi": 32,
            "a_file": pba, "b_file": pbb})
    # 别名命令也应可用
    sub = w.send({"cmd": "submit_review", "branch_id": bid})
    rid = sub["rid"]
    w.send({"cmd": "resolve_review", "rid": rid,
            "decisions": {str(r): "branch" for r in range(20, 32)}})
    conf = w.send({"cmd": "confirm_review", "rid": rid})
    assert conf["version"] == 2, conf

    # 独立复核进程: 不开写者, 直接持有分支 head 视图与共同版本视图
    reader = Proc()
    r1 = reader.send({"cmd": "branch_view_open", "workdir": ws,
                       "branch_id": bid})
    assert r1["version"] == 1
    out = os.path.join(tmp, "bview_head")
    reader.send({"cmd": "branch_view_read", "lo": 20, "hi": 32, "out": out})
    ra, rb = read_out(out)
    assert np.array_equal(ra, ba) and np.array_equal(rb, bb)
    reader.send({"cmd": "branch_view_close"})

    reader.send({"cmd": "branch_view_open", "workdir": ws,
                 "branch_id": bid, "version": 0})
    out0 = os.path.join(tmp, "bview_common")
    reader.send({"cmd": "branch_view_read", "lo": 20, "hi": 32, "out": out0})
    ca, cb = read_out(out0)
    # 共同版本是 v0 快照 (主线更正发生在快照之后), 故为 base
    assert np.array_equal(ca, a0[20:32]) and np.array_equal(cb, b0[20:32])
    reader.stop()

    # 主线新视图读到合并结果
    mv = Proc()
    mv.send({"cmd": "view_open", "workdir": ws})
    outm = os.path.join(tmp, "main_after")
    mv.send({"cmd": "view_read", "lo": 0, "hi": N, "out": outm})
    ga, gb = read_out(outm)
    ea, eb = a0.copy(), b0.copy()
    ea[20:32] = ba
    eb[20:32] = bb
    assert np.array_equal(ga, ea) and np.array_equal(gb, eb)
    mv.stop()

    # 会审单可经独立进程只读取回
    arch = Proc()
    got = arch.send({"cmd": "review_get", "workdir": ws, "rid": rid})
    assert got["order"]["status"] == "confirmed"
    assert got["order"]["merged_version"] == 2
    arch.stop()
    w.stop()
    print("multiproc branch happy: OK; ws =", ws)


def _crash_confirm_case(tmp, point, post_commit, later_correction=False,
                        compact_before_reconfirm=False):
    ctx = setup_resolved_order(tmp, "crash_%s" % point.replace("_", ""))
    ws, rid = ctx["ws"], ctx["rid"]

    fw = Proc(env={"LABWS_FAULT": point})
    fw.send({"cmd": "writer_open", "workdir": ws, "blocking": False})
    try:
        fw.send({"cmd": "review_confirm", "rid": rid})
        raise AssertionError("故障点 %s 应使写进程退出" % point)
    except RuntimeError:
        rc = fw.wait_dead(timeout=30)
        assert rc == 42, "故障点 %s 退出码=%s" % (point, rc)

    rw = Proc()
    rw.send({"cmd": "writer_open", "workdir": ws})
    head_after_crash = rw.send({"cmd": "version"})["version"]

    got = rw.send({"cmd": "review_get", "rid": rid})["order"]
    if post_commit:
        assert head_after_crash == 2, (point, head_after_crash)
        assert got["status"] in ("merging", "confirmed"), got["status"]
    else:
        # 提交前崩溃: 主线停在 v1, 没有半单; 单仍未结案
        assert head_after_crash == 1, (point, head_after_crash)
        assert got["status"] in ("open", "merging"), got["status"]
        # 崩溃残留的孤儿合并分段/tmp 已被恢复回收
        assert not os.path.exists(os.path.join(ws, "deltas", "delta_00000002.h5")), point
        assert os.listdir(os.path.join(ws, "tmp")) == [], point

    if post_commit and later_correction:
        # 崩溃后采集员继续更正单外区间 -> v3
        la = np.arange(900, 910, dtype=np.int32)
        lb = np.arange(1900, 1910, dtype=np.int32)
        pa, pb = write_arrays(tmp, "%s_late" % point, la, lb)
        vlate = rw.send({"cmd": "correct", "lo": 100, "hi": 110,
                         "a_file": pa, "b_file": pb})["version"]
        assert vlate == 3

    if compact_before_reconfirm:
        # 整理会重写清单; 会审合并的 review 溯源标记必须保留, 同单仍可对账
        rw.send({"cmd": "compact"})
        man = core._read_manifest(ws)
        assert any(e.get("review") == rid for e in man["plan"]), \
            "整理后清单必须保留会审单溯源标记"

    # 同一单号再确认
    resp = rw.send_raw({"cmd": "review_confirm", "rid": rid})
    assert resp.get("ok"), resp
    v = resp["version"]
    assert v == 2, (point, v)  # 始终是最初分配的合并版本
    assert rw.send({"cmd": "version"})["version"] == (3 if later_correction else 2)

    # 再确认一次仍然幂等
    resp2 = rw.send_raw({"cmd": "review_confirm", "rid": rid})
    assert resp2.get("ok") and resp2["version"] == 2

    # 数据核对: 冲突行全部采用分支值
    rv = Proc()
    rv.send({"cmd": "view_open", "workdir": ws})
    out = os.path.join(tmp, "crash_read_%s" % point)
    rv.send({"cmd": "view_read", "lo": 0, "hi": 110, "out": out})
    ra, rb = read_out(out)
    assert np.array_equal(ra[0:10], ctx["br_a"]), point
    assert np.array_equal(rb[0:10], ctx["br_b"]), point
    if later_correction:
        assert np.array_equal(ra[100:110], np.arange(900, 910, dtype=np.int32))
    rv.stop()
    rw.stop()
    print("crash confirm %-22s post=%s later=%s: OK" % (point, post_commit, later_correction))


def run_crash_merge_points(tmp):
    # 提交前各故障点: 重开后重新完成合并
    for point in ("review_wal", "seg_midwrite", "merge_renamed",
                  "merge_manifest_before"):
        _crash_confirm_case(os.path.join(tmp, point), point, post_commit=False)
    # 清单已提交、会审单未结案: 幂等补结案 (中间再整理一次)
    _crash_confirm_case(os.path.join(tmp, "merge_committed"),
                         "merge_committed", post_commit=True,
                         later_correction=True,
                         compact_before_reconfirm=True)
    # 会审单已结案后的退出: 再确认直接返回原版本
    _crash_confirm_case(os.path.join(tmp, "merge_order_finalized"),
                         "merge_order_finalized", post_commit=True)


def main():
    tmp = tempfile.mkdtemp(prefix="labws_branch_mp_")
    run_worker_happy_and_reader_proc(os.path.join(tmp, "happy"))
    run_crash_merge_points(os.path.join(tmp, "crash"))
    print("branch multiproc/crash: ALL OK; root =", tmp)


if __name__ == "__main__":
    main()


def test_branch_multiproc_crash():
    main()
