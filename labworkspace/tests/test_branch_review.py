"""试改分支 + 会审合并的进程内语义验收。

覆盖题面全部关键条款:

* 从已保存快照建分支, 分次更正、打开固定分支版本视图, 试改不影响主线;
* 释放源快照 + 整理 + 重开工作区后分支仍可重开, 共同版本不变;
* 提交即封存最后一版; 三类行归类 (主线未变/两边同值/冲突) 与三对值;
* 冲突逐行裁决, 未裁决不能确认; 整单作为主线一个原子版本生效;
* 等待裁决期间主线可继续更正; 单内行变化 -> 整单失效并可重新出单;
  只改单外行 -> 原单可确认且保留那些更正;
* 同单号重复确认幂等返回原主线版本;
* 结案后凭单号取回冲突行/三对值/裁决/合并版本, 主线后续更正不改旧单;
* 整理并发期间确认合并、已打开视图持续可读;
* 多种裁决表示与模块级 API 别名。
"""

import os
import sys
import tempfile
import threading

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import labws  # noqa: E402
from labws import core  # noqa: E402
from labws import branch as br  # noqa: E402

N = 160


def make_base(tmp: str):
    os.makedirs(tmp, exist_ok=True)
    a0 = np.arange(N, dtype=np.int32)
    b0 = (np.arange(N, dtype=np.int32) * 2).astype(np.int32)
    src = os.path.join(tmp, "source.h5")
    with h5py.File(src, "w") as f:
        f.create_dataset("reading", data=a0)
        f.create_dataset("calibration", data=b0)
    ws = os.path.join(tmp, "ws")
    core.create_workspace(src, ws, "reading", "calibration")
    os.unlink(src)
    return ws, a0, b0


def block(start, va_start, vb_start, length):
    """行 [start, start+length) 的两列, 值随行递增。"""
    a = np.arange(va_start, va_start + length, dtype=np.int32)
    b = np.arange(vb_start, vb_start + length, dtype=np.int32)
    return a, b


def apply_block(exp_a, exp_b, lo, a, b):
    exp_a[lo:lo + a.shape[0]] = a
    exp_b[lo:lo + b.shape[0]] = b


# 规范场景的全部数据块 (见模块 docstring 的行布局)。
def canonical_history(w: core.Writer):
    """建立: v1 快照 -> 主线 v2/v3/v4; 分支三次试改。返回上下文。"""
    # v1: [10,30)
    m1a, m1b = block(10, 1010, 2010, 20)
    assert w.correct(10, 30, m1a, m1b) == 1
    sid = w.save_snapshot()  # 复核员据此建分支的已保存快照 (C = v1)

    # 采集员继续更正主线
    m2a, m2b = block(15, 3015, 4015, 10)   # v2: [15,25) 与分支 B1 同区间
    assert w.correct(15, 25, m2a, m2b) == 2
    m3a, m3b = block(60, 5060, 6060, 10)   # v3: [60,70) 单外
    assert w.correct(60, 70, m3a, m3b) == 3
    s4a, s4b = block(40, 7040, 8040, 10)   # v4: [40,50) 与分支 B2 同值
    assert w.correct(40, 50, s4a, s4b) == 4

    # 复核员从 v1 快照建分支并分次试改
    branch = w.create_branch(snapshot=sid, name="校准试改批次A")
    assert branch.base_version == 1
    assert branch.version == 0

    b1a, b1b = block(15, 9015, 9515, 10)   # [15,25) 三向不同 -> 冲突
    assert branch.correct(15, 25, b1a, b1b) == 1
    # 固定版本视图: 分支 v1 已能读到 B1
    bv1 = branch.open_view(1)
    ra, rb = bv1.read(15, 25)
    assert np.array_equal(ra, b1a) and np.array_equal(rb, b1b)
    bv1.close()

    b2a, b2b = s4a.copy(), s4b.copy()       # [40,50) 与主线 v4 两边同值
    assert branch.correct(40, 50, b2a, b2b) == 2
    b3a, b3b = block(100, 12000, 13000, 10)  # [100,110) 主线未动 -> 自动取分支
    assert branch.correct(100, 110, b3a, b3b) == 3
    assert branch.version == 3

    # 共同版本视图 (分支 v0) 固定在 C=v1
    cv0 = branch.open_view(0)
    ca, cb = cv0.read(10, 30)
    assert np.array_equal(ca, m1a) and np.array_equal(cb, m1b)
    cv0.close()

    return {
        "sid": sid, "branch": branch,
        "blocks": dict(m1=(10, m1a, m1b), m2=(15, m2a, m2b), m3=(60, m3a, m3b),
                       m4=(40, s4a, s4b), b1=(15, b1a, b1b), b2=(40, b2a, b2b),
                       b3=(100, b3a, b3b)),
    }


def conflict_decisions():
    # 行 15..24: 偶数行取分支, 奇数行取主线
    return {r: (br.SIDE_BRANCH if r % 2 == 0 else br.SIDE_MAIN) for r in range(15, 25)}


def expected_after_merge(a0, b0, ctx, extra_outside=None, decisions=None):
    """按规范场景 + 裁决计算确认后的主线全量两列。"""
    ea, eb = a0.copy(), b0.copy()
    blk = ctx["blocks"]
    apply_block(ea, eb, *blk["m1"][:1], blk["m1"][1], blk["m1"][2])
    apply_block(ea, eb, *blk["m2"][:1], blk["m2"][1], blk["m2"][2])
    apply_block(ea, eb, *blk["m3"][:1], blk["m3"][1], blk["m3"][2])
    apply_block(ea, eb, *blk["m4"][:1], blk["m4"][1], blk["m4"][2])
    if extra_outside is not None:
        lo, a, b = extra_outside
        apply_block(ea, eb, lo, a, b)
    dec = conflict_decisions() if decisions is None else decisions
    for r in range(15, 25):
        if dec[r] == br.SIDE_BRANCH:
            ea[r] = blk["b1"][1][r - 15]
            eb[r] = blk["b1"][2][r - 15]
        else:
            ea[r] = blk["m2"][1][r - 15]
            eb[r] = blk["m2"][2][r - 15]
    apply_block(ea, eb, 40, blk["b2"][1], blk["b2"][2])
    apply_block(ea, eb, 100, blk["b3"][1], blk["b3"][2])
    return ea, eb


def scenario_happy_merge_and_archive(tmp):
    ws, a0, b0 = make_base(tmp)
    w = core.Writer(ws)
    ctx = canonical_history(w)
    branch = ctx["branch"]
    sid = ctx["sid"]

    # 主线在分支试改期间不受任何影响: 当前 head 仍是 v4
    assert w.version == 4
    cur = core.open_view(ws)
    ga, gb = cur.read(0, N)
    ea4, eb4 = expected_after_merge(a0, b0, ctx, decisions={r: br.SIDE_MAIN for r in range(15, 25)})
    # v4 状态: 冲突行全是 m2; 分支块未合入; b2/b3 不在主线
    e4a, e4b = a0.copy(), b0.copy()
    for key in ("m1", "m2", "m3", "m4"):
        lo, aa, bb = ctx["blocks"][key]
        apply_block(e4a, e4b, lo, aa, bb)
    assert np.array_equal(ga, e4a) and np.array_equal(gb, e4b)
    cur.close()

    # 提交会审 -> 封存
    order = branch.submit_review()
    rid = order.id
    assert order.status == br.REVIEW_OPEN
    assert branch.sealed and branch.state == "sealed"
    assert order.main_version == 4 and order.common_version == 1 and order.branch_version == 3
    # 封存后不能再更正
    try:
        branch.correct(0, 5, np.zeros(5, np.int32), np.zeros(5, np.int32))
    except br.BranchSealed:
        pass
    else:
        raise AssertionError("封存分支应拒绝更正")

    kinds = {it["row"]: it["kind"] for it in order.items}
    conflict_rows = order.conflict_rows
    assert conflict_rows == list(range(15, 25)), conflict_rows
    assert all(kinds[r] == br.KIND_CONFLICT for r in range(15, 25))
    assert all(kinds[r] == br.KIND_SAME for r in range(40, 50))
    assert all(kinds[r] == br.KIND_AUTO_BRANCH for r in range(100, 110))
    assert len(order.items) == 30

    # 三对值内容核对 (以行 15 为例: C=v1 M1, M=v2 M2, B=B1)
    it15 = next(it for it in order.items if it["row"] == 15)
    assert it15.common == [1015, 2015]
    assert it15.main == [3015, 4015]
    assert it15.branch == [9015, 9515]
    # ReviewItem 同时支持属性与字典
    assert it15.common_pair == (1015, 2015)
    assert it15.main_pair == (3015, 4015) and it15.branch_pair == (9015, 9515)

    # 未全部裁决 -> 确认被拒, 且列出未裁决行
    order.resolve({15: "main", 16: "branch"})
    try:
        order.confirm()
    except br.ReviewIncomplete as exc:
        assert set(exc.undecided_rows) == set(range(17, 25))
    else:
        raise AssertionError("存在未裁决冲突时必须拒绝确认")
    # 拒绝后主线没有产生新版本
    assert w.version == 4

    # 会审员等待期间, 采集员继续更正【单外】行 [60,70) -> v5
    m5a, m5b = block(60, 5560, 6560, 10)
    assert w.correct(60, 70, m5a, m5b) == 5
    outside = (60, m5a, m5b)

    # 裁决全部冲突 (多种表示混用: 中文字符串 / 布尔 / 单行)
    decisions = conflict_decisions()
    order.resolve({str(r): ("主线" if d == "main" else "分支") for r, d in decisions.items()})
    assert order.undecided_rows == []

    # 确认前打开的主线固定视图停在 v4; 分支视图固定封存版
    main_pinned = core.open_view(ws)
    assert main_pinned.version == 5  # open_view 固定当前 head=5 (M5 已提交)
    # 用一个显式 v4 视图核对“出单时版本”也仍可读
    v4_view = core.View(ws, 4)
    pinned_branch = branch.open_view()
    assert pinned_branch.version == 3

    merged_v = order.confirm()
    assert merged_v == 6 and order.merged_version == 6 and w.version == 6
    # 合并只产生一个主线版本, 且清单条目带会审溯源
    man = core._read_manifest(ws)
    last = man["plan"][-1]
    assert last["version"] == 6 and last.get("review") == rid and last.get("kind") == "merge"

    # 合并结果正确, 且保留了等待期间的单外更正 M5
    exp_a, exp_b = expected_after_merge(a0, b0, ctx, extra_outside=outside, decisions=decisions)
    fresh = core.open_view(ws)
    assert fresh.version == 6
    ga, gb = fresh.read(0, N)
    assert np.array_equal(ga, exp_a), "合并读数不一致"
    assert np.array_equal(gb, exp_b), "合并校准编号不一致"
    fresh.close()

    # 确认前打开的固定视图分别读到各自版本, 看不到半单/新单
    pa, pb = main_pinned.read(0, N)
    e5a, e5b = a0.copy(), b0.copy()
    for key in ("m1", "m2", "m3", "m4"):
        lo, aa, bb = ctx["blocks"][key]
        apply_block(e5a, e5b, lo, aa, bb)
    apply_block(e5a, e5b, 60, m5a, m5b)
    assert np.array_equal(pa, e5a) and np.array_equal(pb, e5b)
    ba, bb2 = pinned_branch.read(0, N)
    eba, ebb = a0.copy(), b0.copy()
    apply_block(eba, ebb, 10, ctx["blocks"]["m1"][1], ctx["blocks"]["m1"][2])  # C=v1
    apply_block(eba, ebb, 15, ctx["blocks"]["b1"][1], ctx["blocks"]["b1"][2])
    apply_block(eba, ebb, 40, ctx["blocks"]["b2"][1], ctx["blocks"]["b2"][2])
    apply_block(eba, ebb, 100, ctx["blocks"]["b3"][1], ctx["blocks"]["b3"][2])
    assert np.array_equal(ba, eba) and np.array_equal(bb2, ebb)
    main_pinned.close()
    v4_view.close()
    pinned_branch.close()

    # 同单号再确认 -> 幂等返回原版本, 不再写版
    assert order.confirm() == 6
    assert w.version == 6

    # ---- 结案后: 关闭分支句柄、释放会审前快照、整理、重开工作区 ---------- #
    branch.close()
    w.release_snapshot(sid)
    assert sid not in core.list_snapshots(ws)
    w.compact()
    w.compact()  # 反复整理也不影响归档与分支
    w.close()

    w2 = core.Writer(ws)
    # 凭单号取回完整归档
    arch = w2.get_review(rid)
    assert arch.status == br.REVIEW_CONFIRMED
    assert arch.merged_version == 6
    assert arch.common_version == 1 and arch.main_version == 4 and arch.branch_version == 3
    arch_conflicts = arch.conflicts
    assert [c.row for c in arch_conflicts] == list(range(15, 25))
    for c in arch_conflicts:
        assert len(c.common) == 2 and len(c.main) == 2 and len(c.branch) == 2
        assert c.decision in ("main", "branch")
    assert arch.decisions[str(15)] == "main"
    assert arch.decisions[str(16)] == "branch"
    # 归档 JSON 可直接序列化 (历史整理工具读取)
    d = arch.to_dict()
    assert d["id"] == rid and d["items"] and d["confirmed_at"]
    assert rid in [o.id for o in labws.list_reviews(ws)]
    assert ctx["branch"].id in labws.list_branches(ws)

    # 分支仍能重开: 共同版本视图 + 封存 head 视图内容不变
    b2 = labws.open_branch(ws, ctx["branch"].id)
    assert b2.sealed and b2.base_version == 1 and b2.version == 3
    cv = b2.open_view(0)
    ra, rb = cv.read(15, 25)
    assert np.array_equal(ra, ctx["blocks"]["m1"][1][5:15])  # C=v1 在 15..24
    assert np.array_equal(rb, ctx["blocks"]["m1"][2][5:15])
    cv.close()
    bv = b2.open_view()
    ra, rb = bv.read(15, 25)
    assert np.array_equal(ra, ctx["blocks"]["b1"][1])
    bv.close()
    b2.close()

    # 主线后来再次更正这些冲突行 -> 旧单归档的三对值/裁决/合并版本不得改变
    late_a, late_b = block(15, 44444, 55555, 10)
    assert w2.correct(15, 25, late_a, late_b) == 7
    arch2 = labws.get_review(ws, rid)
    it15b = next(it for it in arch2.items if it["row"] == 15)
    assert it15b.main == [3015, 4015]      # 出单时 M0=v4 的值, 不是后来的 v7
    assert it15b.common == [1015, 2015]
    assert it15b.branch == [9015, 9515]
    assert arch2.merged_version == 6 and arch2.decisions[str(15)] == "main"
    # 重开写进程后用同一单号再确认, 仍只返回原合并版本 6, 不覆盖 v7
    assert w2.get_review(rid).confirm() == 6
    assert w2.version == 7
    w2.close()
    print("scenario happy/archive: OK; ws =", ws)
    return ws, rid


def scenario_stale_and_reissue(tmp):
    ws, a0, b0 = make_base(tmp)
    w = core.Writer(ws)
    ctx = canonical_history(w)
    branch = ctx["branch"]
    order = branch.submit_review()
    rid = order.id
    order.resolve(conflict_decisions())
    assert order.undecided_rows == []

    # 裁决期间采集员更正了【会审涉及】的行 [15,25) -> v5
    chg_a, chg_b = block(15, 7777, 8888, 10)
    assert w.correct(15, 25, chg_a, chg_b) == 5

    # 确认必须整单失效
    try:
        order.confirm()
    except br.ReviewStale as exc:
        assert set(exc.changed_rows) == set(range(15, 25)), exc.changed_rows
    else:
        raise AssertionError("单内行变化后必须 ReviewStale")
    assert order.refresh().status == br.REVIEW_STALE
    assert w.version == 5  # 失败的确认没有写合并版本

    # 旧单永远不能再确认
    try:
        order.confirm()
    except br.ReviewStale:
        pass
    else:
        raise AssertionError("stale 单不应可确认")

    # 可就同一封存分支重新出单 (分支仍封存、版本不变)
    assert branch.sealed and branch.version == 3
    order2 = branch.submit_review()
    rid2 = order2.id
    assert rid2 != rid
    assert order2.status == br.REVIEW_OPEN
    assert order2.main_version == 5  # 新单对应新的主线版本
    # 新单中 [15,25) 的主线三对值已刷新为 v5
    it15 = next(it for it in order2.items if it["row"] == 15)
    assert it15.main == [7777, 8888]
    assert it15.common == [1015, 2015] and it15.branch == [9015, 9515]
    assert it15.kind == br.KIND_CONFLICT
    # 其余两类不变
    assert all(it.kind == br.KIND_SAME for it in order2.items if 40 <= it.row < 50)
    assert all(it.kind == br.KIND_AUTO_BRANCH for it in order2.items if 100 <= it.row < 110)

    # 新单全部取分支裁决 -> 确认生效为 v6
    order2.resolve({r: br.SIDE_BRANCH for r in range(15, 25)})
    v = order2.confirm()
    assert v == 6 and w.version == 6
    ga, gb = core.open_view(ws).read(0, N)
    ea, eb = a0.copy(), b0.copy()
    for key in ("m1", "m2", "m3", "m4"):
        lo, aa, bb = ctx["blocks"][key]
        apply_block(ea, eb, lo, aa, bb)
    apply_block(ea, eb, 15, chg_a, chg_b)       # v5
    apply_block(ea, eb, 15, ctx["blocks"]["b1"][1], ctx["blocks"]["b1"][2])  # 新单全取分支
    apply_block(ea, eb, 40, ctx["blocks"]["b2"][1], ctx["blocks"]["b2"][2])
    apply_block(ea, eb, 100, ctx["blocks"]["b3"][1], ctx["blocks"]["b3"][2])
    assert np.array_equal(ga, ea) and np.array_equal(gb, eb)

    # 旧 stale 单仍可凭单号取回, 且保留出单时的旧三对值
    old = labws.get_review(ws, rid)
    assert old.status == br.REVIEW_STALE
    assert next(it for it in old.items if it.row == 15).main == [3015, 4015]
    listed = {o.id for o in labws.list_reviews(ws, branch.id)}
    assert listed == {rid, rid2}, listed
    w.close()
    print("scenario stale/reissue: OK; ws =", ws)


def scenario_decision_forms_and_errors(tmp):
    ws, a0, b0 = make_base(tmp)
    # 模块级 API: 自持 Writer 的分支句柄 (从 v0 建分支; 主线未动 ->
    # 分支差异行全部归类为 auto_branch, 无冲突)。
    mb = labws.create_branch(ws, version=0, name="模块级分支")
    assert isinstance(mb, labws.Branch) and mb.base_version == 0
    ca = np.full(8, -7, np.int32)
    cb = np.full(8, -9, np.int32)
    mb.correct(0, 8, ca, cb)
    auto_order = mb.submit_review()
    assert len(auto_order.conflicts) == 0
    assert len(auto_order.items) == 8
    assert all(it.kind == br.KIND_AUTO_BRANCH for it in auto_order.items)
    # 模块级句柄 close 释放其自持写进程后, 同进程可再开 Writer
    mb.close()

    w = core.Writer(ws)
    sid0 = w.save_snapshot()  # 主线 v0 快照: 分支的共同版本
    # 主线先改 [0,8) -> v1 (出单时 M), 再从 v0 快照建分支并给第三组值 => 冲突
    ma = np.arange(100, 108, dtype=np.int32)
    mbb = np.arange(200, 208, dtype=np.int32)
    w.correct(0, 8, ma, mbb)  # v1
    b = w.create_branch(snapshot=sid0)  # C=v0=base
    assert b.base_version == 0
    ba = np.arange(300, 308, dtype=np.int32)
    bbv = np.arange(400, 408, dtype=np.int32)
    b.correct(0, 8, ba, bbv)
    o = b.submit_review()
    assert [c.row for c in o.conflicts] == list(range(8))
    # 三对值
    it0 = o.conflicts[0]
    assert it0.common == [0, 0] and it0.main == [100, 200] and it0.branch == [300, 400]
    # 多种裁决形式
    o.resolve([(0, "branch"), (1, "主线"), (2, True), (3, False),
               (4, 1), (5, 0), (6, "B"), (7, "M")])
    dec = o.decisions
    assert dec[0] == "branch" and dec[1] == "main" and dec[2] == "branch"
    assert dec[3] == "main" and dec[4] == "branch" and dec[5] == "main"
    assert dec[6] == "branch" and dec[7] == "main"
    # 单行形式
    o2 = b.submit_review()  # 重新出单 (分支已封存)
    o2.decide(0, "branch")
    assert o2.decisions[0] == "branch"
    # 对非冲突行裁决报错 (本单全部是冲突; 构造一个含 auto 行的单)
    # 非法标识
    for bad in ("br_nope", "rv_nope", "../etc", "snap_x"):
        try:
            labws.open_branch(ws, bad)
        except (br.BranchNotFound, core.WorkspaceError):
            pass
        else:
            raise AssertionError("非法分支标识应报错: %r" % bad)
    try:
        labws.get_review(ws, "rv_deadbeef")
    except br.BranchNotFound:
        pass
    else:
        raise AssertionError("不存在的单号应报错")
    # 从已释放快照建分支应报错
    sid2 = w.save_snapshot()
    w.release_snapshot(sid2)
    try:
        w.create_branch(snapshot=sid2)
    except br.BranchNotFound:
        pass
    else:
        raise AssertionError("释放后的快照不能建分支")
    # 分支视图版本越界
    try:
        b.open_view(99)
    except core.WorkspaceError:
        pass
    else:
        raise AssertionError("越界分支视图版本应报错")
    w.close()
    print("scenario decision forms/errors: OK; ws =", ws)


def scenario_release_snapshot_before_review(tmp):
    """建分支后立即释放源快照 + 整理, 分支仍凭自包含共同版本完成会审。"""
    ws, a0, b0 = make_base(tmp)
    w = core.Writer(ws)
    sid0 = w.save_snapshot()  # v0
    ma = np.arange(100, 112, dtype=np.int32)
    mb = np.arange(200, 212, dtype=np.int32)
    assert w.correct(0, 12, ma, mb) == 1

    b = w.create_branch(snapshot=sid0)
    bid = b.id
    w.release_snapshot(sid0)
    assert sid0 not in core.list_snapshots(ws)
    w.compact()  # 源快照已无; 分支自身钉住共同版本

    ba = np.arange(300, 312, dtype=np.int32)
    bb = np.arange(400, 412, dtype=np.int32)
    b.correct(0, 12, ba, bb)
    b.correct(50, 55, np.full(5, 777, np.int32), np.full(5, 888, np.int32))
    order = b.submit_review()
    rid = order.id
    # 共同版本仍精确是 v0 base
    it0 = next(it for it in order.items if it["row"] == 0)
    assert it0.common == [0, 0] and it0.main == [100, 200] and it0.branch == [300, 400]
    assert [c.row for c in order.conflicts] == list(range(12))
    order.resolve({r: br.SIDE_BRANCH for r in range(12)})
    v = order.confirm()
    assert v == 2
    w.close()

    # 全新写进程重开: 分支与单号都在
    w2 = core.Writer(ws)
    b2 = labws.Branch.open(ws, bid)
    cv = b2.open_view(0)
    ra, rb = cv.read(0, 12)
    assert np.array_equal(ra, a0[:12]) and np.array_equal(rb, b0[:12])
    cv.close()
    bv = b2.open_view()
    ra, rb = bv.read(0, 12)
    assert np.array_equal(ra, ba) and np.array_equal(rb, bb)
    ra2, rb2 = bv.read(50, 55)
    assert np.array_equal(ra2, np.full(5, 777, np.int32))
    bv.close()
    arch = w2.get_review(rid)
    assert arch.status == "confirmed" and arch.merged_version == 2
    assert len(arch.conflicts) == 12
    w2.close()
    print("scenario release-snapshot-before-review: OK; ws =", ws)


def scenario_confirm_with_inline_decisions(tmp):
    """确认时一次性携带全部裁决 (不能因重复获取会审锁而自死锁)。"""
    ws, a0, b0 = make_base(tmp)
    w = core.Writer(ws)
    sid0 = w.save_snapshot()  # C=v0
    w.correct(0, 6, np.arange(100, 106, dtype=np.int32),
              np.arange(200, 206, dtype=np.int32))  # M=v1
    b = w.create_branch(snapshot=sid0)
    b.correct(0, 6, np.arange(300, 306, dtype=np.int32),
              np.arange(400, 406, dtype=np.int32))  # B
    order = b.submit_review()
    assert len(order.conflicts) == 6
    # 不预先 resolve, 直接在 confirm 里给齐裁决 (混合形式)
    v = order.confirm({0: "branch", 1: "main", 2: "分支", 3: 0,
                       4: True, 5: False})
    assert int(v) == 2 and w.version == 2
    ga, gb = core.open_view(ws).read(0, 6)
    assert ga.tolist() == [300, 101, 302, 103, 304, 105]
    assert gb.tolist() == [400, 201, 402, 203, 404, 205]
    # 裁决已持久化, 归档可查
    arch = w.get_review(order.id)
    assert arch.status == "confirmed"
    assert arch.decisions[0] == "branch" and arch.decisions[1] == "main"
    w.close()
    print("scenario confirm-with-inline-decisions: OK; ws =", ws)


def scenario_compact_during_review(tmp):
    ws, a0, b0 = make_base(tmp)
    w = core.Writer(ws)
    ctx = canonical_history(w)
    branch = ctx["branch"]
    order = branch.submit_review()
    order.resolve(conflict_decisions())

    fired = threading.Event()
    done = threading.Event()
    outcome = {}

    def hook():
        fired.set()
        done.wait(timeout=60)

    def confirm_during_compact():
        fired.wait(timeout=10)
        try:
            outcome["v"] = order.confirm()
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = repr(exc)
        finally:
            done.set()

    # 一个长开的主线视图 (v4 之前? 此刻 head=4) 与分支视图, 整理期间持续可读
    reader_main = core.open_view(ws)
    reader_branch = branch.open_view()
    t = threading.Thread(target=confirm_during_compact)
    core._hooks["compact_phase1_done"] = hook
    t.start()
    w.compact()
    t.join(timeout=60)
    core._hooks.clear()
    assert done.is_set() and "error" not in outcome, outcome
    assert outcome["v"] == 5  # 主线 head=4 -> 合并版本 5
    assert w.version == 5

    # 整理 + 合并并发后数据正确
    ga, gb = core.open_view(ws).read(0, N)
    ea, eb = expected_after_merge(a0, b0, ctx)
    assert np.array_equal(ga, ea) and np.array_equal(gb, eb)
    # 已打开的固定视图仍读到各自版本
    rm, _ = reader_main.read(15, 25)
    e4 = ctx["blocks"]["m2"][1]  # 出单时 v4 在 15..24 = m2
    assert np.array_equal(rm, e4)
    rb, _ = reader_branch.read(15, 25)
    assert np.array_equal(rb, ctx["blocks"]["b1"][1])
    reader_main.close()
    reader_branch.close()

    # 整理后归档与分支重开正常
    w.compact()
    arch = w.get_review(order.id)
    assert arch.status == "confirmed" and arch.merged_version == 5
    assert [c.row for c in arch.conflicts] == list(range(15, 25))
    w.close()
    print("scenario compact-during-review: OK; ws =", ws)


def main():
    tmp = tempfile.mkdtemp(prefix="labws_branch_unit_")
    scenario_happy_merge_and_archive(os.path.join(tmp, "happy"))
    scenario_stale_and_reissue(os.path.join(tmp, "stale"))
    scenario_decision_forms_and_errors(os.path.join(tmp, "forms"))
    scenario_release_snapshot_before_review(os.path.join(tmp, "release"))
    scenario_confirm_with_inline_decisions(os.path.join(tmp, "inline"))
    scenario_compact_during_review(os.path.join(tmp, "compact"))
    print("branch-review unit: ALL OK; root =", tmp)


if __name__ == "__main__":
    main()


def test_branch_review_semantics():
    main()
