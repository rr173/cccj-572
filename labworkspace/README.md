# labws — 本地实验记录工作区

在普通 HDF5 文件之上，用纯文件协议（h5py + flock + 原子 rename + fsync）
实现一个**单写多读、多版本、可整理、崩溃可恢复**的本地工作区，专门存放
两列等长一维 int32 数据（读数 / 校准编号）的区间更正历史。

## 解决的问题

SWMR 模式下两个数据集各自刷新，无法把“一行的两列更正”作为一个原子状态
发布：读进程可能看到新读数配旧校准编号，也无法把多次区间读取固定在同一次
更正后的状态。labws 把每次更正写成一个**不可变的、两列同文件的分段数据**，
通过一个原子替换的清单发布版本号，从根上消除跨数据集的部分可见。

## 公开 API

```python
from labws import create_workspace, Writer, open_view, save_snapshot

# 1. 一次性导入 (之后源文件即可移走, 工作区自包含)
create_workspace("原始.h5", "./工作区", "reading", "calibration")

# 2. 同一工作区只允许一个写进程 (flock, 非阻塞可拿到 WorkspaceLocked)
with Writer("./工作区") as w:
    v1 = w.correct(lo, hi, values_a, values_b)   # 两列原子生效, 返回递增版本号
    sid = w.save_snapshot()                       # 持久快照标识
    w.compact()                                   # 回收无需保留的版本
    # w.release_snapshot(sid)                     # 显式释放

# 3. 任意多个复核进程, 各自打开固定版本的只读视图
view = open_view("./工作区")                  # 固定打开瞬间的 head
view = open_view("./工作区", snapshot=sid)    # 固定快照版本
a, b = view.read(lo, hi)                      # 可分多次、任意合法区间
sid2 = view.save_snapshot()                   # 复核员直接保存当前视图版本
view.close()

# 复核进程无需写者锁也能保存/释放快照 (进程级快照锁与整理互斥)
sid3 = save_snapshot("./工作区")              # 固定当前 head
```

## 试改分支与会审合并

复核员需要在一份**已保存的主线快照**上单独试改一批校准数据，再把认可的
改动经“会审单”逐行裁决后并回采集主线。labws 在主线版本协议之上提供
`labws.branch` 子系统（已从 `labws` 包顶层导出）：

```python
from labws import (
    Writer, open_view,
    create_branch,        # 模块级入口 (自持 Writer)
    get_review, list_reviews, list_branches, open_branch,
    ReviewStale, ReviewIncomplete, BranchSealed,
)

with Writer("./工作区") as w:
    sid = w.save_snapshot()                 # 复核员依据的已保存主线快照

    # 1. 从快照建试改分支; 共同版本 C = 快照对应的主线版本
    branch = w.create_branch(snapshot=sid, name="校准批次试改")
    # 也可模块级: branch = create_branch("./工作区", snapshot=sid)

    # 2. 在分支上分次更正区间 (两列原子生效, 返回分支本地版本 1,2,...)
    branch.correct(lo1, hi1, a1, b1)
    branch.correct(lo2, hi2, a2, b2)

    # 3. 打开固定在分支某一版的只读视图 (version=None 即分支最后一版;
    #    version=0 固定共同版本); 任意多进程均可持有, 无需写者锁
    bv = branch.open_view()                 # 或 branch.view()
    a, b = bv.read(lo, hi)
    bv.close()

    # 试改完全不影响主线: 新的主线视图仍看到主线版本

    # 4. 提交会审: 封存分支最后一版 (此后 branch.correct 抛 BranchSealed),
    #    生成会审单; 单上记录出单时的主线版本 M0
    order = branch.submit_review()          # 别名 create_review()
    rid = order.id                          # 单号 rv_<32hex>

    # 会审行集 = 分支最后值 B 与共同版本 C 不同的行 (整行 (读数,校准) 为一对)
    for it in order.items:
        it.row          # 行号
        it.common       # 共同版本一对 [reading, calibration]  (C)
        it.main         # 出单时主线一对                       (M0)
        it.branch       # 分支最后一对                       (B)
        it.kind         # conflict | auto_branch | same
    order.conflicts     # 仅三向冲突行 (M != C 且 M != B)

    # 自动归类规则 (出单时):
    #   M == C            -> auto_branch, 确认时规则取分支值 B
    #   M == B            -> same,       两边同值, 保留该值
    #   M != C 且 M != B  -> conflict,   必须逐行裁决 main / branch

    # 5. 会审员逐行裁决 (可多次覆盖; 接受多种写法)
    order.resolve({15: "main", 16: "branch"})
    order.resolve([(17, "主线"), (18, "分支")])
    order.decide(19, "main")                # 单行
    order.resolve({20: True, 21: False})    # 布尔: True=分支 False=主线
    # 全部冲突裁决前 confirm 抛 ReviewIncomplete (带 undecided_rows)

    # 6. 等待裁决期间采集员可继续 w.correct(...) 更正主线

    # 7. 确认: 按行值复查主线 -> 整单作为主线的一个原子新版本生效
    merged_version = order.confirm()        # MergeResult(int), == 主线新版本号
    #    若会审涉及的任何一行当前主线值 != 出单时记录的 M0:
    #      抛 ReviewStale (changed_rows=...), 整单不生效、不写版本;
    #      可对同一【封存分支】再次 branch.submit_review() 重新出单。
    #    若后续更正只改了单外的行, 原单照常确认, 那些更正保留。

    # 8. 结案后凭单号永久取回归档 (即使关闭分支、释放源快照、整理、重开):
    archived = w.get_review(rid)             # 或 labws.get_review("./工作区", rid)
    archived.status            # "confirmed"
    archived.conflicts         # 当时的冲突行 + 三对值
    archived.decisions         # 逐行裁决 {行号: "main"|"branch"}
    archived.merged_version    # 那次合并的主线版本号
```

也可以直接用写进程句柄完成全部操作（适合长驻写进程 / 多进程 worker）：

```python
w.create_branch(snapshot=sid)
w.branch_correct(bid, lo, hi, a, b)
w.open_branch_view(bid, version=None).read(lo, hi)
order = w.submit_branch_review(bid)
w.resolve_review(rid, {row: "main" | "branch"})
v = w.confirm_review(rid)                   # 同一 rid 重复/崩溃后重放幂等
w.list_branches(); w.list_reviews(bid)
```

### 分支/会审的持久化与崩溃语义

```
branches/br_<id>/branch.json        分支清单 (原子替换: 共同版本/分支版本/计划/封存状态)
branches/br_<id>/common/common.h5    共同版本 C 相对主线 base 的自包含合并分段
branches/br_<id>/deltas/delta_<v>.h5  分支不可变更正 (row int64 + 两列 int32)
branches/br_<id>/views/view_<uuid>  分支视图注册 (打开期间持有 flock)
reviews/rv_<id>.json                会审单: 三对值/归类/裁决/状态/合并版本
.review.lock                        会审状态迁移的进程级锁
```

* **快照与分支解耦**：建分支时把共同版本物化为分支目录内的 `common.h5`，
  并把 `base_version` 加入主线整理的保留集；释放建分支用的快照、反复
  `compact`、写进程重启后，分支仍可 `open_branch` 重开并按原共同版本会审。
* **封存**：`submit_review` 把分支置为 `sealed` 并冻结最后版本；之后
  `branch.correct` 抛 `BranchSealed`。对已封存分支再次提交即按当前主线
  重新出单（旧单保留为 `open`/`stale`/`confirmed` 归档）。
* **一次合并 = 主线一个版本**：整单最终行集写成一个不可变分段，通过一次
  清单原子替换发布（清单条目带 `kind="merge"` 与 `review=<rid>` 溯源
  标记，整理后标记仍保留）。任何固定视图都只会读到完整的旧版或新版，
  不会读到“半单”。
* **出单后复查**：确认在提交锁 + 会审锁内重新物化当前主线，逐行比较
  会审行的当前值与出单时记录的 `main` 对；任一不同则把单置 `stale`
  并抛 `ReviewStale`，不产生主线版本。
* **崩溃与幂等**：确认先把会审单写成 `merging` WAL（记录计划版本号），
  再写合并分段、提交主线清单，最后置 `confirmed`。写进程在任意点退出后
  重开：未提交的分段/临时文件由恢复回收，主线无半单、单据未结案；用
  同一单号再确认时，若清单已有该单的合并标记则只补结案并返回**原主线
  版本**，否则重新完成同一合并；已 `confirmed` 的单重复确认直接返回原
  版本，绝不写第二版，也不覆盖崩溃后采集员提交的后续更正。
* **历史归档**：`reviews/rv_<id>.json` 永久保存冲突行、共同/主线/分支
  三对值、逐行裁决与合并主线版本；主线之后再更正这些行，旧单记录不变。

多进程驱动见 `labws.worker` 的 `branch_create` / `branch_correct` /
`branch_view_open` / `review_submit` / `review_resolve` /
`review_confirm` 等 JSON 命令（含 `create_branch`、`submit_review`、
`confirm_review` 等别名）；故障注入点包括 `review_wal`、`seg_midwrite`、
`merge_renamed`、`merge_manifest_before`、`merge_committed`、
`merge_order_finalized`（`LABWS_FAULT` 支持逗号分隔多个点）。

## 目录布局与不变量

```
manifest.json              原子替换 (tmp+fsync+rename+目录fsync) 的清单
base/base.h5               不可变初始两列
deltas/delta_<v>.h5        不可变单次更正: row(int64) + 两列(int32), 等长
                           会审合并也复用此布局, 清单条目带 kind="merge"/review=<单号>
coalesced/co_<v>.h5        不可变合并版本, 同样的分段布局
snapshots/snap_<id>        快照标识, 内容为版本号
views/view_<uuid>          视图注册, 打开期间持有 flock
branches/br_<id>/          试改分支: branch.json + common/common.h5 (共同版本)
                           + deltas/delta_<bv>.h5 (分支更正) + views/ (分支视图)
reviews/rv_<id>.json       会审单归档: 三对值/归类/裁决/状态/合并版本
.review.lock               会审状态迁移进程锁
tmp/                       所有临时落盘; 进程崩溃后可整体回收
.writer.lock               单写进程互斥
```

* **原子更正**：分段文件先在 `tmp/` 完整写盘并 fsync，再 rename 发布，
  最后才更新清单。清单未引用的文件等于不存在。读路径只读清单引用的
  不可变文件，因此两列要么同时是旧版、要么同时是新版。
* **MVCC**：视图打开时把版本号固定下来，并注册一个持锁文件；之后每次
  读取都按该版本号从最新清单物化。整理只能回收“没有任何存活视图、也没有
  快照引用”的版本，所以视图永远读到打开时那一版。
* **快照**：只是一个指向版本号的持久标识，重启写进程后依然有效，直到
  显式 `release_snapshot`。
* **无锁读**：复核进程不持有任何全局锁。读路径对“拿到旧清单瞬间旧文件被
  整理回收”的 RCU 竞争做 ENOENT 重读清单重试；文件一旦 open 成功，
  Linux 语义保证后续 unlink 不影响已打开的 fd。
* **整理不阻塞业务**：合并文件在 `tmp/` 预构建（此阶段更正照常提交），
  最后在提交锁内一次性重算保留集、原子切换清单，再回收旧文件。
* **崩溃恢复**（写进程重开时自动执行）：
  - 清空 `tmp/`（只落盘一部分的更正天然不可见）；
  - 以清单为准，删除清单未引用的 delta/co（数据已发布但清单未提交的更正
    不可见，版本号可复用）；
  - 完整提交的更正两列同时可见，已保存快照、已确认更正不受影响；
  - 清理无 flock 持有者的视图注册（进程异常退出后内核已释放 flock）；
  - 回收未发布的 `branches/br_*` 目录、分支清单未引用的孤儿分段与失效
    分支视图注册；会审单的 `merging` WAL 由同单号再确认对账补结案或重放，
    已生效的合并凭清单 `review` 标记幂等返回原版本。

## 空间

整理后的工作区只保留：初始 base（16 MiB 量级，取决于行数）+ 每个保留版本
一个合并分段文件（按实际变更行数计）。题面验收规模（2,097,152 行 × 48 次
同区间 131,072 行更正，保留初始版与第 8 版快照）整理后实测约 **20 MiB**，
满足 24 MiB 上限。

## 测试

```bash
python3 tests/test_unit.py                 # 进程内语义
python3 tests/test_multiproc.py            # 多进程并发、单写互斥、跨进程快照
python3 tests/test_compact_concurrent.py   # 整理期间确认更正 + 复核持续读
python3 tests/test_snapshot.py             # 复核员侧快照、与整理并发保存
python3 tests/test_crash.py                # 各故障点崩溃/重启恢复
python3 tests/test_stress.py               # 长交错压力
python3 tests/test_space_acceptance.py     # 题面全量空间验收 (较慢)
python3 tests/test_branch_review.py        # 分支/会审进程内语义 (含整理并发)
python3 tests/test_branch_multiproc.py     # 分支多进程视图 + 合并各故障点崩溃恢复
```

崩溃测试通过 `LABWS_FAULT` 环境变量在指定阶段以 `os._exit(42)` 退出，
并额外覆盖 SIGKILL（验证内核自动释放 flock 后写锁可接管）。分支合并的
故障点为 `review_wal`、`seg_midwrite`、`merge_renamed`、
`merge_manifest_before`、`merge_committed`、`merge_order_finalized`，
`LABWS_FAULT` 可传逗号分隔的多个点。

## 限制与平台

* 依赖 Linux 语义：`flock`、rename 原子性、unlink 后已打开 fd 仍可读；
* 面向题面的两个一维 int32 数据集；更正区间必须连续非空、长度与替换值匹配；
* 快照标识不透明、不可猜测，凭标识重开；释放时假定相关视图均已关闭。
