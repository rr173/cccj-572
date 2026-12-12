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

## 目录布局与不变量

```
manifest.json              原子替换 (tmp+fsync+rename+目录fsync) 的清单
base/base.h5               不可变初始两列
deltas/delta_<v>.h5        不可变单次更正: row(int64) + 两列(int32), 等长
coalesced/co_<v>.h5        不可变合并版本, 同样的分段布局
snapshots/snap_<id>        快照标识, 内容为版本号
views/view_<uuid>          视图注册, 打开期间持有 flock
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
  - 清理无 flock 持有者的视图注册（进程异常退出后内核已释放 flock）。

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
```

崩溃测试通过 `LABWS_FAULT` 环境变量在指定阶段以 `os._exit(42)` 退出，
并额外覆盖 SIGKILL（验证内核自动释放 flock 后写锁可接管）。

## 限制与平台

* 依赖 Linux 语义：`flock`、rename 原子性、unlink 后已打开 fd 仍可读；
* 面向题面的两个一维 int32 数据集；更正区间必须连续非空、长度与替换值匹配；
* 快照标识不透明、不可猜测，凭标识重开；释放时假定相关视图均已关闭。
