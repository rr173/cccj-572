"""labws — 本地实验记录工作区 (local laboratory record workspace).

在普通 HDF5 文件之上提供:

* 两列 int32 数据集的原子区间更正 (两列同时生效, 返回递增版本号);
* 多版本 MVCC: 当前视图看到最新版本, 已打开的视图永远固定在打开时的版本;
* 可持久保存、可重开、可显式释放的快照标识 (写进程重启后仍然有效);
* 单写进程 (flock) + 任意多复核进程;
* 并发安全的历史整理 (compaction), 回收无需保留的版本;
* 写进程在任意时刻退出后的崩溃恢复: 只落盘一部分的更正不可见,
  完整提交的更正两列同时可见.

工作区目录结构::

    manifest.json              原子替换的清单 (rename + 目录 fsync)
    base/base.h5               不可变的初始两列
    deltas/delta_<v>.h5        不可变的单次更正 (分段存储 row/a/b)
    coalesced/co_<v>.h5        不可变的合并版本 (分段存储 row/a/b)
    snapshots/snap_<id>        快照标识文件, 内容为其固定的版本号
    views/view_<uuid>          视图注册文件, 打开期间持有 flock
    tmp/                       所有临时落盘文件
    .writer.lock               单写进程互斥锁
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import uuid
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
BASE_DIR = "base"
BASE_NAME = "base.h5"
DELTA_DIR = "deltas"
CO_DIR = "coalesced"
SNAP_DIR = "snapshots"
VIEW_DIR = "views"
TMP_DIR = "tmp"
LOCK_NAME = ".writer.lock"
SNAP_LOCK = ".snapshot.lock"

DTYPE = np.int32
ROW_DTYPE = np.int64


class WorkspaceError(RuntimeError):
    """工作区使用错误。"""


class WorkspaceLocked(WorkspaceError):
    """已有写进程持有该工作区。"""


# --------------------------------------------------------------------------- #
# 低级落盘工具
# --------------------------------------------------------------------------- #

def _fault(point: str) -> None:
    """测试用故障注入点。

    环境变量 LABWS_FAULT=<point> 时在该点以 os._exit(42) 退出,
    模拟写进程在任意中间状态崩溃。也支持逗号分隔的多个点
    (LABWS_FAULT=a,b), 便于一次运行覆盖同一条提交路径上的多个注入点。
    """
    marks = os.environ.get("LABWS_FAULT", "")
    if not marks:
        return
    active = {m.strip() for m in marks.split(",") if m.strip()}
    if point in active:
        os._exit(42)


# 测试钩子: {"compact_phase1_done": callable, ...}, 默认空, 生产路径零开销。
_hooks: dict = {}


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _h5_fsync(f: h5py.File) -> None:
    """把 HDF5 文件自身的缓冲刷到物理介质 (sec2 驱动下返回 fd)。"""
    f.flush()
    os.fsync(f.id.get_vfd_handle())


def _atomic_write(path: str, data: bytes) -> None:
    """tmp 落盘 + fsync + rename + 目录 fsync。"""
    d = os.path.dirname(path)
    tmp = os.path.join(d, ".tmp-%s-%d" % (uuid.uuid4().hex, os.getpid()))
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, path)
    _fsync_dir(d)


def _ensure_dirs(workdir: str) -> None:
    for sub in ("", BASE_DIR, DELTA_DIR, CO_DIR, SNAP_DIR, VIEW_DIR, TMP_DIR):
        os.makedirs(os.path.join(workdir, sub), exist_ok=True)


def _manifest_path(workdir: str) -> str:
    return os.path.join(workdir, MANIFEST_NAME)


def _read_manifest(workdir: str) -> dict:
    """读取清单。rename 是原子的, 这里仅对极端竞争做有限重试。"""
    path = _manifest_path(workdir)
    last: Optional[Exception] = None
    for _ in range(100):
        try:
            with open(path, "rb") as f:
                return json.loads(f.read().decode("utf-8"))
        except FileNotFoundError as exc:  # pragma: no cover - 极窄窗口
            last = exc
            import time
            time.sleep(0.005)
    raise WorkspaceError("manifest 不可读: %s" % last)


def _write_manifest(workdir: str, manifest: dict) -> None:
    data = (json.dumps(manifest, sort_keys=True, indent=1) + "\n").encode("utf-8")
    _atomic_write(_manifest_path(workdir), data)


# --------------------------------------------------------------------------- #
# 不可变 HDF5 数据文件
# --------------------------------------------------------------------------- #

def _write_segment_file(
    tmp_path: str,
    final_path: str,
    rows: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    name_a: str,
    name_b: str,
) -> None:
    """写一个不可变的分段文件并原子发布。

    布局: 一维数据集 ``row``(int64), ``<name_a>``、``<name_b>``(int32),
    三者等长; row 严格升序。文件先写 tmp 并 fsync, 再 rename 进目标目录
    并 fsync 目录, 因此发布出去的文件必然完整。
    """
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("row", data=rows.astype(ROW_DTYPE, copy=False))
        f.create_dataset(name_a, data=a.astype(DTYPE, copy=False))
        _fault("seg_midwrite")  # 两列只落盘一部分时崩溃
        f.create_dataset(name_b, data=b.astype(DTYPE, copy=False))
        _h5_fsync(f)
    os.rename(tmp_path, final_path)
    _fsync_dir(os.path.dirname(final_path))


def _read_segments(
    path: str, name_a: str, name_b: str, lo: int, hi: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取分段文件中落在 [lo, hi) 内的片段。"""
    with h5py.File(path, "r") as f:
        rows_ds = f["row"]
        i0 = int(np.searchsorted(rows_ds, lo, side="left"))
        i1 = int(np.searchsorted(rows_ds, hi, side="left"))
        if i1 <= i0:
            return (
                np.zeros(0, ROW_DTYPE),
                np.zeros(0, DTYPE),
                np.zeros(0, DTYPE),
            )
        rows = rows_ds[i0:i1]
        av = f[name_a][i0:i1]
        bv = f[name_b][i0:i1]
    return rows, av, bv


# --------------------------------------------------------------------------- #
# 视图注册 / 快照标识
# --------------------------------------------------------------------------- #

def _view_live(path: str) -> bool:
    """视图注册文件仍被某个打开的视图持有 flock 即视为存活。"""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


def _live_view_versions(workdir: str) -> List[int]:
    out: List[int] = []
    vdir = os.path.join(workdir, VIEW_DIR)
    if not os.path.isdir(vdir):
        return out
    for name in os.listdir(vdir):
        p = os.path.join(vdir, name)
        if not os.path.isfile(p) or not _view_live(p):
            continue
        try:
            with open(p, "rb") as f:
                info = json.loads(f.read().decode("utf-8"))
            out.append(int(info["version"]))
        except Exception:
            continue
    return out


def _snapshot_versions(workdir: str) -> List[int]:
    sdir = os.path.join(workdir, SNAP_DIR)
    if not os.path.isdir(sdir):
        return []
    out: List[int] = []
    for name in os.listdir(sdir):
        p = os.path.join(sdir, name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "rb") as f:
                out.append(int(f.read().decode("utf-8").strip()))
        except Exception:
            continue
    return out


@contextlib.contextmanager
def _snapshot_lock(workdir: str):
    """快照保存/释放与整理回收窗口互斥的进程级锁。

    快照保存只涉及工作区自身的文件, 不需要写者锁; 但必须与 compact 的
    “重算保留集 → 删除旧文件”区间互斥, 否则可能保存了指向某版本的标识、
    该版本的物化文件却同时被回收。
    """
    _ensure_dirs(workdir)
    fd = os.open(os.path.join(workdir, SNAP_LOCK), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _version_materialized(manifest: dict, version: int) -> bool:
    """该版本是否仍能由当前清单物化 (v0 永远由 base 物化)。"""
    if version == 0:
        return True
    return any(int(e["version"]) == version for e in manifest["plan"])


def save_snapshot(workdir: str, version: Optional[int] = None) -> str:
    """保存快照标识 (任意进程均可调用, 无需写者锁)。

    version=None 时固定当前 head; 也可显式指定一个仍可解析的版本。
    标识在显式 :func:`release_snapshot` 前一直有效, 写进程重启亦然。

    若指定版本已被上一轮整理回收 (没有存活视图/快照保护它), 抛出
    :class:`WorkspaceError`。要可靠地固定任意在用版本, 先打开
    :class:`View` (打开即钉住该版本) 再调用 :meth:`View.save_snapshot`。
    """
    _ensure_dirs(workdir)
    with _snapshot_lock(workdir):
        manifest = _read_manifest(workdir)
        if version is None:
            version = int(manifest["head"])
        if version < 0 or version > int(manifest["head"]):
            raise WorkspaceError("未知版本 %d" % version)
        sid = "snap_%s" % uuid.uuid4().hex
        sdir = os.path.join(workdir, SNAP_DIR)
        tmp = os.path.join(workdir, TMP_DIR, sid)
        with open(tmp, "wb") as f:
            f.write(("%d\n" % int(version)).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        final = os.path.join(sdir, sid)
        os.rename(tmp, final)
        _fsync_dir(sdir)
        # 写入后再校验: 本临界区与整理的“重算保留集→回收”互斥,
        # 因此这里看到的清单要么仍含该版本, 要么该版本已永久消失。
        if not _version_materialized(_read_manifest(workdir), int(version)):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(final)
                _fsync_dir(sdir)
            raise WorkspaceError("版本 %d 已被整理回收, 无法建立快照" % version)
        return sid


def release_snapshot(workdir: str, sid: str) -> None:
    """显式释放快照标识 (调用方需保证基于它的视图都已关闭)。"""
    with _snapshot_lock(workdir):
        p = os.path.join(workdir, SNAP_DIR, sid)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)
            _fsync_dir(os.path.dirname(p))


def _register_view(workdir: str, version: int) -> Tuple[str, int]:
    """注册一个视图并持有其 flock, 返回 (路径, fd)。"""
    _ensure_dirs(workdir)
    vid = uuid.uuid4().hex
    path = os.path.join(workdir, VIEW_DIR, "view_%s" % vid)
    payload = json.dumps({"version": int(version), "pid": os.getpid()}).encode()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, payload)
        os.fsync(fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        _fsync_dir(os.path.dirname(path))
    except BaseException:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        raise
    return path, fd


# --------------------------------------------------------------------------- #
# 工作区创建
# --------------------------------------------------------------------------- #

def create_workspace(
    source_h5: str,
    workdir: str,
    dataset_a: str,
    dataset_b: str,
) -> None:
    """从现有 HDF5 文件的两个等长一维 int32 数据集导入工作区。

    导入完成后源文件即可移走 —— 工作区自包含, 之后不再访问源文件。
    """
    if os.path.exists(_manifest_path(workdir)):
        raise WorkspaceError("工作区已存在: %s" % workdir)
    _ensure_dirs(workdir)

    with h5py.File(source_h5, "r") as src:
        if dataset_a not in src or dataset_b not in src:
            raise WorkspaceError("源文件中找不到指定数据集")
        da, db = src[dataset_a], src[dataset_b]
        if da.ndim != 1 or db.ndim != 1:
            raise WorkspaceError("两个数据集都必须是一维的")
        if da.shape[0] != db.shape[0]:
            raise WorkspaceError("两个数据集长度不一致")
        if da.dtype != DTYPE or db.dtype != DTYPE:
            raise WorkspaceError("两个数据集都必须是 int32")
        n = int(da.shape[0])
        base_path = os.path.join(workdir, BASE_DIR, BASE_NAME)
        tmp_path = os.path.join(workdir, TMP_DIR, "base-%s.h5" % uuid.uuid4().hex)
        with h5py.File(tmp_path, "w") as dst:
            dst.create_dataset(dataset_a, data=da[:])
            dst.create_dataset(dataset_b, data=db[:])
            _h5_fsync(dst)
    os.rename(tmp_path, base_path)
    _fsync_dir(os.path.dirname(base_path))

    manifest = {
        "format": FORMAT_VERSION,
        "n": n,
        "name_a": dataset_a,
        "name_b": dataset_b,
        "base": os.path.join(BASE_DIR, BASE_NAME),
        "head": 0,
        "next_version": 1,
        "plan": [],  # 按版本顺序应用的不可变文件清单
    }
    _write_manifest(workdir, manifest)
    _fsync_dir(workdir)


# --------------------------------------------------------------------------- #
# 版本物化 (读路径, 复核进程使用, 无需任何锁)
# --------------------------------------------------------------------------- #

def _materialize(
    workdir: str, manifest: dict, version: int, lo: int, hi: int
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(manifest["n"])
    if not (0 <= lo <= hi <= n):
        raise WorkspaceError("非法区间 [%d, %d), n=%d" % (lo, hi, n))
    name_a = manifest["name_a"]
    name_b = manifest["name_b"]

    with h5py.File(os.path.join(workdir, manifest["base"]), "r") as f:
        a = f[name_a][lo:hi].astype(DTYPE, copy=True)
        b = f[name_b][lo:hi].astype(DTYPE, copy=True)

    for entry in manifest["plan"]:
        v = int(entry["version"])
        if v > version:
            continue
        rows, av, bv = _read_segments(
            os.path.join(workdir, entry["path"]), name_a, name_b, lo, hi
        )
        if rows.size:
            idx = rows - lo  # row 是全局行号, 换算成窗口内偏移
            assert idx[0] >= 0 and idx[-1] < a.shape[0]
            a[idx] = av
            b[idx] = bv
    return a, b


def read_version(workdir: str, version: int, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
    """直接按版本号读取 (内部/测试工具)。"""
    manifest = _read_manifest(workdir)
    if version < 0 or version > int(manifest["head"]):
        raise WorkspaceError("未知版本 %d" % version)
    return _materialize_retry(workdir, version, lo, hi)


def _is_missing_file_error(exc: OSError) -> bool:
    """判断打开数据文件的 OSError 是否属于“文件瞬间不可达”的 RCU 竞争。

    常规情况 h5py 把 ENOENT 包成 ``OSError(errno=2)``; 但 HDF5 在 stat
    失败的某些路径上会抛出 errno 为 None、消息含
    “can't retrieve stat info / No such file” 的 OSError, 同样应重试。
    """
    if exc.errno == errno.ENOENT:
        return True
    if exc.errno is None:
        msg = str(exc).lower()
        return (
            "no such file" in msg
            or "can't retrieve stat info" in msg
            or "cannot retrieve stat info" in msg
            or "unable to stat" in msg
        )
    return False


def _materialize_retry(
    workdir: str, version: int, lo: int, hi: int, attempts: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """无锁读路径的 RCU 重试。

    读者可能刚解析到旧清单, 整理就原子切换了清单并回收旧文件,
    导致按旧路径打开数据文件时 ENOENT。视图版本被保留集覆盖,
    新清单一定仍包含该版本的物化路径, 因此重读清单重试即可收敛。
    Linux 上文件一旦 open 成功, 之后被 unlink 不影响已打开的 fd,
    所以竞争只可能发生在打开文件的瞬间。
    """
    import time

    last: Optional[Exception] = None
    for i in range(attempts):
        manifest = _read_manifest(workdir)
        try:
            return _materialize(workdir, manifest, version, lo, hi)
        except OSError as exc:
            # 文件在清单切换/回收窗口瞬间不可达 -> 重读清单重试; 其他错误上抛。
            if not _is_missing_file_error(exc):
                raise
            last = exc
            time.sleep(0.002 * (1 + i // 8))
    raise WorkspaceError("版本 %d 的数据文件在整理切换中持续不可达: %s" % (version, last))


# --------------------------------------------------------------------------- #
# 复核视图
# --------------------------------------------------------------------------- #

class View:
    """固定在某一版本上的只读视图, 可分多次读取任意合法区间。"""

    def __init__(self, workdir: str, version: int):
        manifest = _read_manifest(workdir)
        if version < 0 or version > int(manifest["head"]):
            raise WorkspaceError("未知版本 %d" % version)
        self._workdir = workdir
        self._version = int(version)
        self._reg_path, self._fd = _register_view(workdir, self._version)
        self._closed = False

    @property
    def version(self) -> int:
        return self._version

    @property
    def closed(self) -> bool:
        return self._closed

    def save_snapshot(self) -> str:
        """复核员直接为当前视图固定的版本保存快照标识。"""
        if self._closed:
            raise WorkspaceError("视图已关闭")
        return save_snapshot(self._workdir, self._version)

    def read(self, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._closed:
            raise WorkspaceError("视图已关闭")
        # 每次读取都重新解析清单: 整理会替换底层文件, 但本视图的版本号
        # 被保留集合覆盖, 永远能解析到打开时那一版。重试层处理读者拿到
        # 旧清单、整理恰好回收旧文件的 RCU 竞争。
        return _materialize_retry(self._workdir, self._version, lo, hi)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._reg_path)
        with contextlib.suppress(OSError):
            _fsync_dir(os.path.dirname(self._reg_path))

    def __enter__(self) -> "View":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_view(workdir: str, snapshot: Optional[str] = None) -> View:
    """打开一个视图。

    snapshot=None 时固定在当前 head; 传入 :meth:`Writer.save_snapshot`
    返回的标识时固定在该快照版本。
    """
    if snapshot is None:
        version = int(_read_manifest(workdir)["head"])
    else:
        p = os.path.join(workdir, SNAP_DIR, snapshot)
        with open(p, "rb") as f:
            version = int(f.read().decode("utf-8").strip())
    return View(workdir, version)


def list_snapshots(workdir: str) -> Dict[str, int]:
    sdir = os.path.join(workdir, SNAP_DIR)
    out: Dict[str, int] = {}
    if not os.path.isdir(sdir):
        return out
    for name in os.listdir(sdir):
        p = os.path.join(sdir, name)
        if os.path.isfile(p):
            try:
                with open(p, "rb") as f:
                    out[name] = int(f.read().decode("utf-8").strip())
            except Exception:
                continue
    return out


# --------------------------------------------------------------------------- #
# 写进程
# --------------------------------------------------------------------------- #

class Writer:
    """工作区的唯一写进程句柄。"""

    def __init__(self, workdir: str, blocking: bool = True):
        if not os.path.exists(_manifest_path(workdir)):
            raise WorkspaceError("工作区不存在或尚未导入: %s" % workdir)
        self._workdir = os.path.abspath(workdir)
        _ensure_dirs(self._workdir)
        self._lock_fd = os.open(
            os.path.join(self._workdir, LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o644
        )
        try:
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(self._lock_fd, flags)
        except BlockingIOError:
            os.close(self._lock_fd)
            raise WorkspaceLocked("工作区已被另一个写进程锁定")
        self._closed = False
        # 同一 Writer 内若用线程并发 correct/compact, 用它串行化清单提交。
        import threading
        self._commit = threading.Lock()
        self._recover()

    # -- 恢复 -------------------------------------------------------------- #

    def _recover(self) -> None:
        workdir = self._workdir
        # 1. tmp/ 内都是崩溃残留, 直接回收。
        tmp = os.path.join(workdir, TMP_DIR)
        if os.path.isdir(tmp):
            for name in os.listdir(tmp):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(tmp, name))
        manifest = _read_manifest(workdir)

        # 2. 数据文件以清单为准: 清单未引用的 delta/co 文件是崩溃前
        #    已发布数据、但清单未提交的更正 —— 该更正不可见, 回收。
        referenced = {os.path.join(workdir, e["path"]) for e in manifest["plan"]}
        referenced.add(os.path.join(workdir, manifest["base"]))
        for sub in (DELTA_DIR, CO_DIR):
            d = os.path.join(workdir, sub)
            if not os.path.isdir(d):
                continue
            for name in os.listdir(d):
                p = os.path.join(d, name)
                if os.path.isfile(p) and p not in referenced:
                    with contextlib.suppress(OSError):
                        os.unlink(p)
            _fsync_dir(d)

        # 3. 清理已退出进程遗留的视图注册 (没有 flock 持有者)。
        vdir = os.path.join(workdir, VIEW_DIR)
        if os.path.isdir(vdir):
            for name in os.listdir(vdir):
                p = os.path.join(vdir, name)
                if os.path.isfile(p) and not _view_live(p):
                    with contextlib.suppress(OSError):
                        os.unlink(p)
            _fsync_dir(vdir)

        # 4. 分支/会审子系统的崩溃残留 (未发布分支目录、孤儿分支分段、
        #    失效分支视图注册、原子写临时文件)。延迟导入避免循环依赖。
        from . import branch as _branch

        _branch.recover_branches(workdir)

    # -- 更正 -------------------------------------------------------------- #

    @property
    def workdir(self) -> str:
        return self._workdir

    @property
    def version(self) -> int:
        return int(_read_manifest(self._workdir)["head"])

    def correct(
        self,
        lo: int,
        hi: int,
        values_a: np.ndarray,
        values_b: np.ndarray,
    ) -> int:
        """原子更正连续行区间 [lo, hi), 两列同时生效, 返回新版本号。"""
        if self._closed:
            raise WorkspaceError("Writer 已关闭")
        manifest = _read_manifest(self._workdir)
        n = int(manifest["n"])
        if not (0 <= lo <= hi <= n) or lo == hi:
            raise WorkspaceError("非法更正区间 [%d, %d), n=%d" % (lo, hi, n))
        a = np.ascontiguousarray(values_a, dtype=DTYPE)
        b = np.ascontiguousarray(values_b, dtype=DTYPE)
        length = hi - lo
        if a.shape != (length,) or b.shape != (length,):
            raise WorkspaceError(
                "替换值长度应为 %d, 得到 %s / %s" % (length, a.shape, b.shape)
            )
        name_a, name_b = manifest["name_a"], manifest["name_b"]

        with self._commit:
            manifest = _read_manifest(self._workdir)
            version = int(manifest["next_version"])
            fname = "delta_%08d.h5" % version
            final_path = os.path.join(self._workdir, DELTA_DIR, fname)
            tmp_path = os.path.join(self._workdir, TMP_DIR, fname)
            rows = np.arange(lo, hi, dtype=ROW_DTYPE)
            _write_segment_file(tmp_path, final_path, rows, a, b, name_a, name_b)
            _fault("delta_renamed")  # 数据已发布, 清单未提交 -> 恢复后不可见

            manifest["plan"].append(
                {"version": version, "path": os.path.join(DELTA_DIR, fname)}
            )
            manifest["head"] = version
            manifest["next_version"] = version + 1
            _fault("manifest_tmp")
            _write_manifest(self._workdir, manifest)
            _fault("after_commit")  # 已完整提交但来不及应答
        return version

    # -- 快照 -------------------------------------------------------------- #

    def save_snapshot(self) -> str:
        """保存当前 head 的快照标识; 显式释放前一直可重开。"""
        if self._closed:
            raise WorkspaceError("Writer 已关闭")
        return save_snapshot(self._workdir)

    def release_snapshot(self, sid: str) -> None:
        """显式释放快照 (可假定基于它打开的视图都已关闭)。"""
        if self._closed:
            raise WorkspaceError("Writer 已关闭")
        release_snapshot(self._workdir, sid)

    # -- 试改分支与会审合并 (详见 labws.branch) --------------------------- #

    def create_branch(
        self,
        snapshot: Optional[str] = None,
        version: Optional[int] = None,
        name: Optional[str] = None,
    ):
        """从已保存的主线快照 (或显式主线版本) 建立试改分支。

        分支携带独立版本号与私有更正, 试改不影响主线; 分支的共同版本在
        分支目录内自包含保存并被整理保留集钉住, 释放源快照后仍可重开。
        """
        from . import branch as _branch

        return _branch.writer_create_branch(
            self, snapshot=snapshot, version=version, name=name
        )

    def open_branch(self, branch_id: str):
        """重开一个已存在的分支句柄 (与本写进程共享写锁)。"""
        from . import branch as _branch

        return _branch.Branch(self._workdir, branch_id, writer=self)

    def list_branches(self) -> Dict[str, dict]:
        from . import branch as _branch

        return _branch.list_branches(self._workdir)

    def branch_correct(
        self,
        branch_id: str,
        lo: int,
        hi: int,
        values_a: np.ndarray,
        values_b: np.ndarray,
    ) -> int:
        """在指定分支上原子更正区间, 返回分支本地新版本号。"""
        from . import branch as _branch

        return _branch.writer_branch_correct(
            self, branch_id, lo, hi, values_a, values_b
        )

    def open_branch_view(self, branch_id: str, version: Optional[int] = None):
        """打开分支固定版本的只读视图。"""
        from . import branch as _branch

        return _branch.open_branch_view(self._workdir, branch_id, version)

    def submit_branch_review(self, branch_id: str):
        """提交分支会审: 封存分支最后一版并生成会审单。

        对已封存分支再次调用即为同一封存分支按当前主线重新出单。
        """
        from . import branch as _branch

        return _branch.writer_submit_review(self, branch_id)

    # 别名
    create_review = submit_branch_review
    submit_review = submit_branch_review
    create_trial_branch = create_branch
    new_branch = create_branch
    branch_from_snapshot = create_branch

    def resolve_review(self, review_id: str, decisions=None, **kwargs):
        """落盘会审单的逐行裁决。"""
        from . import branch as _branch

        rec = _branch.resolve_review(
            self._workdir, review_id, decisions, **kwargs
        )
        return _branch.ReviewOrder(self._workdir, rec, writer=self)

    resolve_conflicts = resolve_review

    def confirm_review(self, review_id: str, decisions=None, **kwargs) -> int:
        """确认会审单: 冲突全部裁决且主线单内行未变时, 整单原子并入主线。

        返回合并产生的主线版本号; 同一单号重复确认 (含崩溃重开后) 幂等
        返回原合并版本, 不会再写一版。
        """
        from . import branch as _branch

        return _branch.writer_confirm_review(
            self, review_id, decisions, **kwargs
        )

    merge_review = confirm_review
    approve_review = confirm_review
    confirm = confirm_review

    def get_review(self, review_id: str):
        """凭单号取回会审单归档 (三对值/裁决/合并版本)。"""
        from . import branch as _branch

        rec = _branch.load_review_record(self._workdir, review_id)
        return _branch.ReviewOrder(self._workdir, rec, writer=self)

    def list_reviews(self, branch_id: Optional[str] = None):
        from . import branch as _branch

        return _branch.list_reviews(self._workdir, branch_id)

    # -- 整理 -------------------------------------------------------------- #

    def _retained_versions(self, manifest: dict) -> set:
        retained = {0, int(manifest["head"])}
        retained.update(_snapshot_versions(self._workdir))
        retained.update(v for v in _live_view_versions(self._workdir) if v >= 0)
        # 试改分支的共同版本与未结案会审单的合并计划版本也必须保留。
        from . import branch as _branch

        retained.update(_branch.extra_retained_versions(self._workdir))
        return {v for v in retained if v <= int(manifest["head"])}

    def _build_coalesced(
        self, manifest: dict, version: int, co_paths: Dict[int, str]
    ) -> str:
        """为 version 生成一个相对 base 的合并分段文件。"""
        name_a, name_b = manifest["name_a"], manifest["name_b"]
        latest: Dict[int, Tuple[np.int32, np.int32]] = {}
        for entry in manifest["plan"]:
            v = int(entry["version"])
            if v > version:
                break
            path = os.path.join(self._workdir, entry["path"])
            with h5py.File(path, "r") as f:
                rows = f["row"][:]
                if rows.size:
                    av = f[name_a][:]
                    bv = f[name_b][:]
                    for r, x, y in zip(rows, av, bv):
                        latest[int(r)] = (x, y)
        ordered = sorted(latest)
        rows = np.asarray(ordered, dtype=ROW_DTYPE)
        a = np.fromiter(
            (latest[r][0] for r in ordered), dtype=DTYPE, count=len(ordered)
        )
        b = np.fromiter(
            (latest[r][1] for r in ordered), dtype=DTYPE, count=len(ordered)
        )
        fname = "co_%08d.h5" % version
        final_path = os.path.join(self._workdir, CO_DIR, fname)
        tmp_path = os.path.join(self._workdir, TMP_DIR, fname)
        _write_segment_file(tmp_path, final_path, rows, a, b, name_a, name_b)
        rel = os.path.join(CO_DIR, fname)
        co_paths[version] = rel
        return rel

    def compact(self) -> None:
        """回收无需保留的版本。

        整理期间写进程仍可提交更正、复核进程仍可读取视图:
        合并文件先在 tmp/ 构建, 最后在提交锁内一次性原子切换清单。
        """
        if self._closed:
            raise WorkspaceError("Writer 已关闭")
        workdir = self._workdir

        # 阶段 1: 在不阻塞更正的情况下预构建合并文件。
        manifest0 = _read_manifest(workdir)
        cut = int(manifest0["head"])
        retain0 = self._retained_versions(manifest0)
        co_paths: Dict[int, str] = {}
        for v in sorted(retain0):
            if v == 0:
                continue
            self._build_coalesced(manifest0, v, co_paths)
            _fault("compact_phase1")
        _hooks.get("compact_phase1_done", lambda: None)()

        # 阶段 2: 提交锁内重新计算保留集, 补齐期间新增的版本, 原子换清单。
        # 同时持有快照锁: 保证“重算保留集 → 写新清单 → 删除旧文件”整个
        # 窗口内不会有新快照指向将被回收的版本。
        with self._commit, _snapshot_lock(workdir):
            manifest = _read_manifest(workdir)
            retained = self._retained_versions(manifest)
            for v in sorted(retained):
                if v != 0 and v not in co_paths:
                    self._build_coalesced(manifest, v, co_paths)

            # 保留会审合并在清单条目上的溯源标记 (review 单号), 使整理后
            # 崩溃重开仍能凭单号识别“合并已生效”并幂等补结案。
            review_markers = {
                int(e["version"]): e.get("review")
                for e in manifest["plan"]
                if e.get("review")
            }

            new_plan: List[dict] = []
            # 保留集中的版本 (除 v0) 一律用合并文件物化
            for v in sorted(retained):
                if v != 0:
                    entry = {"version": v, "path": co_paths[v]}
                    if review_markers.get(v):
                        entry["review"] = review_markers[v]
                    new_plan.append(entry)
            # cut 之后新提交、又不在保留集里的更正, 原 delta 原样保留
            for entry in manifest["plan"]:
                v = int(entry["version"])
                if v > cut and v not in retained:
                    new_plan.append(entry)
            new_plan.sort(key=lambda e: int(e["version"]))

            old_refs = {
                os.path.join(workdir, e["path"]) for e in manifest["plan"]
            }
            manifest["plan"] = new_plan
            _fault("compact_committed")  # 新清单已落盘, 旧文件尚未回收
            _write_manifest(workdir, manifest)

            # 阶段 3: 回收新清单不再引用的旧数据文件。
            new_refs = {os.path.join(workdir, e["path"]) for e in new_plan}
            for p in old_refs - new_refs:
                with contextlib.suppress(OSError):
                    os.unlink(p)
            for sub in (DELTA_DIR, CO_DIR):
                d = os.path.join(workdir, sub)
                if not os.path.isdir(d):
                    continue
                for name in os.listdir(d):
                    p = os.path.join(d, name)
                    if os.path.isfile(p) and p not in new_refs:
                        with contextlib.suppress(OSError):
                            os.unlink(p)
                _fsync_dir(d)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        os.close(self._lock_fd)

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def workspace_size(workdir: str) -> int:
    """工作目录内全部文件的逻辑大小之和 (字节)。"""
    total = 0
    for root, _dirs, files in os.walk(workdir):
        for name in files:
            p = os.path.join(root, name)
            if os.path.isfile(p):
                total += os.path.getsize(p)
    return total
