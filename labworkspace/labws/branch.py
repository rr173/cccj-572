"""labws.branch — 试改分支 (trial branch) 与会审合并 (review merge)。

在主线单写多读版本协议之上增加一层**分支 / 会审单**工作流::

    主线快照 sid (版本 C)
        └─ br_<id> 试改分支 (自有版本号 0..k; 0 = 共同版本 C)
             ├─ 多次 branch.correct(...)            分支私有更正, 不影响主线
             ├─ BranchView                         固定分支某一版的只读视图
             └─ rv_<id> 会审单 (封存分支最后一版)
                  ├─ 自动归类: 主线未动 -> 取分支值; 两边同值 -> 保留
                  ├─ 冲突行: 共同/主线/分支 三对值, 逐行裁决 main|branch
                  └─ confirm: 全部裁决后, 整单作为主线的一个原子新版本生效

持久化布局 (全部在同一个工作区内, 与主线清单同属一个目录树)::

    branches/br_<id>/branch.json        分支清单 (原子替换; 版本/计划/封存状态)
    branches/br_<id>/common/common.h5   共同版本 C 相对主线 base 的合并分段
    branches/br_<id>/deltas/delta_<v>.h5 分支不可变单次更正 (row/a/b)
    branches/br_<id>/views/view_<uuid>  分支视图注册 (打开期间持有 flock)
    reviews/rv_<id>.json                会审单 (三对值/裁决/状态/合并版本)
    .review.lock                        会审状态迁移的进程级锁

关键不变量:

* 分支一旦建立, 其共同版本以 ``common/common.h5`` 自包含保存, 并把该版本
  加入主线整理的保留集; 即使建分支用的快照被释放、主线反复整理, 分支仍可
  重开并按原共同版本会审。
* 提交会审即封存分支最后一版, 之后拒绝该分支的任何更正。
* 会审单记录出单时的主线版本与每一行的三对值; 确认时按**行值**复查主线,
  单外更正不影响, 单内任一行已变则整单失效, 可就同一封存分支重新出单。
* 合并是主线的**一个**原子版本 (一个分段文件 + 一次清单替换), 不存在半单;
  会审单先写 WAL(merging), 再提交主线清单, 最后置 confirmed; 崩溃重开后
  用同一单号再确认只补完/幂等返回原主线版本, 绝不写第二版或覆盖后续更正。
* 已结案会审单永久归档冲突行、三对值、逐行裁决与合并的主线版本, 之后主线
  再更正这些行也不会改变旧单记录。

所有写操作仍由 :class:`labws.core.Writer` 的单写进程 (``.writer.lock``)
与提交锁串行化; 其他进程/线程只能持有 :class:`BranchView` 等只读视图。
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import shutil
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from . import core

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

BRANCH_DIR = "branches"
REVIEW_DIR = "reviews"
REVIEW_LOCK_NAME = ".review.lock"

BRANCH_MANIFEST = "branch.json"
COMMON_DIR = "common"
COMMON_NAME = "common.h5"
BRANCH_DELTA_DIR = "deltas"
BRANCH_VIEW_DIR = "views"

# 会审单状态
REVIEW_OPEN = "open"            # 已出单, 裁决进行中
REVIEW_MERGING = "merging"      # 确认的 WAL: 主线合并提交窗口 (崩溃可能停留)
REVIEW_CONFIRMED = "confirmed"  # 已结案, 合并已生效
REVIEW_STALE = "stale"          # 出单后单内行被主线改动, 整单失效

# 行归类
KIND_AUTO_BRANCH = "auto_branch"  # 主线该行未变 (M == C), 规则取分支
KIND_SAME = "same"                # 两边最后值相同 (M == B), 保留
KIND_CONFLICT = "conflict"        # 两边均改且结果不同, 需逐行裁决

# 裁决侧
SIDE_MAIN = "main"
SIDE_BRANCH = "branch"


class ConflictSide:
    """逐行裁决选用的一侧 (值即规范字符串, 可直接与 ``"main"`` 比较)。"""

    MAIN = SIDE_MAIN
    MAINLINE = SIDE_MAIN
    COLLECTOR = SIDE_MAIN
    BRANCH = SIDE_BRANCH
    TRIAL = SIDE_BRANCH
    REVIEW = SIDE_BRANCH


class ReviewStatus:
    """会审单状态常量。"""

    OPEN = REVIEW_OPEN
    MERGING = REVIEW_MERGING
    CONFIRMED = REVIEW_CONFIRMED
    STALE = REVIEW_STALE

_ID_RE = re.compile(r"^(?:br|rv)_[0-9a-f]{32}$")
_HEX_RE = re.compile(r"^[0-9a-f]{32}$")


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #

class BranchError(core.WorkspaceError):
    """分支/会审工作流使用错误。"""


class BranchNotFound(BranchError):
    """分支或会审单标识不存在。"""


class BranchSealed(BranchError):
    """分支已封存, 不再接受更正。"""


class ReviewError(BranchError):
    """会审单状态或裁决非法。"""


class ReviewIncomplete(ReviewError):
    """仍有冲突行未逐行裁决。"""

    def __init__(self, message: str, undecided: Sequence[int] = ()):
        super().__init__(message)
        self.undecided_rows: List[int] = [int(r) for r in undecided]


class ReviewStale(ReviewError):
    """确认时会审涉及的行已在主线上发生变化, 整单不得生效。"""

    def __init__(self, review_id: str, changed_rows: Sequence[int] = ()):
        self.review_id = review_id
        self.changed_rows: List[int] = [int(r) for r in changed_rows]
        super().__init__(
            "会审单 %s 涉及的行已在主线上变化: %s; 请就同一封存分支重新出单"
            % (review_id, self.changed_rows[:20])
        )


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #

def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _check_id(prefix: str, value: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise BranchNotFound("非法或不存在的 %s 标识: %r" % (prefix, value))
    return value


def _branch_dir(workdir: str, branch_id: str) -> str:
    _check_id("branch", branch_id)
    return os.path.join(workdir, BRANCH_DIR, branch_id)


def _review_path(workdir: str, review_id: str) -> str:
    _check_id("review", review_id)
    return os.path.join(workdir, REVIEW_DIR, review_id + ".json")


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def _read_json_file(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _write_json_atomic(path: str, obj: dict) -> None:
    core._atomic_write(path, _json_bytes(obj))


@contextlib.contextmanager
def _review_lock(workdir: str):
    """会审状态迁移 (裁决落盘 / 确认提交窗口) 的进程级互斥锁。"""
    core._ensure_dirs(workdir)
    fd = os.open(
        os.path.join(workdir, REVIEW_LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o644
    )
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        import fcntl

        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _pair_int(value: Any) -> Tuple[int, int]:
    """把 [a, b] / (a, b) / np 数组形式的一对值规范成 Python int 对。"""
    arr = np.asarray(value)
    if arr.shape != (2,):
        raise BranchError("一对读数/校准编号必须是两个值, 得到 %r" % (value,))
    return int(arr[0]), int(arr[1])


def _pairs_equal(x: Sequence[Any], y: Sequence[Any]) -> bool:
    return int(x[0]) == int(y[0]) and int(x[1]) == int(y[1])


# --------------------------------------------------------------------------- #
# 分段 / 行值读取
# --------------------------------------------------------------------------- #

def _segment_row_map(path: str, name_a: str, name_b: str) -> Dict[int, Tuple[int, int]]:
    """读取一个分段文件, 返回 全局行号 -> (a, b) (文件内严格升序)。"""
    out: Dict[int, Tuple[int, int]] = {}
    with h5py.File(path, "r") as f:
        rows = f["row"][:]
        if rows.size == 0:
            return out
        av = f[name_a][:]
        bv = f[name_b][:]
    for r, x, y in zip(rows, av, bv):
        out[int(r)] = (int(x), int(y))
    return out


def _base_row_pairs(
    workdir: str, manifest: dict, rows: Sequence[int], name_a: str, name_b: str
) -> Dict[int, Tuple[int, int]]:
    """直接按全局行号读取 base 中的两列值 (fancy indexing)。"""
    if not rows:
        return {}
    ordered = np.asarray(sorted(int(r) for r in rows), dtype=core.ROW_DTYPE)
    base_path = os.path.join(workdir, manifest["base"])
    with h5py.File(base_path, "r") as f:
        av = f[name_a][ordered]
        bv = f[name_b][ordered]
    return {int(r): (int(a), int(b)) for r, a, b in zip(ordered, av, bv)}


def _main_row_pairs(
    workdir: str,
    manifest: dict,
    version: int,
    rows: Sequence[int],
    name_a: str,
    name_b: str,
) -> Dict[int, Tuple[int, int]]:
    """物化主线某版本在指定全局行上的 (读数, 校准) 对。

    以 base 为底, 依次叠加 ``plan`` 中版本 <= version 的不可变分段
    (合并分段本身是相对 base 的全量变更快照, 按版本序覆盖即等价物化)。
    """
    wanted = {int(r) for r in rows}
    out = _base_row_pairs(workdir, manifest, sorted(wanted), name_a, name_b)
    for entry in manifest["plan"]:
        v = int(entry["version"])
        if v > version:
            continue
        seg = _segment_row_map(os.path.join(workdir, entry["path"]), name_a, name_b)
        for r in wanted:
            pair = seg.get(r)
            if pair is not None:
                out[r] = pair
    return out


def _apply_window(
    a: np.ndarray,
    b: np.ndarray,
    rows: np.ndarray,
    av: np.ndarray,
    bv: np.ndarray,
    lo: int,
) -> None:
    if rows.size:
        idx = rows - lo
        assert idx[0] >= 0 and idx[-1] < a.shape[0]
        a[idx] = av
        b[idx] = bv


def _materialize_branch(
    workdir: str, meta: dict, version: int, lo: int, hi: int
) -> Tuple[np.ndarray, np.ndarray]:
    """物化分支固定版本 ``version`` (分支本地版本号, 0 = 共同版本) 的区间。"""
    n = int(meta["n"])
    if not (0 <= lo <= hi <= n):
        raise BranchError("非法区间 [%d, %d), n=%d" % (lo, hi, n))
    name_a, name_b = meta["name_a"], meta["name_b"]
    bdir = os.path.join(workdir, BRANCH_DIR, meta["id"])

    main_manifest = core._read_manifest(workdir)
    with h5py.File(os.path.join(workdir, main_manifest["base"]), "r") as f:
        a = f[name_a][lo:hi].astype(core.DTYPE, copy=True)
        b = f[name_b][lo:hi].astype(core.DTYPE, copy=True)

    # 共同版本 (主线 C) 的自包含合并分段
    common_path = os.path.join(bdir, COMMON_DIR, COMMON_NAME)
    rows, av, bv = core._read_segments(common_path, name_a, name_b, lo, hi)
    _apply_window(a, b, rows, av, bv, lo)

    # 分支自身的更正, 按分支版本序叠加
    for entry in meta.get("plan", []):
        v = int(entry["version"])
        if v > version:
            continue
        seg_path = os.path.join(bdir, entry["path"])
        rows, av, bv = core._read_segments(seg_path, name_a, name_b, lo, hi)
        _apply_window(a, b, rows, av, bv, lo)
    return a, b


def _materialize_branch_retry(
    workdir: str, branch_id: str, version: int, lo: int, hi: int, attempts: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """分支读路径的 ENOENT 重试 (与主线 _materialize_retry 同理)。"""
    import time

    last: Optional[Exception] = None
    for i in range(attempts):
        meta = read_branch_meta(workdir, branch_id)
        try:
            return _materialize_branch(workdir, meta, version, lo, hi)
        except OSError as exc:
            if not core._is_missing_file_error(exc):
                raise
            last = exc
            time.sleep(0.002 * (1 + i // 8))
    raise BranchError(
        "分支 %s 版本 %d 的数据文件持续不可达: %s" % (branch_id, version, last)
    )


# --------------------------------------------------------------------------- #
# 分支清单
# --------------------------------------------------------------------------- #

def read_branch_meta(workdir: str, branch_id: str) -> dict:
    path = os.path.join(_branch_dir(workdir, branch_id), BRANCH_MANIFEST)
    try:
        return _read_json_file(path)
    except FileNotFoundError:
        raise BranchNotFound("分支不存在: %s" % branch_id)


def _store_branch_meta(workdir: str, meta: dict) -> None:
    path = os.path.join(_branch_dir(workdir, meta["id"]), BRANCH_MANIFEST)
    _write_json_atomic(path, meta)


def list_branches(workdir: str) -> Dict[str, dict]:
    """列出工作区内全部分支: ``{branch_id: 分支清单 dict}``。"""
    root = os.path.join(workdir, BRANCH_DIR)
    out: Dict[str, dict] = {}
    if not os.path.isdir(root):
        return out
    for name in os.listdir(root):
        mp = os.path.join(root, name, BRANCH_MANIFEST)
        if not os.path.isfile(mp):
            continue
        try:
            meta = _read_json_file(mp)
            out[str(meta["id"])] = meta
        except Exception:
            continue
    return out


def _build_common_segment(
    workdir: str, manifest: dict, common_version: int, bdir: str, name_a: str, name_b: str
) -> None:
    """把主线 ``common_version`` 相对 base 的全部变更合并成一个分段文件。

    与 ``Writer._build_coalesced`` 同一语义, 但产物放在分支目录内, 使分支
    对共同版本的依赖自包含 (不依赖主线整理是否回收该版本)。
    """
    latest: Dict[int, Tuple[np.int32, np.int32]] = {}
    for entry in manifest["plan"]:
        v = int(entry["version"])
        if v > common_version:
            break
        seg = _segment_row_map(os.path.join(workdir, entry["path"]), name_a, name_b)
        for r, pair in seg.items():
            latest[r] = (np.int32(pair[0]), np.int32(pair[1]))
    ordered = sorted(latest)
    rows = np.asarray(ordered, dtype=core.ROW_DTYPE)
    a = np.fromiter((latest[r][0] for r in ordered), dtype=core.DTYPE, count=len(ordered))
    b = np.fromiter((latest[r][1] for r in ordered), dtype=core.DTYPE, count=len(ordered))
    final_path = os.path.join(bdir, COMMON_DIR, COMMON_NAME)
    tmp_path = os.path.join(
        workdir, core.TMP_DIR, "branch_common_%s.h5" % uuid.uuid4().hex
    )
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    core._write_segment_file(tmp_path, final_path, rows, a, b, name_a, name_b)


# --------------------------------------------------------------------------- #
# 分支视图 (固定分支版本的只读视图)
# --------------------------------------------------------------------------- #

class BranchView:
    """固定在分支某一版本上的只读视图, 可分多次读取任意合法区间。"""

    def __init__(self, workdir: str, branch_id: str, version: Optional[int] = None):
        meta = read_branch_meta(workdir, branch_id)
        head = int(meta["head"])
        if version is None:
            version = head
        version = int(version)
        if version < 0 or version > head:
            raise BranchError(
                "分支 %s 未知版本 %d (head=%d)" % (branch_id, version, head)
            )
        self._workdir = workdir
        self._branch_id = branch_id
        self._version = version
        self._reg_path, self._fd = _register_branch_view(workdir, branch_id, version)
        self._closed = False

    @property
    def branch_id(self) -> str:
        return self._branch_id

    @property
    def version(self) -> int:
        """视图固定的分支本地版本号 (0 即共同版本)。"""
        return self._version

    @property
    def closed(self) -> bool:
        return self._closed

    def read(self, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._closed:
            raise BranchError("分支视图已关闭")
        return _materialize_branch_retry(
            self._workdir, self._branch_id, self._version, lo, hi
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        import fcntl

        with contextlib.suppress(Exception):
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._reg_path)
        with contextlib.suppress(OSError):
            core._fsync_dir(os.path.dirname(self._reg_path))

    def __enter__(self) -> "BranchView":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _register_branch_view(workdir: str, branch_id: str, version: int) -> Tuple[str, int]:
    bdir = _branch_dir(workdir, branch_id)
    vdir = os.path.join(bdir, BRANCH_VIEW_DIR)
    os.makedirs(vdir, exist_ok=True)
    vid = uuid.uuid4().hex
    path = os.path.join(vdir, "view_%s" % vid)
    payload = json.dumps(
        {"branch": branch_id, "version": int(version), "pid": os.getpid()}
    ).encode("utf-8")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, payload)
        os.fsync(fd)
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        core._fsync_dir(vdir)
    except BaseException:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        raise
    return path, fd


def open_branch_view(
    workdir: str,
    branch_id: Optional[str] = None,
    version: Optional[int] = None,
    *,
    branch: Optional[str] = None,
) -> BranchView:
    """打开分支固定版本视图。

    ``version=None`` 时固定分支当前 head; 也可传分支本地版本号 (0 = 共同
    版本)。``branch`` 是 ``branch_id`` 的关键字别名。
    """
    bid = branch_id if branch_id is not None else branch
    if bid is None:
        raise BranchError("open_branch_view 需要 branch_id")
    return BranchView(workdir, bid, version)


# --------------------------------------------------------------------------- #
# 裁决侧的规范化
# --------------------------------------------------------------------------- #

def normalize_side(value: Any) -> str:
    """把多种裁决表示规范化为 ``"main"`` / ``"branch"``。"""
    if isinstance(value, str):
        s = value.strip().lower().replace("-", "_").replace(" ", "")
        if s in (
            SIDE_MAIN, "mainline", "collector", "collection", "keep_main",
            "take_main", "use_main", "adopt_main", "choose_main",
            "select_main", "main_side", "ours", "head", "current", "m", "0",
            "主线", "原线", "采集主线", "采集员", "保留主线", "采用主线",
            "选择主线", "取主线", "用主线",
        ):
            return SIDE_MAIN
        if s in (
            SIDE_BRANCH, "trial", "trial_branch", "trialbranch", "candidate",
            "proposal", "review", "reviewer", "keep_branch", "take_branch",
            "use_branch", "adopt_branch", "choose_branch", "select_branch",
            "branch_side", "theirs", "b", "1",
            "分支", "试改", "试改分支", "复核分支", "会审分支", "采用分支",
            "选择分支", "取分支", "用分支",
        ):
            return SIDE_BRANCH
    if isinstance(value, bool):
        return SIDE_BRANCH if value else SIDE_MAIN
    if isinstance(value, (int, np.integer)):
        return SIDE_BRANCH if int(value) == 1 else SIDE_MAIN
    # 兼容 enum / 带 .value 的对象
    v = getattr(value, "value", None)
    if isinstance(v, str):
        return normalize_side(v)
    raise ReviewError("无法识别的裁决侧: %r (应为 'main' 或 'branch')" % (value,))


class MergeResult(int):
    """确认结果: 既是合并后的主线版本号 (int), 又携带会审上下文。

    支持 ``result == 6``、``int(result)``、``result.version``、
    ``result["version"]`` 等访问方式。
    """

    def __new__(cls, version: int, review_id: str = "", applied: bool = True):
        obj = int.__new__(cls, int(version))
        obj.review_id = review_id
        obj.order_id = review_id
        obj.version = int(version)
        obj.merged_version = int(version)
        obj.applied = bool(applied)
        return obj

    def __getitem__(self, key: str) -> Any:
        if key in ("version", "merged_version"):
            return int(self)
        if key in ("review_id", "order_id", "rid"):
            return self.review_id
        if key == "applied":
            return self.applied
        raise KeyError(key)

    def __repr__(self) -> str:
        return "MergeResult(version=%d, review_id=%r, applied=%s)" % (
            int(self), self.review_id, self.applied,
        )


def normalize_decisions(
    decisions: Any = None,
    *,
    row: Optional[int] = None,
    choice: Any = None,
) -> Dict[int, str]:
    """把 ``{行号: 裁决}`` / ``[(行号, 裁决), ...]`` / 单行形式规范化。"""
    out: Dict[int, str] = {}
    if row is not None:
        if choice is None:
            raise ReviewError("单行裁决需要同时给出 row 与 choice")
        out[int(row)] = normalize_side(choice)
    if decisions is None:
        return out
    if isinstance(decisions, Mapping):
        items: Iterable[Tuple[Any, Any]] = decisions.items()
    elif isinstance(decisions, (list, tuple)):
        items = []
        for item in decisions:
            if isinstance(item, Mapping):
                for k, v in item.items():
                    items.append((k, v))
            else:
                if len(item) != 2:
                    raise ReviewError("裁决条目应为 (行号, 侧) 对: %r" % (item,))
                items.append((item[0], item[1]))
    else:
        raise ReviewError("decisions 应为 {行号: main|branch} 映射或 (行号, 侧) 序列")
    for r, side in items:
        out[int(r)] = normalize_side(side)
    return out


# --------------------------------------------------------------------------- #
# 会审单记录对象
# --------------------------------------------------------------------------- #

class ReviewItem(dict):
    """单行会审项; 同时支持 ``item["row"]`` 与 ``item.row`` 访问。

    整数下标按 ``(row, common, main, branch)`` 四元组位置访问, 便于
    ``row, c, m, b = item`` 或 ``item[2]`` 之类的写法 (注意直接迭代
    映射仍得到键名)。
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int) and not isinstance(key, bool):
            return (
                self["row"],
                self["common"],
                self["main"],
                self["branch"],
            )[key]
        if key == "base":
            return self["common"]
        return super().__getitem__(key)

    def __iter__(self):
        # 元组式解包: row, common, main, branch = item
        return iter((self["row"], self["common"], self["main"], self["branch"]))

    @property
    def base(self) -> List[int]:
        """共同版本的一对值 (同 ``common``)。"""
        return self["common"]

    @property
    def common_pair(self) -> Tuple[int, int]:
        return _pair_int(self["common"])

    @property
    def main_pair(self) -> Tuple[int, int]:
        return _pair_int(self["main"])

    @property
    def branch_pair(self) -> Tuple[int, int]:
        return _pair_int(self["branch"])

    @property
    def decision_side(self) -> Optional[str]:
        return self.get("decision")


# 语义别名: 冲突行就是会审项
ConflictRow = ReviewItem
Conflict = ReviewItem


class CallableList(list):
    """既是 list 又可像方法一样调用 (``order.conflicts()`` 返回自身)。"""

    def __call__(self, *args: Any, **kwargs: Any) -> "CallableList":
        return self


class DecisionMap(dict):
    """裁决映射, 行号键同时接受 int 与数字字符串 (JSON 落盘为字符串键)。"""

    def __getitem__(self, key: Any) -> str:
        try:
            return super().__getitem__(int(key))
        except (KeyError, TypeError, ValueError):
            return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return super().get(int(key), default)
        except (TypeError, ValueError):
            return super().get(key, default)


class ReviewOrder:
    """会审单句柄。

    记录是持久化 JSON 的内存镜像; ``resolve`` 落盘裁决, ``confirm`` 经写
    进程把整单合并为主线新版本。对象同时支持属性与字典式访问。
    """

    def __init__(self, workdir: str, record: dict, writer: Optional[core.Writer] = None):
        self._workdir = workdir
        self._rec = record
        self._writer = writer

    # -- 基础访问 ---------------------------------------------------------- #

    @property
    def workdir(self) -> str:
        return self._workdir

    @property
    def id(self) -> str:
        return str(self._rec["id"])

    review_id = id
    order_id = id
    rid = id
    ticket_id = id

    @property
    def branch_id(self) -> str:
        return str(self._rec["branch_id"])

    @property
    def status(self) -> str:
        return str(self._rec["status"])

    @property
    def common_version(self) -> int:
        """出单时共同版本 (建分支快照的主线版本)。"""
        return int(self._rec["common_version"])

    base_version = common_version

    @property
    def main_version(self) -> int:
        """出单时的主线 head 版本 M0。"""
        return int(self._rec["main_version"])

    main_version_at_issue = main_version
    ticket_main_version = main_version
    main_head = main_version
    target_main_version = main_version

    @property
    def branch_version(self) -> int:
        """封存的分支最后一版本。"""
        return int(self._rec["branch_version"])

    sealed_version = branch_version

    @property
    def merged_version(self) -> Optional[int]:
        v = self._rec.get("merged_version")
        return None if v is None else int(v)

    merge_version = merged_version

    @property
    def decisions(self) -> DecisionMap:
        return DecisionMap(
            (int(r), str(s)) for r, s in self._rec.get("decisions", {}).items()
        )

    @property
    def items(self) -> CallableList:
        return CallableList(ReviewItem(it) for it in self._rec["items"])

    def list_items(self) -> List[ReviewItem]:
        return list(self.items)

    @property
    def conflicts(self) -> CallableList:
        return CallableList(
            ReviewItem(it)
            for it in self._rec["items"]
            if it["kind"] == KIND_CONFLICT
        )

    def list_conflicts(self) -> List[ReviewItem]:
        return list(self.conflicts)

    conflict_rows = property(lambda self: [int(it["row"]) for it in self.conflicts])

    @property
    def undecided_rows(self) -> List[int]:
        return [
            int(it["row"])
            for it in self._rec["items"]
            if it["kind"] == KIND_CONFLICT and not it.get("decision")
        ]

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self._rec, ensure_ascii=False))

    as_dict = to_dict
    record = to_dict

    def __getitem__(self, key: str) -> Any:
        # 映射式访问兼容: 计算视图与常见别名
        if key == "conflicts":
            return self.conflicts
        if key == "items":
            return self.items
        if key == "decisions":
            return self.decisions
        if key in ("id", "review_id", "order_id", "rid", "ticket_id"):
            return self.id
        if key in ("merged_version", "merge_version"):
            return self.merged_version
        if key in ("main_version", "main_head", "main_version_at_issue"):
            return self.main_version
        if key in ("common_version", "base_version"):
            return self.common_version
        if key in ("branch_version", "sealed_version"):
            return self.branch_version
        return self._rec[key]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return self._rec.get(key, default)

    def __repr__(self) -> str:
        return "<ReviewOrder %s status=%s conflicts=%d>" % (
            self.id, self.status, len(self.conflicts),
        )

    # -- 操作 -------------------------------------------------------------- #

    def refresh(self) -> "ReviewOrder":
        """从磁盘重新读取会审单 (其他进程/句柄可能已更新裁决或状态)。"""
        self._rec = load_review_record(self._workdir, self.id)
        return self

    def resolve(
        self,
        decisions: Any = None,
        choice: Any = None,
        *,
        row: Optional[int] = None,
    ) -> "ReviewOrder":
        """逐行裁决冲突。

        支持::

            order.resolve({10: "main", 11: "branch"})   # 映射 (键可 int/str)
            order.resolve([(10, "main"), (11, "branch")])
            order.resolve(10, "main")                  # 单行位置形式
            order.resolve(row=10, choice="main")       # 单行关键字形式

        裁决侧接受 ``"main"/"branch"``、``"主线"/"分支"``、0/1、布尔等。
        可多次调用覆盖旧裁决; 全部冲突裁决前不能确认。
        """
        if row is not None:
            if choice is None and isinstance(decisions, (str, int, np.integer, bool)):
                choice = decisions
            rec = resolve_review(self._workdir, self.id, row=int(row), choice=choice)
        elif isinstance(decisions, (int, np.integer)) and choice is not None:
            rec = resolve_review(
                self._workdir, self.id, decisions={int(decisions): choice}
            )
        else:
            rec = resolve_review(self._workdir, self.id, decisions)
        self._rec = rec
        return self

    def decide(self, row: int, choice: Any) -> "ReviewOrder":
        """裁决单个冲突行: ``order.decide(10, "main")``。"""
        return self.resolve(int(row), choice)

    set_decisions = resolve

    def confirm(self, decisions: Any = None, **kw: Any):
        """确认会审单: 复查主线 -> 原子合并 -> 结案。

        返回 :class:`MergeResult` (int 子类, 等于合并后的主线版本号,
        另带 ``.version`` / ``.review_id`` 等属性)。
        """
        if self._writer is not None and not getattr(self._writer, "_closed", False):
            result = self._writer.confirm_review(self.id, decisions=decisions, **kw)
        else:
            result = confirm_review(self._workdir, self.id, decisions=decisions, **kw)
        self.refresh()
        return result

    def approve(self, decisions: Any = None, **kw: Any) -> int:
        return self.confirm(decisions=decisions, **kw)

    merge = confirm
    apply = confirm
    accept = confirm
    commit = confirm
    finalize = confirm
    adjudicate = resolve

    def __enter__(self) -> "ReviewOrder":
        return self

    def __exit__(self, *exc) -> None:
        return None


def load_review_record(workdir: str, review_id: str) -> dict:
    path = _review_path(workdir, review_id)
    try:
        return _read_json_file(path)
    except FileNotFoundError:
        raise BranchNotFound("会审单不存在: %s" % review_id)


def get_review(workdir: str, review_id: str) -> ReviewOrder:
    """凭单号取回会审单 (含冲突行三对值、逐行裁决、合并版本等全部归档)。"""
    return ReviewOrder(workdir, load_review_record(workdir, review_id))


open_review = get_review
fetch_review = get_review


def list_reviews(
    workdir: str, branch_id: Optional[str] = None
) -> List[ReviewOrder]:
    """列出会审单 (按创建时间/单号排序), 可按分支过滤。"""
    rdir = os.path.join(workdir, REVIEW_DIR)
    out: List[ReviewOrder] = []
    if not os.path.isdir(rdir):
        return out
    for name in os.listdir(rdir):
        if not (name.startswith("rv_") and name.endswith(".json")):
            continue
        rid = name[: -len(".json")]
        try:
            rec = load_review_record(workdir, rid)
        except Exception:
            continue
        if branch_id is not None and str(rec.get("branch_id")) != str(branch_id):
            continue
        out.append(ReviewOrder(workdir, rec))
    out.sort(key=lambda o: (str(o._rec.get("created_at", "")), o.id))
    return out


# --------------------------------------------------------------------------- #
# 分支句柄
# --------------------------------------------------------------------------- #

class Branch:
    """试改分支句柄。

    通常由 :meth:`core.Writer.create_branch` /
    :meth:`core.Writer.open_branch` 创建 (与写进程共享写锁); 也可由模块级
    :func:`create_branch` 创建, 此时句柄自持一个 :class:`core.Writer`,
    :meth:`close` 会释放它。
    """

    def __init__(
        self,
        workdir: str,
        branch_id: str,
        writer: Optional[core.Writer] = None,
        *,
        owns_writer: bool = False,
        meta: Optional[dict] = None,
    ):
        self._workdir = os.path.abspath(workdir)
        self._id = _check_id("branch", branch_id)
        self._writer = writer
        self._owns_writer = owns_writer
        self._closed = False
        self._meta_cache = meta
        if meta is None:
            self._meta_cache = read_branch_meta(self._workdir, self._id)

    @property
    def workdir(self) -> str:
        return self._workdir

    @property
    def id(self) -> str:
        return self._id

    branch_id = id

    @property
    def meta(self) -> dict:
        return read_branch_meta(self._workdir, self._id)

    def info(self) -> dict:
        return self.meta

    to_dict = info

    @property
    def base_version(self) -> int:
        return int(self.meta["base_version"])

    common_version = base_version

    @property
    def version(self) -> int:
        """分支当前最后版本 (分支本地版本号)。"""
        return int(self.meta["head"])

    head = version

    @property
    def sealed(self) -> bool:
        return self.meta.get("state") == "sealed"

    @property
    def state(self) -> str:
        return str(self.meta.get("state", "active"))

    @property
    def name(self) -> Optional[str]:
        return self.meta.get("name")

    def _writer_for_mutation(self) -> core.Writer:
        if self._closed:
            raise BranchError("分支句柄已关闭")
        if self._writer is None or getattr(self._writer, "_closed", False):
            self._writer = core.Writer(self._workdir)
            self._owns_writer = True
        return self._writer

    def correct(
        self,
        lo: int,
        hi: int,
        values_a: np.ndarray,
        values_b: np.ndarray,
    ) -> int:
        """在分支上原子更正连续区间 [lo, hi), 两列同时生效, 返回分支新版本。"""
        return self._writer_for_mutation().branch_correct(
            self._id, lo, hi, values_a, values_b
        )

    def read(self, lo: int, hi: int, version: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """直接物化分支某版本 (默认 head) 的区间, 不注册视图。"""
        meta = self.meta
        v = int(meta["head"]) if version is None else int(version)
        return _materialize_branch_retry(self._workdir, self._id, v, lo, hi)

    def open_view(self, version: Optional[int] = None) -> BranchView:
        """打开固定分支版本的只读视图 (默认分支 head)。"""
        if self._closed:
            raise BranchError("分支句柄已关闭")
        return open_branch_view(self._workdir, self._id, version)

    view = open_view

    @classmethod
    def open(cls, workdir: str, branch_id: str) -> "Branch":
        """``Branch.open(workdir, branch_id)`` 重开已存在分支。"""
        return open_branch(workdir, branch_id)

    def submit_review(self) -> ReviewOrder:
        """提交分支会审: 封存最后一版并出会审单。"""
        return self._writer_for_mutation().submit_branch_review(self._id)

    create_review = submit_review
    submit = submit_review
    request_review = submit_review
    review = submit_review
    propose = submit_review

    def reviews(self) -> List[ReviewOrder]:
        return list_reviews(self._workdir, self._id)

    list_reviews = reviews

    def close(self) -> None:
        """关闭句柄; 仅释放模块级自建的 Writer, 共享的写进程不受影响。"""
        self._closed = True
        if self._owns_writer and self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
            self._writer = None

    def __enter__(self) -> "Branch":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<Branch %s state=%s head=%d base=%d>" % (
            self._id, self.state, self.version, self.base_version,
        )


# --------------------------------------------------------------------------- #
# 模块级便捷 API (独立脚本 / 无长驻写进程时使用; 内部自持一个 Writer)
# --------------------------------------------------------------------------- #

def create_branch(
    workdir: str,
    snapshot: Optional[str] = None,
    version: Optional[int] = None,
    name: Optional[str] = None,
) -> Branch:
    """从快照/主线版本建立分支的模块级入口。

    与 ``Writer.create_branch`` 的区别: 这里自行打开唯一写进程并由返回的
    :class:`Branch` 句柄持有, 调用 ``branch.close()`` 时释放。若同一进程
    已持有 :class:`core.Writer`, 请改用 ``w.create_branch(...)`` 共享写锁,
    避免同一进程重复加写锁。
    """
    writer = core.Writer(workdir)
    try:
        branch = writer_create_branch(
            writer, snapshot=snapshot, version=version, name=name
        )
    except BaseException:
        writer.close()
        raise
    branch._owns_writer = True
    return branch


def open_branch(workdir: str, branch_id: str) -> Branch:
    """重开已存在的分支句柄 (只读元数据/视图; 首次更正时惰性打开写进程)。"""
    return Branch(workdir, branch_id)


# --------------------------------------------------------------------------- #
# Writer 侧实现 (所有写操作经单写进程 + 提交锁)
# --------------------------------------------------------------------------- #

def writer_create_branch(
    writer: core.Writer,
    snapshot: Optional[str] = None,
    version: Optional[int] = None,
    name: Optional[str] = None,
) -> Branch:
    """从主线快照 (或显式主线版本) 建立试改分支。"""
    ws = writer.workdir
    with writer._commit:
        manifest = core._read_manifest(ws)
        head = int(manifest["head"])
        if snapshot is not None:
            snap_path = os.path.join(ws, core.SNAP_DIR, snapshot)
            try:
                with open(snap_path, "rb") as f:
                    common_version = int(f.read().strip())
            except FileNotFoundError:
                raise BranchNotFound("建分支用的快照不存在或已释放: %s" % snapshot)
        elif version is not None:
            common_version = int(version)
        else:
            common_version = head
        if not (0 <= common_version <= head):
            raise BranchError("共同版本 %d 未知 (主线 head=%d)" % (common_version, head))

        branch_id = "br_" + uuid.uuid4().hex
        bdir = os.path.join(ws, BRANCH_DIR, branch_id)
        os.makedirs(os.path.join(bdir, COMMON_DIR), exist_ok=True)
        os.makedirs(os.path.join(bdir, BRANCH_DELTA_DIR), exist_ok=True)
        os.makedirs(os.path.join(bdir, BRANCH_VIEW_DIR), exist_ok=True)
        os.makedirs(os.path.join(ws, REVIEW_DIR), exist_ok=True)
        os.makedirs(os.path.join(ws, core.TMP_DIR), exist_ok=True)

        name_a, name_b = manifest["name_a"], manifest["name_b"]
        # 自包含共同版本分段 (同时该版本会被主线整理保留集钉住)。
        _build_common_segment(ws, manifest, common_version, bdir, name_a, name_b)
        core._fault("branch_common_built")

        meta = {
            "format": core.FORMAT_VERSION,
            "kind": "branch",
            "id": branch_id,
            "name": name,
            "n": int(manifest["n"]),
            "name_a": name_a,
            "name_b": name_b,
            "base_version": common_version,
            "source_snapshot": snapshot,
            "state": "active",          # active -> sealed
            "head": 0,                  # 分支本地版本; 0 = 共同版本
            "next_version": 1,
            "plan": [],                 # [{version, path(相对分支目录)}]
            "reviews": [],
            "latest_review": None,
            "created_at": _now(),
            "sealed_at": None,
        }
        _store_branch_meta(ws, meta)
        core._fsync_dir(os.path.join(ws, BRANCH_DIR))
        return Branch(ws, branch_id, writer=writer, meta=meta)


def writer_branch_correct(
    writer: core.Writer,
    branch_id: str,
    lo: int,
    hi: int,
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> int:
    """在分支上提交一次区间更正 (协议与 Writer.correct 相同)。"""
    if getattr(writer, "_closed", False):
        raise BranchError("Writer 已关闭")
    ws = writer.workdir
    branch_id = _check_id("branch", branch_id)
    with writer._commit:
        meta = read_branch_meta(ws, branch_id)
        if meta.get("state") == "sealed":
            raise BranchSealed("分支 %s 已随会审封存, 不再接受更正" % branch_id)
        n = int(meta["n"])
        if not (0 <= lo <= hi <= n) or lo == hi:
            raise BranchError("非法更正区间 [%d, %d), n=%d" % (lo, hi, n))
        a = np.ascontiguousarray(values_a, dtype=core.DTYPE)
        b = np.ascontiguousarray(values_b, dtype=core.DTYPE)
        length = hi - lo
        if a.shape != (length,) or b.shape != (length,):
            raise BranchError(
                "替换值长度应为 %d, 得到 %s / %s" % (length, a.shape, b.shape)
            )
        name_a, name_b = meta["name_a"], meta["name_b"]

        version = int(meta["next_version"])
        fname = "delta_%08d.h5" % version
        bdir = _branch_dir(ws, branch_id)
        final_path = os.path.join(bdir, BRANCH_DELTA_DIR, fname)
        tmp_path = os.path.join(ws, core.TMP_DIR, "bdelta_%s_%s.h5" % (branch_id[3:11], uuid.uuid4().hex))
        rows = np.arange(lo, hi, dtype=core.ROW_DTYPE)
        core._write_segment_file(tmp_path, final_path, rows, a, b, name_a, name_b)
        core._fault("branch_delta_renamed")  # 数据已发布, 清单未提交 -> 恢复回收

        meta["plan"].append(
            {"version": version, "path": os.path.join(BRANCH_DELTA_DIR, fname)}
        )
        meta["head"] = version
        meta["next_version"] = version + 1
        core._fault("branch_meta_before")
        _store_branch_meta(ws, meta)
        core._fault("branch_meta_committed")
        return version


def _compute_order_items(
    ws: str, meta: dict, main_manifest: dict
) -> Tuple[List[dict], Dict[int, Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    """计算会审行集与三对值。

    返回 (items, common_pairs, branch_pairs); items 按行号升序, 每项含
    row/common/main/branch/kind。只包含 ``分支最后值 != 共同版本`` 的行。
    """
    bid = meta["id"]
    bdir = _branch_dir(ws, bid)
    name_a, name_b = meta["name_a"], meta["name_b"]
    cv = int(meta["base_version"])

    common_seg = _segment_row_map(
        os.path.join(bdir, COMMON_DIR, COMMON_NAME), name_a, name_b
    )
    branch_map: Dict[int, Tuple[int, int]] = {}
    for entry in meta.get("plan", []):  # plan 按版本序, 后者覆盖
        branch_map.update(
            _segment_row_map(os.path.join(bdir, entry["path"]), name_a, name_b)
        )

    candidate_rows = sorted(branch_map)
    missing_base = [r for r in candidate_rows if r not in common_seg]
    base_pairs = _base_row_pairs(ws, main_manifest, missing_base, name_a, name_b)

    common_pairs: Dict[int, Tuple[int, int]] = {}
    diff_rows: List[int] = []
    for r in candidate_rows:
        c_pair = common_seg.get(r)
        if c_pair is None:
            c_pair = base_pairs[r]
        b_pair = branch_map[r]
        common_pairs[r] = c_pair
        if not _pairs_equal(c_pair, b_pair):
            diff_rows.append(r)

    if not diff_rows:
        raise BranchError(
            "分支 %s 最后一版与共同版本 v%d 没有任何不同行, 无需会审" % (bid, cv)
        )

    main_pairs = _main_row_pairs(
        ws, main_manifest, int(main_manifest["head"]), diff_rows, name_a, name_b
    )

    items: List[dict] = []
    for r in diff_rows:
        c = common_pairs[r]
        m = main_pairs[r]
        b = branch_map[r]
        if _pairs_equal(m, c):
            kind = KIND_AUTO_BRANCH
            decision: Optional[str] = SIDE_BRANCH  # 规则自动取分支
        elif _pairs_equal(m, b):
            kind = KIND_SAME
            decision = SIDE_MAIN  # 同值, 保留即可 (记主线侧)
        else:
            kind = KIND_CONFLICT
            decision = None
        items.append(
            {
                "row": int(r),
                "common": [c[0], c[1]],
                "main": [m[0], m[1]],
                "branch": [b[0], b[1]],
                "kind": kind,
                "decision": decision,
            }
        )
    return items, common_pairs, branch_map


def writer_submit_review(writer: core.Writer, branch_id: str) -> ReviewOrder:
    """提交 (或就已封存分支重新出单) 会审单。"""
    ws = writer.workdir
    branch_id = _check_id("branch", branch_id)
    with writer._commit, _review_lock(ws):
        meta = read_branch_meta(ws, branch_id)
        main_manifest = core._read_manifest(ws)
        items, _c, _b = _compute_order_items(ws, meta, main_manifest)

        rid = "rv_" + uuid.uuid4().hex
        rec = {
            "format": core.FORMAT_VERSION,
            "kind": "review_order",
            "id": rid,
            "branch_id": branch_id,
            "branch_name": meta.get("name"),
            "n": int(meta["n"]),
            "name_a": meta["name_a"],
            "name_b": meta["name_b"],
            "common_version": int(meta["base_version"]),
            "branch_version": int(meta["head"]),  # 封存的最后一版
            "main_version": int(main_manifest["head"]),  # 出单时主线版本 M0
            "status": REVIEW_OPEN,
            "items": items,
            "decisions": {
                str(it["row"]): it["decision"]
                for it in items
                if it["decision"] is not None
            },
            "merge_version": None,
            "merged_version": None,
            "created_at": _now(),
            "sealed_at": _now(),
            "confirmed_at": None,
            "stale_reason": None,
            "changed_rows": [],
            "reissued_from": meta.get("latest_review"),
        }
        os.makedirs(os.path.join(ws, REVIEW_DIR), exist_ok=True)
        _write_json_atomic(_review_path(ws, rid), rec)
        core._fault("review_order_created")

        # 封存分支 (首次提交即封存; 重新出单不改变封存版本)。
        meta["state"] = "sealed"
        meta["sealed_at"] = rec["sealed_at"]
        if rid not in meta["reviews"]:
            meta["reviews"].append(rid)
        meta["latest_review"] = rid
        _store_branch_meta(ws, meta)
        core._fsync_dir(os.path.join(ws, REVIEW_DIR))
        return ReviewOrder(ws, rec, writer=writer)


# 模块级便捷封装 (独立脚本 / 无长驻写进程时使用, 自持 Writer)
def submit_review(workdir: str, branch_id: str) -> ReviewOrder:
    with core.Writer(workdir) as w:
        return w.submit_branch_review(branch_id)


create_review = submit_review
issue_review = submit_review


def resolve_review(
    workdir: str,
    review_id: str,
    decisions: Any = None,
    *,
    row: Optional[int] = None,
    choice: Any = None,
) -> dict:
    """落盘逐行裁决 (只需会审锁, 不触碰主线, 任意进程可调用)。"""
    rid = _check_id("review", review_id)
    with _review_lock(workdir):
        rec = load_review_record(workdir, rid)
        _apply_resolution(rec, decisions, row=row, choice=choice)
        _write_json_atomic(_review_path(workdir, rid), rec)
        return rec


def _apply_resolution(
    rec: dict,
    decisions: Any = None,
    *,
    row: Optional[int] = None,
    choice: Any = None,
) -> dict:
    """把裁决规范化并写入会审单内存记录 (调用方负责锁与落盘)。"""
    rid = rec["id"]
    norm = normalize_decisions(decisions, row=row, choice=choice)
    if rec["status"] == REVIEW_CONFIRMED:
        raise ReviewError("会审单 %s 已结案, 裁决不可更改" % rid)
    if rec["status"] == REVIEW_STALE:
        raise ReviewStale(rid, rec.get("changed_rows", []))
    items_by_row = {int(it["row"]): it for it in rec["items"]}
    for r, side in norm.items():
        it = items_by_row.get(r)
        if it is None:
            raise ReviewError("行 %d 不在会审单 %s 范围内" % (r, rid))
        if it["kind"] != KIND_CONFLICT:
            raise ReviewError(
                "行 %d 不是冲突行 (kind=%s), 无需逐行裁决" % (r, it["kind"])
            )
        it["decision"] = side
        rec.setdefault("decisions", {})[str(r)] = side
    return rec


def _chosen_pair(item: dict) -> Tuple[int, int]:
    kind = item["kind"]
    if kind == KIND_AUTO_BRANCH:
        return _pair_int(item["branch"])
    if kind == KIND_SAME:
        return _pair_int(item["main"])
    side = item.get("decision")
    if side == SIDE_BRANCH:
        return _pair_int(item["branch"])
    if side == SIDE_MAIN:
        return _pair_int(item["main"])
    raise ReviewIncomplete(
        "冲突行 %d 尚未裁决" % item["row"], [int(item["row"])]
    )


def _find_review_commit(manifest: dict, rec: dict) -> Optional[int]:
    """崩溃恢复: 清单中是否已有该单的合并提交 (带 review 标记)。"""
    rid = rec["id"]
    for entry in manifest["plan"]:
        if entry.get("review") == rid:
            return int(entry["version"])
    mv = rec.get("merge_version")
    if mv is not None:
        for entry in manifest["plan"]:
            if int(entry["version"]) == int(mv):
                return int(mv)
    return None


def _finalize_confirmed(workdir: str, rec: dict, version: int) -> dict:
    rec["status"] = REVIEW_CONFIRMED
    rec["merge_version"] = int(version)
    rec["merged_version"] = int(version)
    rec["confirmed_at"] = _now()
    rec["stale_reason"] = None
    _write_json_atomic(_review_path(workdir, rec["id"]), rec)
    core._fsync_dir(os.path.join(workdir, REVIEW_DIR))
    return rec


def writer_confirm_review(
    writer: core.Writer,
    review_id: str,
    decisions: Any = None,
    *,
    row: Optional[int] = None,
    choice: Any = None,
) -> int:
    """确认会审单并把整单作为主线的一个原子版本生效, 返回主线版本号。"""
    ws = writer.workdir
    rid = _check_id("review", review_id)
    with writer._commit, _review_lock(ws):
        rec = load_review_record(ws, rid)

        # 幂等: 已结案 -> 只返回原合并版本, 绝不重写。
        if rec["status"] == REVIEW_CONFIRMED:
            return MergeResult(int(rec["merged_version"]), rid, applied=False)

        manifest = core._read_manifest(ws)

        # 崩溃在“主线清单已提交、会审单未置 confirmed”窗口: 补完结案。
        committed_v = _find_review_commit(manifest, rec)
        if committed_v is not None:
            _finalize_confirmed(ws, rec, committed_v)
            return MergeResult(committed_v, rid, applied=True)

        if rec["status"] == REVIEW_STALE:
            raise ReviewStale(rid, rec.get("changed_rows", []))

        # 允许确认时一并提交裁决 (本临界区已持有会审锁, 直接在记录上应用,
        # 不能再调用会重复加锁的 resolve_review, 否则同进程跨 fd flock 自死锁)。
        if decisions is not None or row is not None:
            _apply_resolution(rec, decisions, row=row, choice=choice)
            _write_json_atomic(_review_path(ws, rid), rec)

        # 全部冲突必须已裁决。
        undecided = [
            int(it["row"])
            for it in rec["items"]
            if it["kind"] == KIND_CONFLICT and not it.get("decision")
        ]
        if undecided:
            raise ReviewIncomplete(
                "仍有 %d 个冲突行未裁决: %s" % (len(undecided), undecided[:20]),
                undecided,
            )

        # 出单后复查: 会审涉及的每一行在当前主线上的值必须与出单时一致。
        name_a, name_b = rec["name_a"], rec["name_b"]
        item_rows = [int(it["row"]) for it in rec["items"]]
        current = _main_row_pairs(
            ws, manifest, int(manifest["head"]), item_rows, name_a, name_b
        )
        changed: List[int] = []
        for it in rec["items"]:
            r = int(it["row"])
            if not _pairs_equal(current[r], it["main"]):
                changed.append(r)
        if changed:
            rec["status"] = REVIEW_STALE
            rec["changed_rows"] = changed
            rec["stale_reason"] = (
                "出单后主线行值发生变化; 单外更正不影响, 单内行变化则整单失效"
            )
            _write_json_atomic(_review_path(ws, rid), rec)
            raise ReviewStale(rid, changed)

        # 构造整单合并行 (按行号升序, 每行一对最终值)。
        rows: List[int] = []
        out_a: List[int] = []
        out_b: List[int] = []
        for it in sorted(rec["items"], key=lambda x: int(x["row"])):
            pa, pb = _chosen_pair(it)
            rows.append(int(it["row"]))
            out_a.append(pa)
            out_b.append(pb)

        version = int(manifest["next_version"])
        # WAL: 先把会审单置为 merging 并记录计划版本 (崩溃恢复据此对账)。
        rec["status"] = REVIEW_MERGING
        rec["merge_version"] = version
        _write_json_atomic(_review_path(ws, rid), rec)
        core._fault("review_wal")

        # 合并分段完整落盘 + 原子发布 (与普通更正同一不可变分段协议)。
        fname = "delta_%08d.h5" % version
        final_path = os.path.join(ws, core.DELTA_DIR, fname)
        tmp_path = os.path.join(ws, core.TMP_DIR, fname)
        seg_rows = np.asarray(rows, dtype=core.ROW_DTYPE)
        seg_a = np.asarray(out_a, dtype=core.DTYPE)
        seg_b = np.asarray(out_b, dtype=core.DTYPE)
        core._write_segment_file(
            tmp_path, final_path, seg_rows, seg_a, seg_b, name_a, name_b
        )
        core._fault("merge_renamed")  # 合并数据已发布, 清单未提交

        manifest["plan"].append(
            {
                "version": version,
                "path": os.path.join(core.DELTA_DIR, fname),
                "kind": "merge",
                "review": rid,
            }
        )
        manifest["head"] = version
        manifest["next_version"] = version + 1
        core._fault("merge_manifest_before")
        core._write_manifest(ws, manifest)
        core._fault("merge_committed")  # 合并已生效, 会审单尚未结案

        _finalize_confirmed(ws, rec, version)
        core._fault("merge_order_finalized")
        return MergeResult(version, rid, applied=True)


def confirm_review(
    workdir: str,
    review_id: str,
    decisions: Any = None,
    *,
    row: Optional[int] = None,
    choice: Any = None,
) -> int:
    """模块级确认: 打开一个短生命周期写进程完成合并 (无长驻写者时使用)。"""
    with core.Writer(workdir) as w:
        return w.confirm_review(review_id, decisions, row=row, choice=choice)


# --------------------------------------------------------------------------- #
# 整理保留集 / 崩溃恢复挂钩 (供 core.Writer 调用)
# --------------------------------------------------------------------------- #

def extra_retained_versions(workdir: str) -> set:
    """主线整理时除快照/视图/head 外还必须保留的主线版本。

    * 每个分支的共同版本 C: 分支重开与会审依赖 (虽分支目录内有自包含
      common.h5, 这里再钉一层, 保证旧读路径与对账也可解析);
    * 处于 merging 的会审单计划合并版本: 崩溃后同单再确认需要清单标记/文件。
    """
    retained: set = set()
    for meta in list_branches(workdir).values():
        with contextlib.suppress(Exception):
            retained.add(int(meta["base_version"]))
    rdir = os.path.join(workdir, REVIEW_DIR)
    if os.path.isdir(rdir):
        for name in os.listdir(rdir):
            if not (name.startswith("rv_") and name.endswith(".json")):
                continue
            try:
                rec = _read_json_file(os.path.join(rdir, name))
            except Exception:
                continue
            if rec.get("status") == REVIEW_MERGING:
                mv = rec.get("merge_version")
                if mv is not None:
                    retained.add(int(mv))
    return retained


def recover_branches(workdir: str) -> None:
    """写进程重开时清理分支/会审子系统的崩溃残留。

    * 没有 branch.json 的 branches/br_* 目录是建分支中途崩溃的未发布分支,
      整体回收 (调用方从未拿到标识);
    * 分支 deltas/ 中清单未引用的分段 (已发布但清单未提交的更正) 回收;
    * 清理各分支 views/ 中无 flock 持有者的注册;
    * 清扫所有 ``.tmp-*`` 原子写临时文件。
    """
    broot = os.path.join(workdir, BRANCH_DIR)
    if os.path.isdir(broot):
        for name in os.listdir(broot):
            bdir = os.path.join(broot, name)
            if not os.path.isdir(bdir):
                continue
            mp = os.path.join(bdir, BRANCH_MANIFEST)
            if not os.path.isfile(mp):
                shutil.rmtree(bdir, ignore_errors=True)
                continue
            try:
                meta = _read_json_file(mp)
            except Exception:
                continue
            referenced = {
                os.path.join(bdir, str(e.get("path", "")))
                for e in meta.get("plan", [])
                if e.get("path")
            }
            referenced.add(os.path.join(bdir, COMMON_DIR, COMMON_NAME))

            ddir = os.path.join(bdir, BRANCH_DELTA_DIR)
            if os.path.isdir(ddir):
                for fn in os.listdir(ddir):
                    p = os.path.join(ddir, fn)
                    if not os.path.isfile(p):
                        continue
                    if fn.startswith(".tmp-") or p not in referenced:
                        with contextlib.suppress(OSError):
                            os.unlink(p)
                core._fsync_dir(ddir)

            vdir = os.path.join(bdir, BRANCH_VIEW_DIR)
            if os.path.isdir(vdir):
                for fn in os.listdir(vdir):
                    p = os.path.join(vdir, fn)
                    if os.path.isfile(p) and not core._view_live(p):
                        with contextlib.suppress(OSError):
                            os.unlink(p)
                core._fsync_dir(vdir)

            for root, _dirs, files in os.walk(bdir):
                for fn in files:
                    if fn.startswith(".tmp-"):
                        with contextlib.suppress(OSError):
                            os.unlink(os.path.join(root, fn))

    rdir = os.path.join(workdir, REVIEW_DIR)
    if os.path.isdir(rdir):
        for fn in os.listdir(rdir):
            if fn.startswith(".tmp-"):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(rdir, fn))
        core._fsync_dir(rdir)
