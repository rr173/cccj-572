"""labws.worker — 长驻进程 CLI, 用于多进程 / 崩溃恢复测试。

协议: 每行一个 JSON 请求写在 stdin, 每行一个 JSON 应答写到 stdout。
数组通过临时二进制文件传递 (int32 原生字节序), 避免大数组走 JSON。

请求::

    {"cmd": "writer_open", "workdir": "...", "blocking": false?}
    {"cmd": "correct", "lo": .., "hi": .., "a_file": "...", "b_file": "..."}
    {"cmd": "snapshot"}                 -> {"sid": ...}
    {"cmd": "release", "sid": ...}
    {"cmd": "compact"}
    {"cmd": "writer_close"}
    {"cmd": "view_open", "workdir": ..., "snapshot": ...?}
    {"cmd": "view_read", "lo": .., "hi": .., "out": "<前缀>"}
        -> 写 <前缀>.a / <前缀>.b (int32 原始字节), 应答含校验和
    {"cmd": "view_close"}
    {"cmd": "version"}                  -> 当前 head
    {"cmd": "exit"}

试改分支 / 会审合并::

    {"cmd": "branch_create", "snapshot": sid? | "version": v? | "name": ...?}
        -> {"branch_id": ..., "base_version": ..., "version": 0}
    {"cmd": "branch_open", "branch_id": ...}
    {"cmd": "branch_list"}
    {"cmd": "branch_info"}                          # 当前分支
    {"cmd": "branch_correct", "lo", "hi", "a_file", "b_file", "branch_id"?}
        -> {"version": 分支新版本}
    {"cmd": "branch_close"}
    {"cmd": "branch_view_open", "branch_id"? , "version"?} -> {"version": ...}
    {"cmd": "branch_view_read", "lo", "hi", "out"}
    {"cmd": "branch_view_close"}
    {"cmd": "review_submit", "branch_id"?}          -> {"rid": ..., "order": {...}}
    {"cmd": "review_list", "branch_id"?}
    {"cmd": "review_get", "rid"}                    -> {"order": {...}}
    {"cmd": "review_resolve", "rid", "decisions": {row: "main"|"branch", ...}
        或 {"rid", "row": r, "choice": "main"|"branch"}}
    {"cmd": "review_confirm", "rid"? , "decisions"?} -> {"version": 主线版本}
        失败时应答带 stale=true / incomplete=true 及明细

命令名也接受常见别名 (create_branch / bview_open / submit_review /
resolve_review / confirm_review / merge_review 等)。
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from . import core
from . import branch as _branch


def _load_int32(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.int32)


def _read_checksum(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "sum_a": int(a.astype(np.int64).sum()),
        "sum_b": int(b.astype(np.int64).sum()),
        "sha": hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
    }


def main() -> int:
    writer = None
    view = None
    bview = None
    branch = None
    review_rid = None
    workdir = None

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    def current_branch_id(req: dict):
        bid = req.get("branch_id") or req.get("bid")
        if bid:
            return bid
        if branch is not None:
            return branch.id
        raise core.WorkspaceError("需要 branch_id (且当前没有已打开的分支)")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        try:
            if cmd == "writer_open":
                workdir = req["workdir"]
                writer = core.Writer(workdir, blocking=req.get("blocking", True))
                send({"ok": True})
            elif cmd == "correct":
                a = _load_int32(req["a_file"])
                b = _load_int32(req["b_file"])
                v = writer.correct(int(req["lo"]), int(req["hi"]), a, b)
                send({"ok": True, "version": v})
            elif cmd == "snapshot":
                sid = writer.save_snapshot()
                send({"ok": True, "sid": sid})
            elif cmd == "save_snapshot":
                # 复核进程也能保存: {"version": 可选, 否则用当前 head}
                if "version" in req:
                    sid = core.save_snapshot(workdir, int(req["version"]))
                else:
                    sid = core.save_snapshot(workdir)
                send({"ok": True, "sid": sid})
            elif cmd == "view_snapshot":
                sid = view.save_snapshot()
                send({"ok": True, "sid": sid})
            elif cmd == "release":
                writer.release_snapshot(req["sid"])
                send({"ok": True})
            elif cmd == "release_snapshot":
                core.release_snapshot(workdir, req["sid"])
                send({"ok": True})
            elif cmd == "compact":
                writer.compact()
                send({"ok": True})
            elif cmd == "writer_close":
                writer.close()
                writer = None
                send({"ok": True})
            elif cmd == "view_open":
                workdir = req["workdir"]
                view = core.open_view(workdir, req.get("snapshot"))
                send({"ok": True, "version": view.version})
            elif cmd == "view_read":
                lo, hi = int(req["lo"]), int(req["hi"])
                a, b = view.read(lo, hi)
                a.tofile(req["out"] + ".a")
                b.tofile(req["out"] + ".b")
                send({"ok": True, **_read_checksum(a, b)})
            elif cmd == "view_close":
                view.close()
                view = None
                send({"ok": True})
            elif cmd == "version":
                send({"ok": True, "version": core._read_manifest(workdir)["head"]})
            elif cmd == "size":
                send({"ok": True, "size": core.workspace_size(workdir)})
            # ---- 试改分支 -------------------------------------------------- #
            elif cmd in ("branch_create", "create_branch", "new_branch",
                         "branch_new", "make_branch", "branch_from_snapshot"):
                kw = {}
                if req.get("snapshot") is not None:
                    kw["snapshot"] = req["snapshot"]
                if req.get("version") is not None:
                    kw["version"] = int(req["version"])
                if req.get("name") is not None:
                    kw["name"] = req["name"]
                branch = writer.create_branch(**kw)
                review_rid = None
                send({
                    "ok": True,
                    "branch_id": branch.id,
                    "base_version": branch.base_version,
                    "version": branch.version,
                    "state": branch.state,
                })
            elif cmd in ("branch_open", "open_branch", "branch_reopen"):
                branch = writer.open_branch(req["branch_id"] or req.get("bid"))
                review_rid = None
                send({
                    "ok": True,
                    "branch_id": branch.id,
                    "base_version": branch.base_version,
                    "version": branch.version,
                    "state": branch.state,
                })
            elif cmd in ("branch_list", "list_branches"):
                send({"ok": True, "branches": writer.list_branches()})
            elif cmd in ("branch_info", "branch_meta"):
                bid = current_branch_id(req)
                meta = writer.open_branch(bid).meta if not (
                    branch is not None and branch.id == bid
                ) else branch.meta
                send({"ok": True, "branch": meta})
            elif cmd in ("branch_correct", "branch_correct_interval",
                         "branch_update"):
                bid = current_branch_id(req)
                a = _load_int32(req["a_file"])
                b = _load_int32(req["b_file"])
                v = writer.branch_correct(
                    bid, int(req["lo"]), int(req["hi"]), a, b
                )
                if branch is not None and branch.id == bid:
                    pass
                send({"ok": True, "version": v})
            elif cmd in ("branch_close", "close_branch"):
                if branch is not None:
                    branch.close()
                    branch = None
                send({"ok": True})
            elif cmd in ("branch_view_open", "bview_open", "open_branch_view",
                         "branch_view"):
                wd = req.get("workdir") or workdir
                if req.get("workdir"):
                    workdir = req["workdir"]
                bid = current_branch_id(req) if writer is not None else req.get("branch_id") or req.get("bid")
                if not bid:
                    raise core.WorkspaceError("需要 branch_id")
                version = None if req.get("version") is None else int(req["version"])
                if writer is not None:
                    bview = writer.open_branch_view(bid, version)
                else:
                    # 复核进程无需写者锁即可持有分支固定视图。
                    bview = _branch.open_branch_view(wd, bid, version)
                send({"ok": True, "version": bview.version, "branch_id": bid})
            elif cmd in ("branch_view_read", "bview_read"):
                if bview is None:
                    raise core.WorkspaceError("尚未打开分支视图")
                lo, hi = int(req["lo"]), int(req["hi"])
                a, b = bview.read(lo, hi)
                a.tofile(req["out"] + ".a")
                b.tofile(req["out"] + ".b")
                send({"ok": True, **_read_checksum(a, b)})
            elif cmd in ("branch_view_close", "bview_close"):
                if bview is not None:
                    bview.close()
                    bview = None
                send({"ok": True})
            # ---- 会审单 ---------------------------------------------------- #
            elif cmd in ("review_submit", "submit_review",
                          "branch_submit_review", "create_review",
                          "branch_submit", "branch_review",
                          "issue_review", "review_issue"):
                bid = current_branch_id(req)
                order = writer.submit_branch_review(bid)
                review_rid = order.id
                send({"ok": True, "rid": order.id, "review_id": order.id,
                      "order": order.to_dict()})
            elif cmd in ("review_list", "list_reviews", "reviews_list"):
                bid = req.get("branch_id") or req.get("bid")
                if writer is not None:
                    orders = writer.list_reviews(bid)
                else:
                    orders = _branch.list_reviews(workdir or req.get("workdir"), bid)
                send({"ok": True, "reviews": [o.to_dict() for o in orders]})
            elif cmd in ("review_get", "get_review", "review_retrieve"):
                rid = req.get("rid") or req.get("review_id") or review_rid
                if writer is not None:
                    order = writer.get_review(rid)
                else:
                    order = _branch.get_review(workdir or req.get("workdir"), rid)
                send({"ok": True, "rid": order.id, "order": order.to_dict()})
            elif cmd in ("review_resolve", "resolve_review", "resolve_conflicts",
                         "review_decide", "decide_review", "decide"):
                rid = req.get("rid") or req.get("review_id") or review_rid
                kwargs = {}
                if "decisions" in req:
                    kwargs["decisions"] = req["decisions"]
                if "row" in req:
                    kwargs["row"] = int(req["row"])
                if "choice" in req:
                    kwargs["choice"] = req["choice"]
                if writer is not None:
                    order = writer.resolve_review(rid, **kwargs)
                else:
                    rec = _branch.resolve_review(
                        workdir or req.get("workdir"), rid, **kwargs
                    )
                    order = _branch.ReviewOrder(workdir or req.get("workdir"), rec)
                review_rid = order.id
                send({"ok": True, "rid": order.id, "order": order.to_dict(),
                      "conflicts": [it for it in order.conflicts]})
            elif cmd in ("review_confirm", "confirm_review", "merge_review",
                          "approve_review", "confirm", "review_merge", "merge"):
                rid = req.get("rid") or req.get("review_id") or review_rid
                kwargs = {}
                if "decisions" in req:
                    kwargs["decisions"] = req["decisions"]
                if "row" in req:
                    kwargs["row"] = int(req["row"])
                if "choice" in req:
                    kwargs["choice"] = req["choice"]
                if writer is not None:
                    v = writer.confirm_review(rid, **kwargs)
                    order = writer.get_review(rid)
                else:
                    v = _branch.confirm_review(
                        workdir or req.get("workdir"), rid, **kwargs
                    )
                    order = _branch.get_review(workdir or req.get("workdir"), rid)
                send({"ok": True, "version": v, "merged_version": v,
                      "rid": rid, "order": order.to_dict()})
            elif cmd == "exit":
                send({"ok": True})
                break
            else:
                send({"ok": False, "error": "unknown cmd %s" % cmd})
        except _branch.ReviewStale as exc:
            send({"ok": False, "stale": True, "review_id": exc.review_id,
                  "changed_rows": exc.changed_rows,
                  "error": "%s: %s" % (type(exc).__name__, exc)})
        except _branch.ReviewIncomplete as exc:
            send({"ok": False, "incomplete": True,
                  "undecided_rows": exc.undecided_rows,
                  "error": "%s: %s" % (type(exc).__name__, exc)})
        except core.WorkspaceLocked as exc:
            send({"ok": False, "locked": True, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - 测试驱动需要完整错误
            send({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})

    if bview is not None:
        bview.close()
    if view is not None:
        view.close()
    if writer is not None:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
