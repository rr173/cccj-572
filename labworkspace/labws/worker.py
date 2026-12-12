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
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from . import core


def _load_int32(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.int32)


def main() -> int:
    writer = None
    view = None
    workdir = None

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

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
                send(
                    {
                        "ok": True,
                        "sum_a": int(a.astype(np.int64).sum()),
                        "sum_b": int(b.astype(np.int64).sum()),
                        "sha": hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
                    }
                )
            elif cmd == "view_close":
                view.close()
                view = None
                send({"ok": True})
            elif cmd == "version":
                send({"ok": True, "version": core._read_manifest(workdir)["head"]})
            elif cmd == "size":
                send({"ok": True, "size": core.workspace_size(workdir)})
            elif cmd == "exit":
                send({"ok": True})
                break
            else:
                send({"ok": False, "error": "unknown cmd %s" % cmd})
        except core.WorkspaceLocked as exc:
            send({"ok": False, "locked": True, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - 测试驱动需要完整错误
            send({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})

    if view is not None:
        view.close()
    if writer is not None:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
