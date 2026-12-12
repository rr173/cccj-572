"""长驻 labws.worker 子进程驱动。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np


class Proc:
    def __init__(self, env: dict | None = None):
        e = dict(os.environ)
        e["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if env:
            e.update(env)
        self.p = subprocess.Popen(
            [sys.executable, "-m", "labws.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=e,
            cwd="/",
            text=True,
            bufsize=1,
        )

    def send(self, obj: dict) -> dict:
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            err = self.p.stderr.read()
            raise RuntimeError("worker 提前退出\n%s" % err)
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError("worker 错误: %s" % resp)
        return resp

    def send_raw(self, obj: dict) -> dict:
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            err = self.p.stderr.read()
            raise RuntimeError("worker 提前退出\n%s" % err)
        return json.loads(line)

    def stop(self) -> None:
        try:
            self.send({"cmd": "exit"})
        except Exception:
            pass
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()

    def crash(self) -> None:
        """模拟进程崩溃 (SIGKILL, 无清理机会)。"""
        self.p.kill()
        self.p.wait()
        self.p = None

    def wait_dead(self, timeout: float = 10.0) -> int:
        rc = self.p.wait(timeout=timeout)
        self.p = None
        return rc


def write_arrays(tmp: str, tag: str, a: np.ndarray, b: np.ndarray) -> tuple[str, str]:
    pa = os.path.join(tmp, "%s.a.bin" % tag)
    pb = os.path.join(tmp, "%s.b.bin" % tag)
    a.astype(np.int32).tofile(pa)
    b.astype(np.int32).tofile(pb)
    return pa, pb


def read_out(prefix: str) -> tuple[np.ndarray, np.ndarray]:
    return np.fromfile(prefix + ".a", dtype=np.int32), np.fromfile(
        prefix + ".b", dtype=np.int32
    )


def wait_until(fn, timeout: float = 10.0, interval: float = 0.02):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            r = fn()
            if r:
                return r
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(interval)
    raise RuntimeError("等待条件超时: %s" % last)
