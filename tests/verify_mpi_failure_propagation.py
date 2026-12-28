#!/usr/bin/env python3
"""步进中的本地异常必须让整个多 rank 作业以非零码退出。

以 mpiexec -n 2 拉起 `MpiFailurePropagation.RankThrowsInStepAbortsJob` 的
子进程模式：rank 1 的观察器在第一步抛异常，rank 0 正常步进并进入集合通信。
若异常只在本 rank 传播，rank 0 会停在归约或收尾 barrier 上直到超时——这正是
本门禁要拦住的挂起；正确行为是作业在很短时间内以非零码整体退出。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

CHILD_ROLE_ENV = "OPENCAL_TEST_CRASH_ROLE"
TEST_FILTER = "MpiFailurePropagation.RankThrowsInStepAbortsJob"
TIMEOUT_SECONDS = 60


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: verify_mpi_failure_propagation.py <opencal_tests> <mpiexec>", file=sys.stderr)
        return 2
    tests_exe = Path(sys.argv[1])
    mpiexec = sys.argv[2]

    env = os.environ.copy()
    env[CHILD_ROLE_ENV] = "child"
    command = [
        mpiexec, "-n", "2", str(tests_exe),
        f"--gtest_filter={TEST_FILTER}", "--gtest_color=no",
    ]
    started = time.time()
    try:
        proc = subprocess.run(
            command, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        print(
            f"FAIL: 作业在 {TIMEOUT_SECONDS}s 内没有退出；异常没有传播到其余 rank，"
            "它们卡在集合通信或收尾 barrier 上",
            file=sys.stderr,
        )
        return 1

    elapsed = time.time() - started
    if proc.returncode == 0:
        print("FAIL: 作业以退出码 0 结束，步进中的异常没有让作业失败", file=sys.stderr)
        print((proc.stdout + proc.stderr)[-2000:], file=sys.stderr)
        return 1
    print(f"PASS: 作业在 {elapsed:.1f}s 内以非零码 {proc.returncode} 整体退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
