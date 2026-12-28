#!/usr/bin/env python3
"""重构基线安全网：运行固定算例并校验内区 FieldSnapshot 的逐位一致性。

对每个固定算例分别以 1 个和 4 个 MPI rank 运行，加载最终步 FieldSnapshot
的内区（裁掉块重叠 halo 后的全局数组），按 IEEE-754 位模式比较两种分解的
结果，并输出每个运行的内区规范序列化 SHA256。默认与 tools/baseline_hashes.json
中记录的基线哈希及 tools/baseline_reference.xz 中压缩保存的参考内区数组比对，
这样干净检出也能定位首个不同字段、节点与分量；只有显式传入 --update-baseline
时才改写基线。

Usage:
    python tools/refactor_baseline.py
    python tools/refactor_baseline.py --update-baseline
    python tools/refactor_baseline.py --timings
    python tools/refactor_baseline.py --case pdf_cavity_3d_d3q19
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from array import array as double_array
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import verify  # noqa: E402

BASELINE_PATH = TOOLS_DIR / "baseline_hashes.json"
REFERENCE_PATH = TOOLS_DIR / "baseline_reference.xz"
CACHE_ROOT = ROOT / ".cache" / "refactor_baseline"
BASELINE_FORMAT = "opencal-refactor-baseline-v1"
REFERENCE_FORMAT = "opencal-refactor-reference-v1"
REFERENCE_MAGIC = b"OCALREF1"
DEFAULT_BUILD_DIR = ROOT / "build" / "cpu-release"
MPIEXEC_ENV = "OPENCAL_MPIEXEC"
PHYSICS_PATHS = [
    "include",
    "src",
    "examples",
    "tests",
    "schema",
    "CMakeLists.txt",
    "CMakePresets.json",
]


class BaselineError(RuntimeError):
    """基线运行、快照解析或基线比对无法继续。"""


# 每个算例的步数、覆盖项与期望字段都在这里固定下来。覆盖项显式关闭收敛
# 判据并统一为单线程 CPU 后端：基线只衡量数值路径本身，不能因为自动提前
# 收敛、线程调度或 GPU 驱动差异改变步数与归约顺序。
CASES = [
    {
        "name": "pdf_cavity_3d_d3q19",
        "config": "examples/flow/cavity_3d_re100.yaml",
        "steps": 50,
        "fields": ["Velocity_0", "Velocity_1", "Velocity_2", "rho"],
        "overrides": {
            "Domain.Resolution": 16,
            "Physics.Lattice": "D3Q19",
            "Physics.Dynamics": "BGK",
            "Execution.Backend": "CpuOmp",
            "Execution.Threads": 1,
            "Execution.MaxSteps": 50,
            "Execution.Convergence.Enabled": False,
            "Execution.Observers[0].interval": 50,
        },
        "enforce_rank_parity": True,
    },
    {
        "name": "moment_tgv_3d_d3q19",
        "config": "examples/flow/tgv_3d_re2000.yaml",
        "steps": 50,
        "fields": [
            "Velocity_0",
            "Velocity_1",
            "Velocity_2",
            "pi_xx",
            "pi_xy",
            "pi_xz",
            "pi_yy",
            "pi_yz",
            "pi_zz",
            "rho",
        ],
        "overrides": {
            "Domain.Resolution": 16,
            "Physics.Representation": "Moment",
            "Physics.Lattice": "D3Q19",
            "Physics.Dynamics": "CentralMoment",
            "Physics.Re": 100.0,
            "Physics.LatticeVelocity": 0.05,
            "InitialCondition.u0": 0.05,
            "Execution.Backend": "CpuOmp",
            "Execution.Threads": 1,
            "Execution.MaxSteps": 50,
            "Execution.Observers[0].interval": 50,
            "Execution.Observers[1].interval": 1000000,
            "Execution.Observers[2].interval": 1000000,
        },
        "enforce_rank_parity": True,
    },
    {
        "name": "thermal_convection_2d",
        "config": "examples/thermal/rayleigh_benard_2d_ra1e5.yaml",
        "steps": 50,
        "fields": ["Velocity_0", "Velocity_1", "Velocity_2", "rho", "value"],
        "overrides": {
            "Domain.Resolution": 8,
            "Execution.Backend": "CpuOmp",
            "Execution.Threads": 1,
            "Execution.MaxSteps": 50,
            "Execution.Convergence.Enabled": False,
            "Execution.Observers[0].interval": 50,
            "Execution.Observers[1].interval": 1000000,
            "Execution.Observers[2].interval": 1000000,
        },
        # 当前温度初值按块内节点顺序从固定种子的伪随机序列取扰动，同一全局
        # 节点在单块与多块分解下会拿到不同的扰动值，两种分解的温度场因此不
        # 逐位相同。这里仍执行对比并打印首个差异节点，但把该已知差异作为
        # 信息输出；精确的数值变化由两套分解各自的基线哈希锁定。
        "enforce_rank_parity": True,
    },
]

RUN_SPECS = [
    ("rank1", 1, (1, 1, 1)),
    ("rank4", 4, (2, 2, 1)),
]


# ── 进程内存采样 ────────────────────────────────────────────────────

if os.name == "nt":
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class _ProcessEntry32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.Process32FirstW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessEntry32),
    ]
    _kernel32.Process32FirstW.restype = wintypes.BOOL
    _kernel32.Process32NextW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessEntry32),
    ]
    _kernel32.Process32NextW.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


def _process_tree_working_set(root_pid: int) -> int:
    """返回 root_pid 及其全部后代进程当前工作集字节数之和。

    MPI 启动器会再派生每个 rank 的子进程，只查启动器自身会漏掉真正占内存
    的计算进程，因此按父子关系展开整棵树后累加。轮询采样只能近似峰值，
    但不需要额外权限或第三方库，足以发现数量级变化。
    """
    if os.name != "nt":
        return 0
    process_flag_query_limited_information = 0x1000
    th32cs_snapprocess = 0x2
    invalid_handle = ctypes.c_void_p(-1).value
    snapshot = _kernel32.CreateToolhelp32Snapshot(th32cs_snapprocess, 0)
    if snapshot in (0, None, invalid_handle):
        return 0
    parents: dict[int, int] = {}
    try:
        entry = _ProcessEntry32()
        entry.dwSize = ctypes.sizeof(entry)
        ok = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snapshot)

    descendants = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, parent in parents.items():
            if parent in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True

    total = 0
    for pid in descendants:
        handle = _kernel32.OpenProcess(
            process_flag_query_limited_information, False, pid
        )
        if not handle:
            continue
        try:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if _psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                total += int(counters.WorkingSetSize)
        finally:
            _kernel32.CloseHandle(handle)
    return total


# ── 快照序列化与逐位比较 ────────────────────────────────────────────


def _little_endian_doubles(values: double_array) -> bytes:
    """把双精度数组转换成固定的低字节序字节串。

    规范哈希必须跨机器可复现，直接对数组原始字节做哈希会在大端平台上
    得到不同结果，因此统一转换成小端序。
    """
    if sys.byteorder == "little":
        return values.tobytes()
    copy = double_array("d", values)
    copy.byteswap()
    return copy.tobytes()


def snapshot_digests(
    snapshot: verify.FieldSnapshot,
) -> tuple[str, dict[str, str]]:
    """计算内区快照的整体 SHA256 与逐字段 SHA256。

    字段按名称排序、名称与负载都带长度前缀，避免不同字段顺序或拼接边界
    产生相同字节流；步号与全局维度也计入整体哈希，防止不同步的快照被
    当成同一基线。
    """
    hasher = hashlib.sha256()
    hasher.update(f"opencal-inner-v1\0{snapshot.step}\0".encode("ascii"))
    hasher.update(struct.pack("<3q", *snapshot.dims))
    field_hashes: dict[str, str] = {}
    for name in sorted(snapshot.fields):
        payload = _little_endian_doubles(snapshot.fields[name])
        encoded_name = name.encode("utf-8")
        hasher.update(struct.pack("<I", len(encoded_name)))
        hasher.update(encoded_name)
        hasher.update(struct.pack("<Q", len(payload)))
        hasher.update(payload)
        field_hashes[name] = hashlib.sha256(payload).hexdigest()
    return hasher.hexdigest(), field_hashes


def _component_of(field_name: str) -> int | None:
    match = re.match(r"^(.*)_(\d+)$", field_name)
    if match is None:
        return None
    return int(match.group(2))


def first_difference(
    reference: verify.FieldSnapshot,
    candidate: verify.FieldSnapshot,
) -> dict | None:
    """返回两个内区快照的首个位级差异，完全相同则返回 None。

    比较使用 IEEE-754 位模式而不是浮点相等：NaN 与自身不等、-0.0 与 0.0
    浮点相等但位模式不同，重构对拍必须把这两种情况都视为差异。
    """
    if reference.dims != candidate.dims:
        return {
            "kind": "dims",
            "reference": list(reference.dims),
            "candidate": list(candidate.dims),
        }
    if set(reference.fields) != set(candidate.fields):
        return {
            "kind": "fields",
            "reference": sorted(reference.fields),
            "candidate": sorted(candidate.fields),
        }
    nx, ny, nz = reference.dims
    for name in sorted(reference.fields):
        ref_values = reference.fields[name]
        cand_values = candidate.fields[name]
        if len(ref_values) != len(cand_values):
            return {
                "kind": "length",
                "field": name,
                "reference": len(ref_values),
                "candidate": len(cand_values),
            }
        if ref_values.tobytes() == cand_values.tobytes():
            continue
        for index, (ref_value, cand_value) in enumerate(
            zip(ref_values, cand_values)
        ):
            if struct.pack("<d", ref_value) != struct.pack("<d", cand_value):
                return {
                    "kind": "value",
                    "field": name,
                    "component": _component_of(name),
                    "index": index,
                    "node": [
                        index % nx,
                        (index // nx) % ny,
                        index // (nx * ny),
                    ],
                    "reference_value": ref_value,
                    "candidate_value": cand_value,
                    "reference_bits": struct.pack("<d", ref_value).hex(),
                    "candidate_bits": struct.pack("<d", cand_value).hex(),
                }
    return None


def format_difference(diff: dict) -> str:
    if diff["kind"] == "value":
        component = diff["component"]
        component_text = "none" if component is None else str(component)
        return (
            f"field={diff['field']} component={component_text} "
            f"index={diff['index']} node={tuple(diff['node'])} "
            f"reference={diff['reference_value']!r} ({diff['reference_bits']}) "
            f"candidate={diff['candidate_value']!r} ({diff['candidate_bits']})"
        )
    return f"{diff['kind']} mismatch: {diff}"


# ── 参考快照存取与基线文件原子替换 ──────────────────────────────────


def encode_reference(
    snapshots: dict[str, dict[str, verify.FieldSnapshot]]
) -> bytes:
    """把各算例各分解的内区数组编码为压缩参考数据。

    参考数组用于在不依赖本地缓存的情况下定位首个差异节点；双精度数组用
    xz 压缩后体积远小于原始字节，适合随仓库提交。字段按名称排序、数组统一
    为小端序，保证同一份数值内容在不同平台得到相同字节。
    """
    metadata = {"format": REFERENCE_FORMAT, "cases": {}}
    chunks: list[bytes] = []
    for case_name in sorted(snapshots):
        runs_metadata: dict[str, dict] = {}
        for run_key in sorted(snapshots[case_name]):
            snapshot = snapshots[case_name][run_key]
            names = sorted(snapshot.fields)
            runs_metadata[run_key] = {
                "step": snapshot.step,
                "dims": list(snapshot.dims),
                "halo": list(snapshot.halo),
                "fields": names,
            }
            for name in names:
                chunks.append(_little_endian_doubles(snapshot.fields[name]))
        metadata["cases"][case_name] = {"runs": runs_metadata}
    meta_bytes = json.dumps(
        metadata, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    payload = (
        REFERENCE_MAGIC
        + struct.pack("<I", len(meta_bytes))
        + meta_bytes
        + b"".join(chunks)
    )
    return lzma.compress(payload, preset=9)


def decode_reference(
    compressed: bytes, source: Path
) -> dict[str, dict[str, verify.FieldSnapshot]]:
    try:
        payload = lzma.decompress(compressed)
    except lzma.LZMAError as error:
        raise BaselineError(f"参考快照文件 {source} 解压失败：{error}") from None
    header_size = len(REFERENCE_MAGIC) + 4
    if (
        len(payload) < header_size
        or payload[: len(REFERENCE_MAGIC)] != REFERENCE_MAGIC
    ):
        raise BaselineError(f"参考快照文件 {source} 的魔数或头部不完整")
    meta_length = struct.unpack_from("<I", payload, len(REFERENCE_MAGIC))[0]
    offset = header_size
    if offset + meta_length > len(payload):
        raise BaselineError(f"参考快照文件 {source} 的元数据长度越界")
    try:
        metadata = json.loads(
            payload[offset : offset + meta_length].decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BaselineError(f"参考快照文件 {source} 的元数据损坏：{error}") from None
    if metadata.get("format") != REFERENCE_FORMAT:
        raise BaselineError(
            f"参考快照文件 {source} 的格式 {metadata.get('format')!r} 不受支持"
        )
    offset += meta_length
    snapshots: dict[str, dict[str, verify.FieldSnapshot]] = {}
    for case_name in sorted(metadata.get("cases") or {}):
        runs = (metadata["cases"][case_name] or {}).get("runs") or {}
        snapshots[case_name] = {}
        for run_key in sorted(runs):
            info = runs[run_key]
            dims = tuple(int(value) for value in info["dims"])
            total_nodes = dims[0] * dims[1] * dims[2]
            fields: dict[str, double_array] = {}
            for name in info["fields"]:
                byte_count = total_nodes * 8
                chunk = payload[offset : offset + byte_count]
                offset += byte_count
                if len(chunk) != byte_count:
                    raise BaselineError(
                        f"参考快照文件 {source} 在 {case_name}/{run_key}/{name} 处数据不足"
                    )
                values = double_array("d")
                values.frombytes(chunk)
                if sys.byteorder != "little":
                    values.byteswap()
                fields[name] = values
            snapshots[case_name][run_key] = verify.FieldSnapshot(
                step=int(info["step"]),
                piece_count=0,
                dims=(dims[0], dims[1], dims[2]),
                halo=tuple(int(value) for value in info["halo"]),
                fields=fields,
                piece_ranks=set(),
                piece_blocks_by_rank={},
            )
    if offset != len(payload):
        raise BaselineError(f"参考快照文件 {source} 含有多余字节")
    return snapshots


def load_reference() -> dict[str, dict[str, verify.FieldSnapshot]]:
    if not REFERENCE_PATH.exists():
        raise BaselineError(
            f"缺少参考快照文件 {REFERENCE_PATH}；先显式运行 --update-baseline"
        )
    try:
        compressed = REFERENCE_PATH.read_bytes()
    except OSError as error:
        raise BaselineError(f"读取参考快照文件失败：{error}") from None
    return decode_reference(compressed, REFERENCE_PATH)


def _atomic_write_files(entries: list[tuple[Path, bytes]]) -> None:
    """先把全部产物写入同目录临时文件，再逐个原子替换目标文件。

    基线的哈希清单与参考数组必须保持一致；若任一临时写入或替换失败，就
    回滚已经替换的目标并删除临时文件，避免留下新旧混合的基线状态。
    """
    backups: dict[Path, bytes | None] = {}
    temp_paths: list[tuple[Path, Path]] = []
    try:
        try:
            for target, data in entries:
                backups[target] = target.read_bytes() if target.exists() else None
                temporary = target.with_name(target.name + ".tmp")
                temp_paths.append((target, temporary))
                temporary.write_bytes(data)
            replaced: list[Path] = []
            try:
                for target, temporary in temp_paths:
                    os.replace(temporary, target)
                    replaced.append(target)
            except BaseException:
                for target in replaced:
                    original = backups[target]
                    if original is None:
                        target.unlink(missing_ok=True)
                    else:
                        target.write_bytes(original)
                raise
        except OSError as error:
            raise BaselineError(f"写入基线文件失败，已回滚：{error}") from None
    finally:
        for _target, temporary in temp_paths:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


# ── 运行与结果收集 ──────────────────────────────────────────────────


def _resolve_mpiexec(explicit: str | None) -> str:
    """定位 MPI 启动器：命令行参数 > 环境变量 OPENCAL_MPIEXEC > PATH 查找。"""
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise BaselineError(f"找不到 MPI 启动器 {path}")
        return str(path)
    from_env = os.environ.get(MPIEXEC_ENV)
    if from_env:
        path = Path(from_env)
        if not path.exists():
            raise BaselineError(f"{MPIEXEC_ENV} 指向的 MPI 启动器不存在：{path}")
        return str(path)
    found = shutil.which("mpiexec") or shutil.which("mpirun")
    if found is None:
        raise BaselineError(
            "找不到 mpiexec/mpirun，无法运行多 rank 基线；用 --mpiexec 或环境变量 "
            f"{MPIEXEC_ENV} 指定路径")
    return found


def _run_process(
    command: list[str], timeout: float, sample_memory: bool
) -> tuple[str, float, int]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    peak_bytes = 0
    while True:
        if sample_memory:
            peak_bytes = max(peak_bytes, _process_tree_working_set(process.pid))
        try:
            output, _ = process.communicate(timeout=0.02)
            break
        except subprocess.TimeoutExpired:
            if time.perf_counter() - started > timeout:
                process.kill()
                output, _ = process.communicate()
                raise BaselineError(
                    f"命令超过 {timeout:.0f}s 未结束: {' '.join(command)}"
                ) from None
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        tail = "\n".join(output.splitlines()[-12:])
        raise BaselineError(
            f"命令退出码 {process.returncode}: {' '.join(command)}\n{tail}"
        )
    return output, elapsed, peak_bytes


def run_case_variant(
    case: dict,
    run_key: str,
    ranks: int,
    blocks: tuple[int, int, int],
    executable: Path,
    mpiexec: str,
    timeout: float,
    sample_memory: bool,
) -> dict:
    case_name = case["name"]
    output_dir = CACHE_ROOT / "runs" / case_name / run_key
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(case["overrides"])
    for axis, count in enumerate(blocks):
        overrides[f"Domain.Decomposition.Blocks[{axis}]"] = count
    command = [mpiexec, "-n", str(ranks), str(executable)]
    command += ["--config", str(ROOT / case["config"])]
    command += ["--output-dir", str(output_dir)]
    for key, value in overrides.items():
        command += ["--set", f"{key}={verify.format_override(value)}"]

    output, elapsed, peak_bytes = _run_process(command, timeout, sample_memory)
    total_blocks = blocks[0] * blocks[1] * blocks[2]
    if ranks > 1 or total_blocks > 1:
        reported, owns, _ = verify.parse_mpi_layout(output)
        if reported != ranks:
            raise BaselineError(
                f"{case_name}/{run_key} 报告 {reported} 个 rank，期望 {ranks}"
            )
        expected_ranks = set(range(ranks))
        if set(owns) != expected_ranks:
            raise BaselineError(
                f"{case_name}/{run_key} 的块布局只覆盖 rank {sorted(owns)}，"
                f"期望 {sorted(expected_ranks)}"
            )
        if total_blocks % ranks != 0:
            raise BaselineError(
                f"{case_name}/{run_key} 的 {total_blocks} 个块无法均分到 {ranks} 个 rank"
            )
        expected_per_rank = total_blocks // ranks
        wrong = {
            rank: count
            for rank, count in owns.items()
            if count != expected_per_rank
        }
        if wrong:
            raise BaselineError(
                f"{case_name}/{run_key} 每 rank 块数不符：期望 {expected_per_rank}，"
                f"实际 {wrong}"
            )

    require_pi = "pi_xx" in case["fields"]
    snapshot = verify.load_field_snapshot(output_dir, require_pi=require_pi)
    verify.assert_snapshot_pieces(
        snapshot, ranks, total_blocks, f"{case_name}/{run_key}"
    )
    if snapshot.step != case["steps"]:
        raise BaselineError(
            f"{case_name}/{run_key} 的快照步号是 {snapshot.step}，"
            f"期望 {case['steps']}"
        )
    actual_fields = set(snapshot.fields)
    expected_fields = set(case["fields"])
    if actual_fields != expected_fields:
        raise BaselineError(
            f"{case_name}/{run_key} 的快照字段与固定清单不一致："
            f"缺失 {sorted(expected_fields - actual_fields)}，"
            f"多出 {sorted(actual_fields - expected_fields)}"
        )

    digest, field_hashes = snapshot_digests(snapshot)
    return {
        "run_key": run_key,
        "ranks": ranks,
        "blocks": list(blocks),
        "step": snapshot.step,
        "dims": list(snapshot.dims),
        "halo": list(snapshot.halo),
        "sha256": digest,
        "field_sha256": field_hashes,
        "snapshot": snapshot,
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_bytes,
    }


def _baseline_entry(result: dict) -> dict:
    return {
        "ranks": result["ranks"],
        "blocks": result["blocks"],
        "step": result["step"],
        "dims": result["dims"],
        "halo": result["halo"],
        "sha256": result["sha256"],
        "field_sha256": result["field_sha256"],
    }


def _check_physics_tree_clean() -> None:
    """更新基线前确认物理/数值源码没有未提交改动。

    基线代表当前提交的数值行为；在物理代码有改动时重写基线会把回归直接
    固化成新的期望值，因此这里拒绝更新并提示先提交或还原改动。
    """
    command = ["git", "status", "--porcelain", "--"] + PHYSICS_PATHS
    try:
        proc = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        raise BaselineError(f"无法执行 git 检查物理源码状态：{error}") from None
    if proc.returncode != 0:
        raise BaselineError(f"git 状态检查失败：{proc.stderr.strip()}")
    if proc.stdout.strip():
        raise BaselineError(
            "物理/数值源码存在未提交改动，拒绝更新基线：\n" + proc.stdout.strip()
        )


def _print_timing(result: dict) -> None:
    peak = result["peak_memory_bytes"]
    if peak > 0:
        memory_text = f"{peak / (1024.0 * 1024.0):.1f} MiB"
    else:
        memory_text = "n/a"
    print(
        f"    {result['run_key']}: wall={result['elapsed_seconds']:.3f}s "
        f"peak_memory={memory_text}"
    )


def _compare_rank_parity(
    case: dict, results: dict[str, dict]
) -> tuple[bool, dict | None]:
    reference = results["rank1"]["snapshot"]
    candidate = results["rank4"]["snapshot"]
    diff = first_difference(reference, candidate)
    return diff is None, diff


def _check_against_baseline(
    case: dict,
    results: dict[str, dict],
    baseline: dict,
    reference_snapshots: dict[str, dict[str, verify.FieldSnapshot]],
) -> list[str]:
    case_name = case["name"]
    baseline_case = (baseline.get("cases") or {}).get(case_name)
    if baseline_case is None:
        return [f"{case_name}: 基线文件里没有该算例"]
    errors: list[str] = []
    for run_key, _ranks, _blocks in RUN_SPECS:
        current = results[run_key]
        recorded = (baseline_case.get("runs") or {}).get(run_key)
        if recorded is None:
            errors.append(f"{case_name}/{run_key}: 基线缺少该运行的哈希")
            continue
        reference_snapshot = (reference_snapshots.get(case_name) or {}).get(
            run_key
        )
        if reference_snapshot is None:
            errors.append(
                f"{case_name}/{run_key}: 参考快照文件缺少该运行的数据"
            )
            continue
        reference_digest, reference_field_hashes = snapshot_digests(
            reference_snapshot
        )
        if (
            reference_snapshot.step != recorded.get("step")
            or list(reference_snapshot.dims) != recorded.get("dims")
            or list(reference_snapshot.halo) != recorded.get("halo")
            or reference_digest != recorded.get("sha256")
            or reference_field_hashes != recorded.get("field_sha256")
        ):
            errors.append(
                f"{case_name}/{run_key}: 参考快照与基线哈希不一致，"
                "基线数据损坏或未同步"
            )
            continue
        mismatched_fields = []
        if current["step"] != recorded.get("step"):
            errors.append(
                f"{case_name}/{run_key}: 步号 {current['step']} != 基线 {recorded.get('step')}"
            )
        if current["dims"] != recorded.get("dims"):
            errors.append(
                f"{case_name}/{run_key}: 全局维度 {current['dims']} != 基线 {recorded.get('dims')}"
            )
        if current["halo"] != recorded.get("halo"):
            errors.append(
                f"{case_name}/{run_key}: halo {current['halo']} != 基线 {recorded.get('halo')}"
            )
        recorded_fields = recorded.get("field_sha256") or {}
        for name in sorted(set(current["field_sha256"]) | set(recorded_fields)):
            if current["field_sha256"].get(name) != recorded_fields.get(name):
                mismatched_fields.append(name)
        if current["sha256"] != recorded.get("sha256") or mismatched_fields:
            errors.append(
                f"{case_name}/{run_key}: SHA256 与基线不一致 "
                f"(当前 {current['sha256']}, 基线 {recorded.get('sha256')})"
            )
            if mismatched_fields:
                errors.append(
                    f"{case_name}/{run_key}: 不一致字段 {mismatched_fields}"
                )
            diff = first_difference(reference_snapshot, current["snapshot"])
            if diff is not None:
                errors.append(
                    f"{case_name}/{run_key}: 相对基线的首个差异 "
                    + format_difference(diff)
                )
            else:
                errors.append(
                    f"{case_name}/{run_key}: 哈希与基线不一致，"
                    "但参考数组与当前数组逐位相同"
                )
    return errors


def _run_all(
    cases: list[dict],
    executable: Path,
    mpiexec: str,
    timeout: float,
    sample_memory: bool,
) -> dict[str, dict[str, dict]]:
    all_results: dict[str, dict[str, dict]] = {}
    for case in cases:
        print(f"运行算例 {case['name']} ({case['config']}, {case['steps']} 步) ...")
        results: dict[str, dict] = {}
        for run_key, ranks, blocks in RUN_SPECS:
            result = run_case_variant(
                case,
                run_key,
                ranks,
                blocks,
                executable,
                mpiexec,
                timeout,
                sample_memory,
            )
            results[run_key] = result
            print(
                f"  {run_key}: sha256={result['sha256']} "
                f"dims={tuple(result['dims'])} halo={tuple(result['halo'])}"
            )
            if sample_memory:
                _print_timing(result)
        all_results[case["name"]] = results
    return all_results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="重写 tools/baseline_hashes.json 与 tools/baseline_reference.xz"
        "（要求物理/数值源码无未提交改动）",
    )
    parser.add_argument(
        "--timings",
        action="store_true",
        help="输出每个运行的墙钟耗时与采样峰值内存",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="包含 opencal_examples 的构建目录（默认 build/cpu-release）",
    )
    parser.add_argument(
        "--mpiexec",
        default=None,
        help="MPI 启动器路径（默认取环境变量 OPENCAL_MPIEXEC，再退回 PATH 里的 mpiexec/mpirun）",
    )
    parser.add_argument(
        "--case",
        action="append",
        help="只运行指定算例（可重复）；不能与 --update-baseline 同时使用",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="单个运行的超时秒数",
    )
    args = parser.parse_args()

    if args.update_baseline and args.case:
        print("--update-baseline 不能与 --case 同时使用", file=sys.stderr)
        return 2

    selected = CASES
    if args.case:
        wanted = set(args.case)
        selected = [case for case in CASES if case["name"] in wanted]
        if not selected:
            print(f"没有匹配的算例：{sorted(wanted)}", file=sys.stderr)
            return 2

    try:
        executable = verify.find_executable(args.build_dir)
        mpiexec = _resolve_mpiexec(args.mpiexec)
        if args.update_baseline:
            _check_physics_tree_clean()
            try:
                all_results = _run_all(
                    selected,
                    executable,
                    mpiexec,
                    args.timeout,
                    args.timings,
                )
                document = {"format": BASELINE_FORMAT, "cases": {}}
                snapshots: dict[str, dict[str, verify.FieldSnapshot]] = {}
                failures: list[str] = []
                for case in selected:
                    results = all_results[case["name"]]
                    parity_ok, parity_diff = _compare_rank_parity(case, results)
                    if parity_ok:
                        print(f"  {case['name']}: 1 vs 4 rank 内区逐位一致")
                    else:
                        message = (
                            f"  {case['name']}: 1 vs 4 rank 内区差异 "
                            + format_difference(parity_diff)
                        )
                        if case["enforce_rank_parity"]:
                            failures.append(message.strip())
                        else:
                            print(
                                message
                                + "（已知差异，基线仍分别记录两套哈希）"
                            )
                    snapshots[case["name"]] = {
                        run_key: results[run_key]["snapshot"]
                        for run_key, _ranks, _blocks in RUN_SPECS
                    }
                    document["cases"][case["name"]] = {
                        "config": case["config"],
                        "steps": case["steps"],
                        "fields": sorted(case["fields"]),
                        "overrides": case["overrides"],
                        "enforce_rank_parity": case["enforce_rank_parity"],
                        "runs": {
                            run_key: _baseline_entry(results[run_key])
                            for run_key, _ranks, _blocks in RUN_SPECS
                        },
                    }
                if failures:
                    print("更新基线失败：", file=sys.stderr)
                    for failure in failures:
                        print("  " + failure, file=sys.stderr)
                    shutil.rmtree(CACHE_ROOT, ignore_errors=True)
                    return 1
                reference_bytes = encode_reference(snapshots)
                baseline_bytes = (
                    json.dumps(document, indent=2, sort_keys=True) + "\n"
                ).encode("utf-8")
                _atomic_write_files(
                    [
                        (BASELINE_PATH, baseline_bytes),
                        (REFERENCE_PATH, reference_bytes),
                    ]
                )
                print(f"基线已写入 {BASELINE_PATH} 与 {REFERENCE_PATH}")
                return 0
            except BaseException:
                shutil.rmtree(CACHE_ROOT, ignore_errors=True)
                raise

        if not BASELINE_PATH.exists():
            print(
                f"缺少基线文件 {BASELINE_PATH}；先显式运行 --update-baseline",
                file=sys.stderr,
            )
            return 2
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        if baseline.get("format") != BASELINE_FORMAT:
            print(
                f"基线文件格式 {baseline.get('format')!r} 不受支持",
                file=sys.stderr,
            )
            return 2
        reference_snapshots = load_reference()

        all_results = _run_all(
            selected,
            executable,
            mpiexec,
            args.timeout,
            args.timings,
        )

        failures = []
        for case in selected:
            results = all_results[case["name"]]
            failures.extend(
                _check_against_baseline(
                    case, results, baseline, reference_snapshots
                )
            )
            parity_ok, parity_diff = _compare_rank_parity(case, results)
            if parity_ok:
                print(f"  {case['name']}: 1 vs 4 rank 内区逐位一致")
            else:
                message = (
                    f"  {case['name']}: 1 vs 4 rank 内区差异 "
                    + format_difference(parity_diff)
                )
                if case["enforce_rank_parity"]:
                    failures.append(message.strip())
                else:
                    print(message + "（已知差异，由基线哈希锁定当前数值）")

        if failures:
            print("\n基线检查失败：", file=sys.stderr)
            for failure in failures:
                print("  " + failure, file=sys.stderr)
            return 1
        print("\n基线检查通过：所有算例内区 SHA256 与基线一致")
        return 0
    except verify.GateError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    except BaselineError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
