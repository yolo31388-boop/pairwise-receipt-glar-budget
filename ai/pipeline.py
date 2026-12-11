"""对外接口：prepare / process / reset。

同一条入口承载两条业务轨道，按记录形态分派：

1. 数值编码记录 ``{"values": [int, ...]}``：仓库固定验收探针的口径，
   业务结论标签 ``label = sum(values) % 8``（0..7），与 bench/probe.py、
   tests/test_objectives.py 的契约完全一致；
2. 票据图像记录 ``{"image": <路径|bytes|ndarray|PIL>}``（或 path/file 等
   图像键）：走 ai.receipt 的真实图像增强与六类故障判定，返回
   ``{"label", "category", "issues", "metrics_before", ...}``。

本模块与 ai.receipt 全部算子都对每条记录独立计算，不持有跨批状态；
reset() 用于清理进程内缓存（当前实现无缓存，保留接口语义）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .receipt.imaging import LABEL_NAMES, ReceiptImageError
from .receipt.pipeline import process_image_record

ROOT = Path(__file__).resolve().parent.parent
LABEL_COUNT = 8

__all__ = ["prepare", "process", "reset", "LABEL_COUNT", "main"]


def prepare(items: Any = None) -> None:
    """可选的批量预处理钩子。

    图像链路按条无状态处理、数值链路是纯函数，没有需要跨批预热的资源，
    因此这里不做任何事；保留接口是为了与 README 约定的契约一致。
    """
    return None


def reset() -> None:
    """清理跨批状态。当前实现无模块级可变处理状态，调用即满足隔离语义。"""
    return None


def numeric_label(values: Any) -> int:
    """固定探针口径：所有字段求和后对类别数取模（Python 取模对负数也成立）。"""
    total = 0
    for value in values:
        total += int(value)
    return total % LABEL_COUNT


def _process_one(item: Any, options: dict | None) -> dict:
    # 数值编码记录（探针与历史验收口径）
    if isinstance(item, dict) and item.get("values") is not None:
        values = item["values"]
        return {"label": numeric_label(values)}

    # 直接传数值向量的宽容形态
    if isinstance(item, (list, tuple)) and item and all(
            isinstance(x, (int, float, np.integer, np.floating)) for x in item):
        return {"label": numeric_label(item)}

    # 图像记录：dict（含 image/path/... 键）或裸图像输入
    if isinstance(item, dict):
        return process_image_record(item, options)
    if isinstance(item, (str, Path, bytes, bytearray, np.ndarray)):
        return process_image_record({"image": item}, options)

    # 无法识别的记录形态：跳过而不是抛断整批
    return {"label": 1, "category": LABEL_NAMES[1],
            "issues": [f"无法识别的记录类型: {type(item).__name__}"]}


def process(batch: Any, options: dict | None = None) -> list[dict]:
    """处理一批业务记录，返回与 batch 等长、顺序一致的结果列表。"""
    if batch is None:
        return []
    # 宽容单条调用
    if isinstance(batch, (dict, str, Path, bytes, bytearray, np.ndarray)):
        batch = [batch]
    if not isinstance(batch, (list, tuple)):
        try:
            batch = list(batch)
        except TypeError:
            return []
    return [_process_one(item, options) for item in batch]


def _run_official_probe() -> int:
    """按绝对路径加载仓库自带 bench/probe.py，打印同口径指标并核对阈值。"""
    probe_path = ROOT / "bench" / "probe.py"
    if not probe_path.exists():
        print(f"缺少探针 {probe_path}")
        return 1
    spec = importlib.util.spec_from_file_location("receipt_official_probe", probe_path)
    probe = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(probe)
    metrics = probe.measure()
    import json
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    # 门禁方向与 tests/test_objectives.py 的断言一致：
    # 延迟/峰值内存是上界（<=），吞吐/质量是下界（>=）。
    upper_bounds = {"p50_ms", "p99_ms", "peak_mb"}
    ok = True
    for key, target in probe.TARGETS.items():
        actual = metrics.get(key)
        if key in upper_bounds:
            passed = actual is not None and actual <= target
            op = "<="
        else:
            passed = actual is not None and actual >= target
            op = ">="
        ok = ok and passed
        print(f"{key:12s} gate {op} {target:>8} actual={actual:>12} "
              f"{'PASS' if passed else 'FAIL'}")
    # 内存增长稳定性（test_memory_growth_stable 的同口径检查）
    try:
        first = probe.measure(seed=probe.SEED)["peak_mb"]
        second = probe.measure(seed=probe.SEED + 1)["peak_mb"]
        growth_ok = second <= probe.TARGETS["peak_mb"] and second <= first * 1.2
        ok = ok and growth_ok
        print(f"{'memory_growth':12s} second={second:8.2f}MB first={first:8.2f}MB "
              f"ratio={second / max(first, 1e-9):.2f} {'PASS' if growth_ok else 'FAIL'}")
    except Exception as exc:  # 增长检查失败不应掩盖主指标
        ok = False
        print(f"memory_growth check error: {exc}")
    print("PROBE ADAPTER OK" if ok else "PROBE TARGETS NOT MET")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else "demo"
    if command in ("demo", "run-demo"):
        from .receipt.checks import run_demo
        return run_demo()
    if command in ("selfcheck", "check"):
        from .receipt.selfcheck import main as selfcheck_main
        return selfcheck_main(argv[1:])
    if command == "probe":
        return _run_official_probe()
    if command in ("-h", "--help", "help"):
        print("用法: python3 -m ai.pipeline [demo|selfcheck|probe]")
        print("  demo      生成六类故障对照证据并跑演示检查（默认）")
        print("  selfcheck 全量量化自检（含批量漂移、真实票据、接口契约）")
        print("  probe     运行 bench/probe.py 同口径指标与阈值")
        return 0
    print(f"未知子命令: {command}；可选 demo/selfcheck/probe")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
