"""自检运行器：打印全部量化检查并以退出码反映结果。"""
from __future__ import annotations

import sys
from pathlib import Path

from .checks import ARTIFACT_ROOT, run_all


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    include_real = "--no-real" not in argv
    art_dir = ARTIFACT_ROOT / "selfcheck"
    passed, failed, checks = run_all(art_dir=art_dir, include_real=include_real)
    for check in checks:
        flag = "PASS" if check.ok else "FAIL"
        print(f"[{flag}] {check.name}")
        print(f"       {check.detail}")
    print("-" * 72)
    print(f"票据管线自检：{passed} 项通过，{failed} 项失败；证据目录 {art_dir}")
    if failed == 0:
        print("ALL RECEIPT CHECKS VERIFIED")
        return 0
    print("SELFCHECK FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
