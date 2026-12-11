#!/usr/bin/env python3
"""可选的独立 OCR 佐证：用 RapidOCR 对 tests/fixtures/real_receipts 里的
真实手机票据做增强前后识别，与数据集附带的人工转录文本比对金额/词元命中。

默认自检不依赖本脚本与 rapidocr；未安装时打印 SKIP 并以 0 退出。
运行：python3 scripts/ocr_evidence.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.receipt import fixtures as F  # noqa: E402
from ai.receipt.pipeline import enhance_image  # noqa: E402

OUT = ROOT / "docs" / "evidence" / "ocr_report.json"
AMOUNT_RE = re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}|\d+\.\d{2}")
WORD_RE = re.compile(r"[a-z]{3,}")


def ocr_text(ocr, img_bgr) -> tuple[str, float, int]:
    result, _ = ocr(img_bgr)
    if not result:
        return "", 0.0, 0
    texts, scores = [], []
    for item in result:
        texts.append(str(item[1]))
        try:
            scores.append(float(item[2]))
        except (TypeError, ValueError):
            pass
    return "\n".join(texts), (sum(scores) / len(scores) if scores else 0.0), len(result)


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", s.lower())


def amount_hits(transcript: str, ocr: str) -> dict:
    expected = sorted(set(AMOUNT_RE.findall(transcript)))
    norm_ocr = normalize(ocr)
    hits = []
    for amount in expected:
        key = amount.replace(",", "")
        hits.append({"amount": amount, "found": normalize(key) in norm_ocr})
    return {"expected": len(hits), "hit": sum(1 for h in hits if h["found"]), "items": hits}


def word_recall(transcript: str, ocr: str) -> float:
    words = sorted(set(WORD_RE.findall(transcript.lower())))
    if not words:
        return 1.0
    ocr_words = set(WORD_RE.findall(ocr.lower()))
    return sum(1 for w in words if w in ocr_words) / len(words)


def main() -> int:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        print("SKIP: 未安装 rapidocr_onnxruntime（可选依赖），OCR 佐证不影响自检")
        return 0

    ocr = RapidOCR()
    rows = []
    t_start = time.time()
    for stem, img, manifest in F.load_real_receipts(limit=8):
        transcript_path = ROOT / "tests" / "fixtures" / "real_receipts" / "transcripts" / f"{stem}.txt"
        transcript = transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""

        t0 = time.time()
        text_before, conf_before, lines_before = ocr_text(ocr, img)
        r = enhance_image(img, {"qr": False})
        text_after, conf_after, lines_after = ocr_text(ocr, r.enhanced)

        ab = amount_hits(transcript, text_before) if transcript else None
        aa = amount_hits(transcript, text_after) if transcript else None
        row = {
            "file": f"{stem}.jpg",
            "tags": manifest.get("tags", []),
            "label": r.label,
            "ocr_seconds": round(time.time() - t0, 1),
            "lines_before": lines_before, "lines_after": lines_after,
            "conf_before": round(conf_before, 3), "conf_after": round(conf_after, 3),
            "word_recall_before": round(word_recall(transcript, text_before), 3) if transcript else None,
            "word_recall_after": round(word_recall(transcript, text_after), 3) if transcript else None,
            "amount_before": ab, "amount_after": aa,
        }
        rows.append(row)
        if ab and aa:
            print(f"{stem:18s} 金额命中 {ab['hit']}/{ab['expected']} -> {aa['hit']}/{aa['expected']} "
                  f"词召回 {row['word_recall_before']} -> {row['word_recall_after']} "
                  f"置信 {row['conf_before']:.2f}->{row['conf_after']:.2f}")
        else:
            print(f"{stem:18s} 无转录文本，OCR 行数 {lines_before}->{lines_after}")

    def totals(key_pair):
        eb = sum(r[key_pair[0]]["expected"] for r in rows if r.get(key_pair[0]))
        hb = sum(r[key_pair[0]]["hit"] for r in rows if r.get(key_pair[0]))
        ea = sum(r[key_pair[1]]["expected"] for r in rows if r.get(key_pair[1]))
        ha = sum(r[key_pair[1]]["hit"] for r in rows if r.get(key_pair[1]))
        return {"amount_hit_before": hb, "amount_expected": eb,
                "amount_hit_after": ha, "amount_expected_after": ea}

    report = {"elapsed_s": round(time.time() - t_start, 1), "rows": rows, "totals": totals(("amount_before", "amount_after"))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False))
    print(f"OCR 佐证报告已写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
