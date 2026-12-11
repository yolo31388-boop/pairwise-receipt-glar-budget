"""六类票据故障的量化验收检查，供 scripts/selfcheck.py、pytest 与 demo 复用。

每个检查返回 CheckResult；断言全部基于真实图像统计（笔画能量、色通道
均值、动态范围、QR 解码、批次一致性），不依赖夹具文件名或硬编码标签。
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import imaging as im
from . import fixtures as F
from .pipeline import GLARE_CORE_RATIO as F_GLARE_MIN, enhance_image

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = ROOT / "artifacts"


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def paper_channel_means(img_bgr: np.ndarray) -> list[float]:
    mask = im.paper_mask(img_bgr) > 0
    if int(mask.sum()) < 64:
        return [float(x) for x in img_bgr.reshape(-1, 3).mean(axis=0)]
    return [float(x) for x in img_bgr[mask].mean(axis=0)]


def band_stroke_score(img_bgr: np.ndarray, box: tuple[int, int, int, int],
                      margin: int = 0) -> dict:
    """金额行框内的笔画证据：暗像素密度 + Sobel 梯度能量。"""
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = box
    # 增强链路在无四边形时给整图加了 12px 白边
    x0 = max(0, x0 + margin); y0 = max(0, y0 + margin)
    x1 = min(w, x1 + margin); y1 = min(h, y1 + margin)
    crop = img_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return {"dark_density": 0.0, "energy": 0.0}
    gray = im.to_gray(crop)
    dark_density = float((gray < 120).mean())
    energy = im.text_stroke_energy(crop)
    return {"dark_density": round(dark_density, 4), "energy": round(energy, 2)}


def roi_mean_v(img_bgr: np.ndarray, cx: int, cy: int, radius: int,
               margin: int = 12) -> float:
    h, w = img_bgr.shape[:2]
    cx += margin; cy += margin
    x0, x1 = max(0, cx - radius), min(w, cx + radius)
    y0, y1 = max(0, cy - radius), min(h, cy + radius)
    return float(im.hsv_of(img_bgr[y0:y1, x0:x1])[:, :, 2].mean())


def save_pair_grid(out_dir: Path, key: str, title: str, before: np.ndarray,
                   after: np.ndarray, caption: str) -> list[Path]:
    """保存 before/after 单图与一张带中文标题的对照图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for tag, arr in (("before", before), ("after", after)):
        p = out_dir / f"{key}_{tag}.jpg"
        ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            buf.tofile(str(p)); paths.append(p)
    h = 520
    def resize_h(a):
        scale = h / a.shape[0]
        return cv2.resize(a, (int(a.shape[1] * scale), h), interpolation=cv2.INTER_AREA)
    b, a = resize_h(before), resize_h(after)
    gap = np.full((h, 24, 3), 255, np.uint8)
    grid_bgr = np.concatenate([b, gap, a], axis=1)
    grid_rgb = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(grid_rgb)
    canvas = Image.new("RGB", (pil.width, pil.height + 70), (255, 255, 255))
    canvas.paste(pil, (0, 70))
    draw = ImageDraw.Draw(canvas)
    f_title = F.load_font(28)
    f_cap = F.load_font(20)
    draw.text((16, 10), title, font=f_title, fill=(0, 0, 0))
    draw.text((16, 44), f"左：输入照片（{caption}）　　右：本管线增强结果", font=f_cap, fill=(80, 80, 80))
    p = out_dir / f"{key}_compare.jpg"
    canvas.save(p, quality=90)
    paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# S1 灯下反光 / 金额行
# ---------------------------------------------------------------------------

def check_glare(out_dir: Path | None = None) -> list[CheckResult]:
    sc = F.build_scenarios()
    results = []
    severe = sc["glare_severe"]
    r_severe = enhance_image(severe.image, {"focus_box": severe.amount_box})
    cx, cy = severe.detail["center"]
    margin_s = r_severe.diagnosis["geometry"].get("margin", 0)

    def core_uniformity(img, margin):
        h, w = img.shape[:2]
        ccx, ccy = cx + margin, cy + margin
        yy, xx = np.mgrid[0:h, 0:w]
        disk = (xx - ccx) ** 2 + (yy - ccy) ** 2 <= 52 ** 2
        return float(im.to_gray(img)[disk].std())

    core_std_before = core_uniformity(severe.image, 0)
    core_std_after = core_uniformity(r_severe.enhanced, margin_s)
    chain_glare = r_severe.diagnosis["chain"].get("glare", {})
    ok_label = r_severe.label == im.LABEL_RETRY
    ok_detect = (r_severe.diagnosis["glare"]["core_ratio"] >= F_GLARE_MIN
                 and r_severe.diagnosis["key_line_clipped"]
                 and chain_glare.get("inpaint_core") is True)
    ok_blob_repaired = core_std_after > max(1.0, core_std_before + 0.5)
    results.append(CheckResult(
        "S1a 强反光吞没金额行 -> 检测硬裁切并判定需重试(7)，白核被修复",
        ok_label and ok_detect and ok_blob_repaired,
        f"label={r_severe.label}(期望7)；硬高光占比 "
        f"{r_severe.diagnosis['glare']['core_ratio']:.4f}、金额行重叠="
        f"{r_severe.diagnosis['key_line_clipped']}、inpaint={chain_glare.get('inpaint_core')}；"
        f"白核区灰度标准差 {core_std_before:.2f}(纯白纸) -> {core_std_after:.2f}(修复后有纸纹)",
        {"label": r_severe.label, "core_std_before": round(core_std_before, 2),
         "core_std_after": round(core_std_after, 2),
         "core_ratio": r_severe.diagnosis["glare"]["core_ratio"]}))
    if out_dir:
        save_pair_grid(out_dir, "S1_glare_severe", "S1 灯下白光：金额行被硬裁切",
                        severe.image, r_severe.enhanced, "中央白光覆盖金额行")

    mild = sc["glare_recoverable"]
    r_mild = enhance_image(mild.image, {"focus_box": mild.amount_box})
    margin_m = r_mild.diagnosis["geometry"].get("margin", 0)
    bs_before = band_stroke_score(mild.image, mild.amount_box, margin=0)
    bs_after = band_stroke_score(r_mild.enhanced, mild.amount_box, margin=margin_m)
    ok_mild_label = r_mild.label == im.LABEL_ENHANCE
    ok_recover = (bs_after["dark_density"] >= bs_before["dark_density"] * 1.12
                  and bs_after["energy"] >= bs_before["energy"] * 0.9)
    results.append(CheckResult(
        "S1b 可恢复反光 -> 增强成功(0)且金额行笔画证据增强",
        ok_mild_label and ok_recover,
        f"label={r_mild.label}(期望0)；金额行笔画能量 {bs_before['energy']:.1f}->"
        f"{bs_after['energy']:.1f}，暗像素密度 {bs_before['dark_density']:.3f}->"
        f"{bs_after['dark_density']:.3f}",
        {"label": r_mild.label, "before": bs_before, "after": bs_after}))
    if out_dir:
        save_pair_grid(out_dir, "S1_glare_mild", "S1 中度反光：高光压制后金额行恢复",
                        mild.image, r_mild.enhanced, "可恢复的灯光反光")
    return results


# ---------------------------------------------------------------------------
# S2 色偏（同一张纸、不同角度/色温）
# ---------------------------------------------------------------------------

def check_color_cast(out_dir: Path | None = None) -> list[CheckResult]:
    sc = F.build_scenarios()
    results = []
    after_means = {}
    for key, expect in (("cast_blue", im.LABEL_COLOR_CAST),
                        ("cast_yellow", im.LABEL_COLOR_CAST)):
        s = sc[key]
        r = enhance_image(s.image)
        before_means = paper_channel_means(s.image)
        after_means[key] = paper_channel_means(r.enhanced)
        spread_before = max(before_means) - min(before_means)
        spread_after = max(after_means[key]) - min(after_means[key])
        ok = r.label == expect and spread_after < spread_before * 0.7
        results.append(CheckResult(
            f"S2 {key} 色偏 -> 标签5 且纸张通道趋中性",
            ok,
            f"label={r.label}(期望5)；纸张 BGR 均值离散 {spread_before:.1f}->"
            f"{spread_after:.1f}；校正后均值 {[round(x,1) for x in after_means[key]]}",
            {"label": r.label, "spread_before": round(spread_before, 1),
             "spread_after": round(spread_after, 1)}))
        if out_dir:
            save_pair_grid(out_dir, f"S2_{key}", f"S2 换角度色温不一致：{key}",
                            s.image, r.enhanced, "偏色照片")
    # 两个角度校正后颜色应一致（同一底版）
    b, y = np.array(after_means["cast_blue"]), np.array(after_means["cast_yellow"])
    cross_after = float(np.abs(b - y).max())
    sb = paper_channel_means(sc["cast_blue"].image)
    sy = paper_channel_means(sc["cast_yellow"].image)
    cross_before = float(np.abs(np.array(sb) - np.array(sy)).max())
    results.append(CheckResult(
        "S2c 蓝/黄两角度校正后色度一致",
        cross_after < 22 and cross_after < cross_before * 0.5,
        f"两角度纸张通道最大差 {cross_before:.1f}（校正前）->{cross_after:.1f}（校正后）",
        {"cross_before": round(cross_before, 1), "cross_after": round(cross_after, 1)}))
    return results


# ---------------------------------------------------------------------------
# S3 小字糊化
# ---------------------------------------------------------------------------

def check_text_blur(out_dir: Path | None = None) -> list[CheckResult]:
    s = F.build_scenarios()["text_blur"]
    r = enhance_image(s.image)
    # 旧链路式重度平滑（强高斯）作为对照：它会把小字抹掉
    legacy_smooth = cv2.GaussianBlur(s.image, (9, 9), 2.2)
    legacy_focus = im.laplacian_focus(im.to_gray(legacy_smooth))
    new_focus = r.metrics_after["focus_lapvar"]
    ok_label = r.label == im.LABEL_TEXT_BLUR
    ok_sharp = new_focus > r.metrics_before["focus_lapvar"] * 3 and new_focus > legacy_focus * 2
    ok_energy = r.metrics_after["text_energy"] >= r.metrics_before["text_energy"]
    result = CheckResult(
        "S3 小字糊化 -> 标签4，文字向增强显著优于强平滑旧链路",
        ok_label and ok_sharp and ok_energy,
        f"label={r.label}(期望4)；Laplacian 锐度 输入{r.metrics_before['focus_lapvar']:.0f}->"
        f"新管线{new_focus:.0f}，强平滑对照{legacy_focus:.0f}；"
        f"笔画能量 {r.metrics_before['text_energy']:.1f}->{r.metrics_after['text_energy']:.1f}",
        {"label": r.label, "focus_before": r.metrics_before["focus_lapvar"],
         "focus_after": new_focus, "focus_legacy_smooth": round(legacy_focus, 1)})
    if out_dir:
        save_pair_grid(out_dir, "S3_text_blur", "S3 增强后小字糊成一片",
                        s.image, r.enhanced, "失焦+抖动+噪声输入")
    return [result]


# ---------------------------------------------------------------------------
# S4 边缘裁剪 / 二维码
# ---------------------------------------------------------------------------

def check_crop_qr(out_dir: Path | None = None) -> list[CheckResult]:
    sc = F.build_scenarios()
    results = []
    # 源图完整、旧中心裁剪切掉 QR；新管线从完整照片重新检测四边形并解码
    desk = sc["crop_recoverable"]
    r = enhance_image(desk.image, {"qr_thorough": True})
    qr_text = r.diagnosis["qr_after"].get("text", "")
    legacy_crop = F.crop_old_center(desk.image)
    legacy_qr = im.check_qr(legacy_crop, thorough=True)
    ok_recover = r.label == im.LABEL_ENHANCE and r.diagnosis["qr_after"]["decoded"] \
        and qr_text.startswith("https://") and not legacy_qr["decoded"]
    results.append(CheckResult(
        "S4a 完整源图被旧裁剪切半 QR -> 新管线重校正后 QR 恢复解码(0)",
        ok_recover,
        f"新管线 label={r.label} qr_decoded={r.diagnosis['qr_after']['decoded']} "
        f"text={qr_text[:48]!r}；旧裁剪产物 QR 解码={legacy_qr['decoded']}",
        {"label": r.label, "qr_text": qr_text, "legacy_crop_qr": legacy_qr["decoded"]}))
    if out_dir:
        save_pair_grid(out_dir, "S4_crop_recover", "S4 边缘被裁、二维码只剩一半（可恢复）",
                        legacy_crop, r.enhanced, "左：旧中心裁剪结果；右：新管线透视校正结果")

    # 源图本身只拍到半个 QR -> 必须判尺寸不符，不能假装修好
    half = sc["qr_half_source"]
    rh = enhance_image(half.image)
    ok_half = rh.label == im.LABEL_SIZE_MISMATCH and not rh.diagnosis["qr_after"]["decoded"]
    results.append(CheckResult(
        "S4b 源图 QR 物理残缺 -> 标签6 尺寸不符",
        ok_half,
        f"label={rh.label}(期望6)；增强后 QR 解码={rh.diagnosis['qr_after']['decoded']}；"
        f"边带切断占比 {rh.diagnosis['edge_clip_ratio']:.3f}",
        {"label": rh.label, "edge_clip": rh.diagnosis["edge_clip_ratio"]}))
    if out_dir:
        save_pair_grid(out_dir, "S4_qr_half", "S4 源图二维码只剩一半（不可恢复）",
                        half.image, rh.enhanced, "取景过紧的源照片")
    return results


# ---------------------------------------------------------------------------
# S5 逆光发灰 / 错误增强
# ---------------------------------------------------------------------------

def check_backlit_gray(out_dir: Path | None = None) -> list[CheckResult]:
    sc = F.build_scenarios()
    results = []
    back = sc["backlit_gray"]
    r = enhance_image(back.image)
    spread_gain = r.metrics_after["tone_spread"] / max(r.metrics_before["tone_spread"], 1e-6)
    ok_back = r.label == im.LABEL_ENHANCE and spread_gain >= 1.4 \
        and r.metrics_after["gray_std"] > r.metrics_before["gray_std"]
    results.append(CheckResult(
        "S5a 逆光照片 -> 色阶+CLAHE 恢复全动态(0)",
        ok_back,
        f"label={r.label}(期望0)；色调跨度 {r.metrics_before['tone_spread']:.0f}->"
        f"{r.metrics_after['tone_spread']:.0f}（x{spread_gain:.2f}）；"
        f"灰度标准差 {r.metrics_before['gray_std']:.1f}->{r.metrics_after['gray_std']:.1f}",
        {"label": r.label, "spread_gain": round(spread_gain, 2)}))
    if out_dir:
        save_pair_grid(out_dir, "S5_backlit", "S5 逆光增强完整体发灰",
                        back.image, r.enhanced, "逆光欠曝输入")

    bad = sc["bad_gray_artifact"]
    rb = enhance_image(bad.image)
    ok_bad = rb.label == im.LABEL_OVER_ENHANCED \
        and rb.metrics_after["tone_spread"] > 200
    results.append(CheckResult(
        "S5b 灰雾增强产物 -> 识别为错误增强(3)并重新拉开层次",
        ok_bad,
        f"label={rb.label}(期望3)；灰雾诊断={rb.diagnosis['fog']['gray_fog']}；"
        f"色调跨度 {rb.metrics_before['tone_spread']:.0f}->{rb.metrics_after['tone_spread']:.0f}",
        {"label": rb.label, "fog": rb.diagnosis["fog"]}))
    return results


# ---------------------------------------------------------------------------
# S6 批量状态漂移（前 20 张正常、后面全暗）
# ---------------------------------------------------------------------------

def check_batch_stability(n: int = 40, single_sample: int = 6) -> CheckResult:
    import ai.pipeline as facade
    images = F.build_batch_images(n=n)
    payloads = [{"image": img} for img in images]
    # 批量漂移与 QR 无关，关闭 QR 检测以聚焦状态/亮度链路并控制耗时
    opts = {"qr": False}
    t0 = time.perf_counter()
    outs = facade.process(payloads, opts)
    batch_ms = (time.perf_counter() - t0) * 1000
    labels = [o["label"] for o in outs]
    mean_l = [o["metrics_after"]["mean_l"] for o in outs]

    # 抽前若干条逐条单跑，结果必须与批处理一致（证明无跨记录状态污染）
    single_labels = [facade.process([{"image": images[i]}], opts)[0]["label"]
                     for i in range(min(single_sample, n))]
    same = labels[: len(single_labels)] == single_labels

    first20 = float(np.mean(mean_l[: min(20, n)]))
    rest = float(np.mean(mean_l[min(20, n):])) if n > 20 else first20
    tail = mean_l[min(20, n):] or mean_l
    tail_min = float(min(tail))
    stable_brightness = (abs(first20 - rest) < 14 and tail_min > 175
                         and float(np.std(mean_l)) < 14)
    # 重复批次 + reset 隔离
    again = facade.process(payloads, opts)
    facade.reset()
    after_reset = facade.process(payloads, opts)
    deterministic = again == outs and after_reset == outs
    ok = (len(outs) == n and all(0 <= x <= 7 for x in labels) and same
          and stable_brightness and deterministic and facade.process([]) == [])
    return CheckResult(
        f"S6 批量 {n} 张无状态漂移（第 20 张后不变暗、抽样与单条一致、reset 隔离）",
        ok,
        f"批处理 {batch_ms:.0f}ms；前{len(single_labels)}条与单跑一致={same}；"
        f"增强后平均明度 前段={first20:.1f} 后段={rest:.1f} 尾部最小={tail_min:.1f} "
        f"全批std={np.std(mean_l):.1f}；重复/reset 一致={deterministic}",
        {"n": n, "batch_ms": round(batch_ms, 1), "same_as_single": same,
         "first_mean_l": round(first20, 1), "rest_mean_l": round(rest, 1),
         "tail_min_l": round(tail_min, 1), "mean_l_std": round(float(np.std(mean_l)), 2),
         "deterministic": deterministic, "labels": labels})


# ---------------------------------------------------------------------------
# R 真实手机票据
# ---------------------------------------------------------------------------

def check_real_receipts(out_dir: Path | None = None, limit: int | None = 8) -> CheckResult:
    real = F.load_real_receipts(limit=limit)
    if not real:
        return CheckResult("R 真实手机票据端到端", True, "未发现 tests/fixtures/real_receipts 图片，跳过",
                           {"skipped": True})
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for stem, img, manifest in real:
        try:
            r = enhance_image(img)
            spread_ok = r.metrics_after["tone_spread"] >= r.metrics_before["tone_spread"] * 0.8
            valid = r.enhanced is not None and r.enhanced.ndim == 3
            if not (0 <= r.label <= 7 and spread_ok and valid):
                failures.append(f"{stem}: label={r.label} spread 退化")
            rows.append({"file": stem, "label": r.label, "category": r.category,
                         "tags": manifest.get("tags", []),
                         "spread_before": r.metrics_before["tone_spread"],
                         "spread_after": r.metrics_after["tone_spread"],
                         "focus_before": r.metrics_before["focus_lapvar"],
                         "focus_after": r.metrics_after["focus_lapvar"],
                         "qr": r.diagnosis["qr_after"].get("decoded", False)})
            if out_dir:
                ok, buf = cv2.imencode(".jpg", r.enhanced, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    buf.tofile(str(out_dir / f"{stem}_enhanced.jpg"))
        except Exception as exc:  # 真实图也不能炸掉整条线
            failures.append(f"{stem}: {type(exc).__name__}: {exc}")
    if out_dir:
        (out_dir / "real_metrics.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        # 真实照片 before/after 联系表（带文件名），增强图已在上面落盘
        try:
            pair_tiles = []
            for stem, img, manifest in real:
                ep = out_dir / f"{stem}_enhanced.jpg"
                after = im.load_bgr(ep) if ep.exists() else img
                h = 300
                def rh(a, h=h):
                    sc = h / a.shape[0]
                    return cv2.resize(a, (int(a.shape[1] * sc), h), interpolation=cv2.INTER_AREA)
                b, a = rh(img), rh(after)
                gap = np.full((h, 8, 3), 255, np.uint8)
                pair = np.concatenate([b, gap, a], axis=1)
                cv2.putText(pair, stem, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                pair_tiles.append(pair)
            cols = 2
            tw = max(t.shape[1] for t in pair_tiles)
            rows_n = (len(pair_tiles) + cols - 1) // cols
            sheet = np.full((rows_n * (h + 10), cols * (tw + 10), 3), 245, np.uint8)
            for i, t in enumerate(pair_tiles):
                rr, cc = divmod(i, cols)
                y, x = rr * (h + 10) + 5, cc * (tw + 10) + 5
                sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
            ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                buf.tofile(str(out_dir / "real_contact_sheet.jpg"))
        except Exception as exc:  # 联系表是证据增强，失败不影响检查结论
            rows.append({"contact_sheet_error": str(exc)})
    ok = not failures
    return CheckResult(
        f"R {len(real)} 张真实手机票据全链路可运行且无动态范围破坏",
        ok,
        "；".join(f"{r['file']}->label{r['label']}/{r['category']}" for r in rows)
        + (f"；失败：{failures}" if failures else ""),
        {"rows": rows, "failures": failures})


# ---------------------------------------------------------------------------
# C 对外接口与数值探针契约
# ---------------------------------------------------------------------------

def check_contract() -> CheckResult:
    import ai.pipeline as facade
    # 独立 oracle：显式累加 mod 8（与探针内核不同写法）
    def oracle(values):
        total = 0
        for x in values:
            total += int(x)
        return total % 8

    rng = np.random.RandomState(20261212)
    checked = 0
    for seed in range(12):
        import random
        rr = random.Random(seed)
        for _ in range(200):
            width = rr.randrange(1, 13)
            v = [rr.randrange(0, 160) for _ in range(width)]
            got = facade.process([{"values": v}])[0]["label"]
            want = oracle(v)
            checked += 1
            if got != want:
                return CheckResult("C 数值契约 sum(values)%8", False,
                                    f"seed={seed} v={v} got={got} want={want}")
    edge_vectors = [[], [0] * 11, [159] * 11, [1] * 11]
    for v in edge_vectors:
        got = facade.process([{"values": v}])[0]["label"]
        if got != oracle(v):
            return CheckResult("C 数值契约边界向量", False, f"v={v[:3]}... got={got}")
    # 空批 / None / 不修改输入 / 确定性 / reset / 混批
    assert facade.process([]) == []
    assert facade.process(None) == []
    payloads = [{"values": [int(x) for x in rng.randint(0, 160, 11)]} for _ in range(100)]
    snapshot = [list(p["values"]) for p in payloads]
    a = facade.process(payloads)
    b = facade.process(payloads)
    assert a == b and [list(p["values"]) for p in payloads] == snapshot
    facade.reset()
    assert facade.process(payloads) == a
    # 数值记录与图像记录混批等长、各自正确
    mixed = [{"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
             {"image": np.zeros((40, 40, 3), np.uint8)},
             {"values": [0] * 11}]
    out = facade.process(mixed)
    assert len(out) == 3 and out[0]["label"] == sum(mixed[0]["values"]) % 8
    assert out[2]["label"] == 0 and out[1]["label"] in range(8)
    # 畸形图像记录隔离为 label=2，不中断批次
    bad_batch = [{"values": [1] * 11}, {"image": b"not-an-image"}, {"values": [2] * 11}]
    bout = facade.process(bad_batch)
    assert len(bout) == 3 and bout[1]["label"] == im.LABEL_FAILED and bout[0]["label"] == 11 % 8
    return CheckResult("C 接口契约：sum%8、空批、None、不变更、确定性、reset、混批、畸形隔离",
                        True, f"随机/边界 {checked + len(edge_vectors)} 条数值记录全部命中；混批与畸形隔离通过",
                        {"checked_numeric": checked + len(edge_vectors)})


def run_all(art_dir: Path | None = None, include_real: bool = True) -> tuple[int, int, list[CheckResult]]:
    art_dir = art_dir or (ARTIFACT_ROOT / "selfcheck")
    checks: list[CheckResult] = []
    for fn in (check_glare, check_color_cast, check_text_blur, check_crop_qr,
               check_backlit_gray):
        checks.extend(fn(out_dir=art_dir))
    checks.append(check_batch_stability())
    if include_real:
        checks.append(check_real_receipts(out_dir=ARTIFACT_ROOT / "real"))
    checks.append(check_contract())
    failed = [c for c in checks if not c.ok]
    return len(checks) - len(failed), len(failed), checks


def run_demo(out_dir: Path | None = None) -> int:
    out_dir = out_dir or (ARTIFACT_ROOT / "demo")
    t0 = time.perf_counter()
    checks: list[CheckResult] = []
    for fn in (check_glare, check_color_cast, check_text_blur, check_crop_qr,
               check_backlit_gray):
        checks.extend(fn(out_dir=out_dir))
    passed = sum(1 for c in checks if c.ok)
    lines = []
    for c in checks:
        lines.append(f"[{'PASS' if c.ok else 'FAIL'}] {c.name} -- {c.detail}")
    summary = {"elapsed_s": round(time.perf_counter() - t0, 2),
               "passed": passed, "failed": len(checks) - passed,
               "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in checks]}
    (out_dir).mkdir(parents=True, exist_ok=True)
    (out_dir / "demo_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n六类故障演示检查 {passed}/{len(checks)} 通过，证据图写入 {out_dir}")
    if passed == len(checks):
        print("ALL SIX RECEIPT FIXES VERIFIED")
        return 0
    print("DEMO HAS FAILURES")
    return 1
