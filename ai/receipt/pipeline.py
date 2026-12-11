"""票据图像业务管线：诊断故障类型 -> 自适应增强 -> 质量门 -> 0..7 业务标签。

与 ai/pipeline.py 的数值探针轨道互不干扰：数值记录走 sum(values) % 8 的
固定契约；图像记录走这里的真实 OpenCV/PIL 链路。整条链路对每张图独立
计算统计量，不维护跨批次状态。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import imaging as im


@dataclass
class ReceiptResult:
    label: int
    category: str
    issues: list[str]
    enhanced: np.ndarray
    metrics_before: dict[str, float]
    metrics_after: dict[str, float]
    diagnosis: dict[str, Any] = field(default_factory=dict)
    binary: np.ndarray | None = None
    output_path: str | None = None

    def to_dict(self, include_image: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "label": int(self.label),
            "category": self.category,
            "issues": self.issues,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "diagnosis": self.diagnosis,
            "output_path": self.output_path,
        }
        if include_image:
            d["enhanced"] = self.enhanced
            d["binary"] = self.binary
        return d


# 判定阈值（在合成故障集与真实票据上标定，见 scripts/selfcheck.py 的量化断言）
CAST_SCORE_THRESHOLD = 0.075        # 纸张通道均值离散度
GLARE_CORE_RATIO = 0.0035          # 硬裁切高光核心占比
EDGE_CLIP_RATIO = 0.060            # 满框纸边带相对暗笔画占比（半 QR 样例 ~0.084）
FOG_SPREAD_MAX = 150.0
FOG_STD_MAX = 48.0
BLUR_FOCUS_MAX = 260.0             # 轻度高斯预平滑后的 Laplacian 方差
BORDER_PAPER_MIN = 0.45            # 无边框四边形时，边带以纸为主才按紧裁判定


def is_receipt_like(img_bgr: np.ndarray, metrics: dict, qr_info: dict) -> bool:
    """判断画面里是否有票据业务对象：大片近纸色 + 文字/边缘结构或 QR。"""
    hsv = im.hsv_of(img_bgr)
    paper_fraction = float((im.paper_mask(img_bgr) > 0).mean())
    text_fraction = float((im.to_gray(img_bgr) < 140).mean())
    has_structure = metrics["edge_density"] >= 0.012 or metrics["focus_lapvar"] >= 60
    has_qr = bool(qr_info.get("found"))
    if has_qr:
        return True
    # 空白/纯色/无文字图案：纸色再多也不算票据
    if paper_fraction >= 0.35 and 0.004 <= text_fraction <= 0.55 and has_structure:
        return True
    # 深色背景上的小票：边缘密度与文字暗像素仍应成结构
    if text_fraction >= 0.02 and metrics["edge_density"] >= 0.02 and has_structure:
        return True
    return False


def _text_band_overlap(gray: np.ndarray, core_mask: np.ndarray,
                       focus_box: tuple[int, int, int, int] | None) -> bool:
    """硬高光核心是否压在文字行上（优先用调用方给出的金额行框）。"""
    h, w = gray.shape
    if focus_box is not None:
        x0, y0, x1, y1 = focus_box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            band_core = core_mask[y0:y1, x0:x1]
            return float((band_core > 0).mean()) >= 0.02
    # 无框时用水平暗像素投影找最密的文字带，看核心是否落在其中
    dark = (gray < 140).astype(np.uint8)
    proj = dark.sum(axis=1)
    if proj.max() < 8:
        return False
    thr = max(6.0, float(proj.mean()) * 0.6)
    rows = np.where(proj >= thr)[0]
    if len(rows) == 0:
        return False
    cy = int(np.where(core_mask > 0)[0].mean()) if (core_mask > 0).any() else -1
    return bool(rows.min() <= cy <= rows.max())


def _blur_cue(img_bgr: np.ndarray) -> float:
    """对噪声/对比度不那么敏感的模糊度量：先轻度高斯平滑再算 Laplacian 方差。"""
    gray = im.to_gray(img_bgr)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    return float(cv2.Laplacian(smooth, cv2.CV_64F, ksize=3).var())


def _build_enhanced(aligned: np.ndarray, diag: dict, mild: bool = False,
                    core_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """按诊断选择保守参数的增强链。返回增强图与各步信息。"""
    steps: dict[str, Any] = {}
    # 1) 白平衡
    gains = np.array(diag["wb"]["gains_bgr"], dtype=np.float32)
    if mild:
        gains = 1.0 + (gains - 1.0) * 0.5
    work, wb_info = im.correct_white_balance(aligned, gains)
    steps["white_balance"] = wb_info

    # 2) 反光核心修复（掩码用白平衡前在原图上的检测结果）
    if diag["glare"]["blob_ratio"] >= 0.001 or diag["glare"]["core_ratio"] >= 0.001:
        work, glare_info = im.suppress_glare(work, core_mask=core_mask)
        steps["glare"] = glare_info
    else:
        steps["glare"] = {"core_ratio": diag["glare"]["core_ratio"], "inpaint_core": False}

    # 3) 光照归一化（压平白光团/逆光渐变）。强度刻意保守：目标是改善人眼
    #    阅读与后续识别，过强的背景除法会放大噪声、损伤小字 OCR。
    low_dynamic = diag["metrics_before"]["tone_spread"] < 180
    if mild:
        illum_strength = 0.35
    elif diag["glare"]["blob_ratio"] >= GLARE_CORE_RATIO or diag["fog"]["gray_fog"] \
            or diag["metrics_before"]["shadow_ratio"] >= 0.18 or low_dynamic:
        illum_strength = 0.72
    else:
        illum_strength = 0.42
    work = im.flatten_illumination(work, strength=illum_strength)
    steps["illumination_strength"] = illum_strength

    # 4) 色阶拉伸 + CLAHE（逆光发灰的主修复）。已是全动态范围的图不再做
    #    百分位拉伸，避免把纸面推成大片纯白、损失灰阶与小字信息。
    if diag["metrics_before"]["tone_spread"] < 200:
        work = im.stretch_levels(work, 1.0, 99.0)
        steps["levels"] = "percentile_1_99"
    else:
        steps["levels"] = "skipped_full_range"
    if mild:
        clip = 1.1
    elif diag["fog"]["gray_fog"] or low_dynamic:
        clip = 2.2
    else:
        clip = 1.6
    work = im.clahe_luminance(work, clip_limit=clip, tile=8)
    steps["clahe_clip"] = clip

    # 5) 保边去噪（强度受噪声估计约束，绝不做重度平滑）
    noise_sigma = im.noise_level(im.to_gray(work))
    work, denoise_info = im.denoise_text_safe(work, noise_sigma if not mild else max(0, noise_sigma - 2))
    steps["denoise"] = denoise_info

    # 6) 文字向小半径 USM（保守剂量，只强化笔画边缘，避免光晕/纸纹放大）
    if mild:
        amount, sigma = 0.3, 1.0
    elif diag["blur_cue"] < BLUR_FOCUS_MAX:
        amount, sigma = 0.7, 1.25
    else:
        amount, sigma = 0.45, 1.0
    work = im.unsharp_text(work, sigma=sigma, amount=amount, threshold=3)
    steps["sharpen"] = {"sigma": sigma, "amount": amount}
    return work, steps


def enhance_image(source: Any, options: dict | None = None) -> ReceiptResult:
    """处理一张票据图像，返回标签判定、增强图与全部可复核度量。

    options 可含：focus_box（金额行框，图像坐标）、geometry（默认 True）、
    save_path（把增强图写到该路径）、binary（是否生成自适应二值图）。
    """
    options = options or {}
    original = im.load_bgr(source)
    before = original.copy()
    m0 = im.image_metrics(before)

    # ---- 输入侧诊断（全部基于原图，确定性）----
    wb_gains, wb_info = im.white_balance_gains(before)
    core_mask = im.specular_core_mask(before)
    field_mask = im.glare_field_mask(before)
    glare = {
        "core_ratio": round(float((core_mask > 0).mean()), 5),
        "blob_ratio": im.highlight_blob_ratio(core_mask),
        "field_ratio": round(float((field_mask > 0).mean()), 5),
        "core_pixels": int((core_mask > 0).sum()),
    }
    fog = im.detect_gray_fog(before)
    blur_cue = _blur_cue(before)
    quad_info = im.detect_receipt_quad(before) if options.get("geometry", True) else None
    qr_enabled = options.get("qr", True)
    qr_thorough = bool(options.get("qr_thorough", False))
    qr0 = im.check_qr(before) if qr_enabled else {"found": False, "decoded": False, "skipped": True}
    edge_clip = float(m0["border_dark_ratio"])
    border_paper = im.border_paper_fraction(before)
    focus_box = options.get("focus_box")
    key_line_clipped = _text_band_overlap(im.to_gray(before), core_mask, focus_box)
    receipt_like = is_receipt_like(before, m0, qr0)

    # ---- 几何校正（检测不到就整图 + 白边，绝不激进裁剪）----
    aligned, geom_info = im.warp_receipt(
        before, quad_info["quad"] if quad_info else None,
        max_side=int(options.get("max_side", 1400)), white_margin=12)

    diag = {
        "wb": wb_info, "glare": glare, "fog": fog, "blur_cue": round(blur_cue, 2),
        "geometry": geom_info, "quad": {k: v for k, v in (quad_info or {}).items() if k != "quad"},
        "qr_before": qr0, "edge_clip_ratio": round(edge_clip, 5),
        "key_line_clipped": key_line_clipped, "receipt_like": receipt_like,
        "metrics_before": m0,
    }

    # ---- 增强 + 过度增强质量门（风险触发时用温和参数重做一次）----
    m_aligned = im.image_metrics(aligned)
    enhanced, steps = _build_enhanced(aligned, diag, mild=False, core_mask=core_mask)
    m1 = im.image_metrics(enhanced)
    over = im.over_enhancement_flags(aligned, enhanced, m_aligned, m1)
    relaxed = False
    if over["over_enhanced_risk"]:
        enhanced_mild, steps_mild = _build_enhanced(aligned, diag, mild=True, core_mask=core_mask)
        m1_mild = im.image_metrics(enhanced_mild)
        over_mild = im.over_enhancement_flags(aligned, enhanced_mild, m_aligned, m1_mild)
        if not over_mild["over_enhanced_risk"]:
            enhanced, steps, over, relaxed, m1 = (
                enhanced_mild, steps_mild, over_mild, True, m1_mild)
    diag["chain"] = steps
    diag["over_enhancement"] = over
    diag["auto_relaxed"] = relaxed

    qr1 = (im.check_qr(enhanced) if qr_enabled
           else {"found": False, "decoded": False, "skipped": True})
    if qr_enabled and not qr1.get("decoded") and qr_thorough:
        qr1_thorough = im.check_qr(enhanced, thorough=True)
        if qr1_thorough.get("decoded"):
            qr1 = qr1_thorough
    diag["qr_after"] = qr1
    diag["border_paper_fraction"] = round(border_paper, 3)

    binary = im.adaptive_binarize(enhanced) if options.get("binary") else None

    if options.get("save_path"):
        path = Path(options["save_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(path.suffix or ".png", enhanced)
        if ok:
            buf.tofile(str(path))

    # ---- 业务标签判定（优先级：不可用 > 跳过 > 尺寸残缺 > 高光重拍 >
    #      错误增强灰雾 > 色偏 > 文字糊化 > 正常增强）----
    issues: list[str] = []
    label = im.LABEL_ENHANCE

    if not receipt_like:
        label = im.LABEL_SKIP
        issues.append("未检测到票据版面/文字结构，跳过增强")
    else:
        geometry_fault = False
        tight_paper_frame = border_paper >= BORDER_PAPER_MIN
        if quad_info is None:
            # 满框且边带以纸张为主：边带出现被切断的深色笔画/模块才是裁切
            if tight_paper_frame and edge_clip >= EDGE_CLIP_RATIO:
                geometry_fault = True
        else:
            # 检测到纸张四边形：四边形贴画面边且边带确实有切断内容才算残缺
            if quad_info.get("touches_border") and edge_clip >= EDGE_CLIP_RATIO:
                geometry_fault = True
        # QR 残缺需“输入解不出 + 增强后仍解不出 + 边带切断且是紧裁纸框”
        if (not geometry_fault and tight_paper_frame
                and qr0.get("found") and not qr0.get("decoded")
                and not qr1.get("decoded") and edge_clip >= EDGE_CLIP_RATIO):
            geometry_fault = True
        if geometry_fault:
            label = im.LABEL_SIZE_MISMATCH
            issues.append("票据边缘内容被裁或二维码残缺，判定尺寸不符")

        elif key_line_clipped and (glare["core_ratio"] >= GLARE_CORE_RATIO
                                   or glare["blob_ratio"] >= GLARE_CORE_RATIO):
            label = im.LABEL_RETRY
            issues.append("灯光高光硬裁切覆盖金额行，关键信息不可恢复，需重新拍摄")

        elif fog["gray_fog"]:
            label = im.LABEL_OVER_ENHANCED
            issues.append("输入为动态范围被压平的灰雾增强产物，按过度/错误增强处理")

        elif wb_info["cast_score"] >= CAST_SCORE_THRESHOLD:
            label = im.LABEL_COLOR_CAST
            issues.append(f"纸张色温离散度 {wb_info['cast_score']:.3f} 超阈值，存在色偏")

        elif blur_cue < BLUR_FOCUS_MAX:
            label = im.LABEL_TEXT_BLUR
            issues.append(f"小字区域锐度指标 {blur_cue:.1f} 低于阈值 {BLUR_FOCUS_MAX}，文字糊化")

        else:
            label = im.LABEL_ENHANCE
            if glare["blob_ratio"] >= 0.001 or glare["core_ratio"] >= 0.001:
                issues.append("检测到灯光反光，已做高光修复与光照归一化")
            if wb_info["cast_score"] >= CAST_SCORE_THRESHOLD * 0.6:
                issues.append("已做轻度白平衡校正")
            if m0["shadow_ratio"] >= 0.18 or m0["tone_spread"] < 170:
                issues.append("逆光/低动态范围，已做色阶与 CLAHE 恢复")
            if denoise_info_denoised(steps):
                issues.append("已做保边去噪与文字向锐化")

    diag["decision_thresholds"] = {
        "cast": CAST_SCORE_THRESHOLD, "glare_core": GLARE_CORE_RATIO,
        "edge_clip": EDGE_CLIP_RATIO, "blur_focus": BLUR_FOCUS_MAX,
    }
    return ReceiptResult(
        label=label, category=im.LABEL_NAMES[label], issues=issues,
        enhanced=enhanced, metrics_before=m0, metrics_after=m1,
        diagnosis=diag, binary=binary, output_path=options.get("save_path"))


def denoise_info_denoised(steps: dict) -> bool:
    return bool(steps.get("denoise", {}).get("denoised"))


def process_image_record(item: dict, options: dict | None = None) -> dict:
    """处理一个图像业务记录，返回可 JSON 序列化的结果字典。

    单条记录的异常被隔离为 label=2，不影响同批其他记录（批量容错）。
    """
    opts = dict(options or {})
    source = None
    for key in im.IMAGE_KEYS:
        if key in item and item[key] is not None:
            source = item[key]
            break
    if source is None:
        return {"label": im.LABEL_SKIP, "category": im.LABEL_NAMES[im.LABEL_SKIP],
                "issues": ["记录中没有图像字段"], "error": "missing_image"}
    # 记录级选项覆盖批次选项
    for key in ("focus_box", "geometry", "binary", "save_path", "max_side"):
        if key in item and item[key] is not None:
            opts[key] = item[key]
    try:
        result = enhance_image(source, opts)
    except im.ReceiptImageError as exc:
        return {"label": im.LABEL_FAILED, "category": im.LABEL_NAMES[im.LABEL_FAILED],
                "issues": [f"图像无法解码：{exc}"], "error": "decode_failed"}
    except Exception as exc:  # 隔离任何处理异常，保证批量不中断
        return {"label": im.LABEL_FAILED, "category": im.LABEL_NAMES[im.LABEL_FAILED],
                "issues": [f"处理失败：{type(exc).__name__}: {exc}"], "error": "processing_error"}
    return result.to_dict(include_image=False)
