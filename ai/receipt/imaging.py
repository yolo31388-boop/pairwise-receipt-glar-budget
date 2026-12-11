"""票据图像的加载、质量度量与增强算子。

本模块只包含无状态的纯图像函数：同一张输入图在任何批次、任何时刻、
任何调用顺序下结果都一致；不持有跨记录的亮度/色温/计数状态。
所有数组约定为 OpenCV 的 BGR、uint8（加载入口会把 PIL/RGB/灰度/字节
统一到这个约定）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 业务标签空间（与仓库固定探针的 0..7 口径一致）
LABEL_ENHANCE = 0        # 增强：票据有效，增强后通过质量门
LABEL_SKIP = 1          # 跳过：不是票据 / 已达标无需处理
LABEL_FAILED = 2        # 失败：图像无法解码或处理异常
LABEL_OVER_ENHANCED = 3  # 过度增强 / 错误增强产物（灰雾、光晕、裁切高光）
LABEL_TEXT_BLUR = 4     # 文字糊化：小字/笔画锐度不足
LABEL_COLOR_CAST = 5    # 色偏：偏蓝/偏黄等色温异常
LABEL_SIZE_MISMATCH = 6  # 尺寸不符：边缘内容被裁、二维码残缺
LABEL_RETRY = 7         # 需重试：关键信息（如金额行）被高光彻底吞没

LABEL_NAMES = {
    LABEL_ENHANCE: "enhance",
    LABEL_SKIP: "skip",
    LABEL_FAILED: "failed",
    LABEL_OVER_ENHANCED: "over_enhanced",
    LABEL_TEXT_BLUR: "text_blurred",
    LABEL_COLOR_CAST: "color_cast",
    LABEL_SIZE_MISMATCH: "size_mismatch",
    LABEL_RETRY: "retry",
}

IMAGE_KEYS = ("image", "img", "image_array", "array", "photo", "picture",
              "path", "image_path", "file", "filename", "file_path",
              "bytes", "data", "encoded")


class ReceiptImageError(ValueError):
    """输入不是可解码的票据图像。"""


# ---------------------------------------------------------------------------
# 加载与转换
# ---------------------------------------------------------------------------

def load_bgr(source: Any) -> np.ndarray:
    """把路径 / bytes / ndarray / PIL 图像统一成 BGR uint8。"""
    if source is None:
        raise ReceiptImageError("图像输入为空")

    # PIL.Image
    if hasattr(source, "mode") and hasattr(source, "size") and hasattr(source, "convert"):
        try:
            from PIL import Image  # noqa: F401
            rgb = np.asarray(source.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception as exc:  # pragma: no cover - 依赖异常路径
            raise ReceiptImageError(f"PIL 图像转换失败: {exc}") from exc

    if isinstance(source, np.ndarray):
        return _normalize_array(source)

    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bytes(source), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ReceiptImageError("字节不是可解码的图像")
        return img

    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise ReceiptImageError(f"图像文件不存在: {p}")
        # fromfile + imdecode 对中文/空格路径比 cv2.imread 更稳
        buf = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ReceiptImageError(f"无法解码图像: {p}")
        return img

    raise ReceiptImageError(f"不支持的图像输入类型: {type(source).__name__}")


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        f = arr
        if np.isfinite(f).all() and float(f.max()) <= 1.5:
            f = f * 255.0
        arr = np.clip(f, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = arr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return np.clip(bgr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr)
    raise ReceiptImageError(f"不支持的数组形状: {arr.shape}")


def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# 度量：全部是只读、确定性的统计
# ---------------------------------------------------------------------------

def hsv_of(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)


def paper_mask(img_bgr: np.ndarray) -> np.ndarray:
    """估计纸张像素：画面中最亮、低饱和的大片区域。"""
    hsv = hsv_of(img_bgr)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    v_cut = float(np.percentile(v, 55))
    mask = ((v >= max(120, v_cut - 10)) & (s <= 90)).astype(np.uint8) * 255
    if float(mask.mean()) / 255.0 < 0.02:
        mask = ((v >= float(np.percentile(v, 70))) & (s <= 140)).astype(np.uint8) * 255
    return mask


def white_balance_gains(img_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """用纸张（近中性灰白）估计光照的 BGR 通道增益。

    返回 gains（长度 3，B/G/R，把纸色拉回三者均值）与诊断量。
    """
    mask = paper_mask(img_bgr) > 0
    if int(mask.sum()) < 64:
        means = img_bgr.reshape(-1, 3).mean(axis=0)
        source = "gray_world"
    else:
        means = img_bgr[mask].mean(axis=0)
        source = "paper"
    gray = float(means.mean())
    gains = np.clip(gray / np.maximum(means, 1.0), 0.55, 1.9)
    spread = float(means.max() - means.min())
    cast_score = float(np.std(means) / max(gray, 1.0))
    return gains.astype(np.float32), {
        "means_bgr": [round(float(x), 2) for x in means],
        "neutral_target": round(gray, 2),
        "gains_bgr": [round(float(x), 4) for x in gains],
        "cast_score": round(cast_score, 4),
        "cast_spread": round(spread, 2),
        "estimator": source,
    }


def apply_channel_gains(img_bgr: np.ndarray, gains: np.ndarray) -> np.ndarray:
    f = img_bgr.astype(np.float32) * gains[None, None, :]
    return np.clip(f, 0, 255).astype(np.uint8)


def laplacian_focus(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())


def text_stroke_energy(img_bgr: np.ndarray) -> float:
    """文字笔画区域的梯度能量：衡量小字边缘是否还在。

    先取暗于阈值的像素作为文字掩膜（票据正文是深色字），在其膨胀邻域内
    统计 Sobel 梯度均值。比全局 Laplacian 方差更不容易被纸纹/背景带偏。
    """
    gray = to_gray(img_bgr)
    dark = (gray < 130).astype(np.uint8) * 255
    if int((dark > 0).sum()) < 64:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    region = cv2.dilate(dark, kernel, iterations=1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    vals = mag[region > 0]
    return float(vals.mean()) if vals.size else 0.0


def noise_level(gray: np.ndarray) -> float:
    """估计平坦纸面的高频噪声标准差（对文字边缘鲁棒）。

    先取 3x3 高斯残差，只在 Sobel 梯度很小的平坦像素上用 MAD 估计，
    避免把笔画边缘误算成噪声。
    """
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray.astype(np.float32) - blur.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    flat = cv2.magnitude(gx, gy) < 9.0
    vals = residual[flat]
    if vals.size < 256:
        vals = residual.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return float(1.4826 * mad) if mad > 1e-3 else float(vals.std())


def border_dark_ratio(gray: np.ndarray, band: int = 6) -> float:
    """四周边带里“被切断的深色笔画/模块”占比（相对该条带纸面中位数）。

    不用绝对灰度阈值：逆光照片的边缘纸面可能整体偏暗，但那是均匀光照，
    中位数也低，不会被误判成内容裁切；只有明显比边带背景暗的笔画/二维码
    模块贴到边界时才计分。
    """
    h, w = gray.shape
    band = min(band, max(2, min(h, w) // 20))
    strips = (gray[:band, :], gray[-band:, :], gray[:, :band], gray[:, -band:])
    ratios = []
    for strip in strips:
        if strip.size == 0:
            continue
        median = float(np.median(strip))
        stroke_threshold = min(150.0, median - 45.0)
        ratios.append(float((strip < stroke_threshold).mean()))
    return float(sum(ratios) / len(ratios)) if ratios else 0.0


def percentile_spread(gray: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> tuple[float, float, float]:
    lo_v = float(np.percentile(gray, lo))
    hi_v = float(np.percentile(gray, hi))
    return lo_v, hi_v, hi_v - lo_v


def image_metrics(img_bgr: np.ndarray) -> dict[str, float]:
    gray = to_gray(img_bgr)
    hsv = hsv_of(img_bgr)
    q = np.quantile(gray, [0.005, 0.995])
    lo, hi = float(q[0]), float(q[1])
    return {
        "mean_l": round(float(hsv[:, :, 2].mean()), 2),
        "mean_s": round(float(hsv[:, :, 1].mean()), 2),
        "gray_std": round(float(gray.std()), 2),
        "p05": round(lo, 2),
        "p995": round(hi, 2),
        "tone_spread": round(hi - lo, 2),
        "clip_ratio": round(float((img_bgr >= 250).all(axis=2).mean()), 5),
        "shadow_ratio": round(float((hsv[:, :, 2] < 45).mean()), 4),
        "focus_lapvar": round(laplacian_focus(gray), 2),
        "text_energy": round(text_stroke_energy(img_bgr), 2),
        "noise_sigma": round(noise_level(gray), 2),
        "border_dark_ratio": round(border_dark_ratio(gray), 5),
        "edge_density": round(float((cv2.Canny(gray, 50, 150) > 0).mean()), 5),
    }


# ---------------------------------------------------------------------------
# 几何：票据四边形检测 / 透视校正 / 边距保护
# ---------------------------------------------------------------------------

def order_quad(points: np.ndarray) -> np.ndarray:
    """把 4 个点排序成 左上、右上、右下、左下。"""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # TL: x+y 最小
    rect[2] = pts[np.argmax(s)]   # BR: x+y 最大
    d = np.diff(pts, axis=1).reshape(-1)  # y - x
    rect[1] = pts[np.argmin(d)]   # TR: y-x 最小
    rect[3] = pts[np.argmax(d)]   # BL: y-x 最大
    return rect


def detect_receipt_quad(img_bgr: np.ndarray) -> dict | None:
    """检测纸张外轮廓四边形。

    返回 {quad: 4x2, score, source}；检测不到可靠四边形时返回 None，
    调用方回退到整图（绝不做激进的中心裁剪）。
    """
    h, w = img_bgr.shape[:2]
    gray = to_gray(img_bgr)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(h * w)
    best = None
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        area = float(cv2.contourArea(contour))
        if area < 0.12 * frame_area:
            continue
        peri = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        quad = None
        source = "polygon"
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
        else:
            rect = cv2.minAreaRect(contour)
            if rect[1][0] * rect[1][1] < 0.12 * frame_area:
                continue
            quad = cv2.boxPoints(rect).astype(np.float32)
            source = "min_area_rect"
        if quad is None:
            continue
        ordered = order_quad(quad)
        # 四边形面积（鞋带公式）与边框贴近度，用于评分
        qarea = abs(float(np.dot(ordered[:, 0], np.roll(ordered[:, 1], 1))
                         - np.dot(ordered[:, 1], np.roll(ordered[:, 0], 1)))) / 2.0
        margin = min(float(ordered[:, 0].min()), float(w - ordered[:, 0].max()),
                     float(ordered[:, 1].min()), float(h - ordered[:, 1].max()))
        touches_border = margin < 0.01 * min(h, w)
        score = qarea / frame_area - (0.15 if touches_border else 0.0)
        cand = {"quad": ordered, "score": round(score, 4), "source": source,
                "area_ratio": round(qarea / frame_area, 4), "touches_border": touches_border}
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


def warp_receipt(img_bgr: np.ndarray, quad: np.ndarray | None,
                 max_side: int = 1400, white_margin: int = 12) -> tuple[np.ndarray, dict]:
    """按四边形透视拉正；无四边形时原样返回（不做任何裁剪/加边）。

    透视校正后统一加白色安全边距，保证边缘文字/二维码不会在重采样中
    被切掉；无边框四边形（满框票据）不加边，避免人造纯白框干扰高光检测。
    """
    h, w = img_bgr.shape[:2]
    if quad is None:
        return img_bgr, {"warped": False, "quad_source": "full_frame",
                         "margin": 0, "size": list(img_bgr.shape[:2])}

    q = order_quad(quad)
    top_w = float(np.linalg.norm(q[1] - q[0]))
    bot_w = float(np.linalg.norm(q[2] - q[3]))
    left_h = float(np.linalg.norm(q[3] - q[0]))
    right_h = float(np.linalg.norm(q[2] - q[1]))
    out_w = max(120, int(max(top_w, bot_w)))
    out_h = max(120, int(max(left_h, right_h)))
    scale = min(1.0, max_side / max(out_w, out_h))
    out_w, out_h = max(120, int(out_w * scale)), max(120, int(out_h * scale))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    src = q.astype(np.float32) * scale
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_bgr, matrix, (out_w, out_h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    out = cv2.copyMakeBorder(warped, white_margin, white_margin, white_margin, white_margin,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return out, {"warped": True, "quad_source": "detected", "margin": white_margin,
                 "size": list(out.shape[:2])}


# ---------------------------------------------------------------------------
# 二维码 / 残缺检测
# ---------------------------------------------------------------------------

_QR_DETECTOR = cv2.QRCodeDetector()


def check_qr(img_bgr: np.ndarray, thorough: bool = False) -> dict:
    """尝试解码二维码。

    默认只跑一次 detectAndDecodeMulti（单码/多码都覆盖，速度快）；
    thorough=True 时追加 2x 放大、自适应二值化形态与单码解码，用于
    透视校正后的困难 QR。
    """
    gray = to_gray(img_bgr)
    candidates: list[np.ndarray] = [img_bgr]
    if thorough:
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        candidates.append(cv2.cvtColor(up, cv2.COLOR_GRAY2BGR))
        try:
            bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 15)
            candidates.append(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))
        except cv2.error:
            pass

    for idx, cand in enumerate(candidates):
        try:
            result = _QR_DETECTOR.detectAndDecodeMulti(cand)
            ok, texts = result[0], result[1]
            if ok and any(t for t in texts):
                return {"found": True, "decoded": True,
                        "text": next(t for t in texts if t),
                        "count": len([t for t in texts if t]), "attempt": idx}
        except cv2.error:
            pass
        if thorough:
            try:
                decoded = _QR_DETECTOR.detectAndDecode(cand)[0]  # cv2 5 返回 3 元组
                if decoded:
                    return {"found": True, "decoded": True, "text": decoded, "count": 1, "attempt": idx}
            except cv2.error:
                pass
    # 解码失败不代表没有二维码：报告检测到的定位图案线索
    finders = count_qr_finders(gray)
    return {"found": finders >= 1, "decoded": False, "text": "", "count": 0,
            "finder_like": finders}


def border_paper_fraction(img_bgr: np.ndarray, band: int = 8) -> float:
    """四周边带中属于纸张（亮、低饱和）的像素比例，用于区分紧裁票据与桌面背景。"""
    h, w = img_bgr.shape[:2]
    band = min(band, max(2, min(h, w) // 20))
    mask = paper_mask(img_bgr) > 0
    strips = (mask[:band, :], mask[-band:, :], mask[:, :band], mask[:, -band:])
    ratios = [float(s.mean()) for s in strips if s.size]
    return float(sum(ratios) / len(ratios)) if ratios else 0.0


def count_qr_finders(gray: np.ndarray) -> int:
    """统计类似 QR 三个回字形定位符的嵌套方形轮廓数量（粗略但可解释）。"""
    try:
        bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        contours, hierarchy = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    except cv2.error:
        return 0
    if hierarchy is None:
        return 0
    hier = hierarchy[0]
    count = 0
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) < 25:
            continue
        child = hier[i][2]
        if child == -1:
            continue
        grand = hier[child][2]
        if grand == -1:
            continue
        outer = cv2.boundingRect(contour)
        inner = cv2.boundingRect(contours[child])
        ox, oy, ow, oh = outer
        ix, iy, iw, ih = inner
        if ow == 0 or oh == 0:
            continue
        aspect = ow / max(oh, 1)
        ratio = (iw * ih) / max(ow * oh, 1)
        if 0.8 <= aspect <= 1.25 and 0.12 <= ratio <= 0.75:
            count += 1
    return min(count, 3)


# ---------------------------------------------------------------------------
# 增强算子链（按故障类型自适应，参数保守，优先保小字）
# ---------------------------------------------------------------------------

def correct_white_balance(img_bgr: np.ndarray, gains: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    if gains is None:
        gains, info = white_balance_gains(img_bgr)
    else:
        info = {"gains_bgr": [round(float(x), 4) for x in gains]}
    return apply_channel_gains(img_bgr, gains), info


def specular_core_mask(img_bgr: np.ndarray) -> np.ndarray:
    """真正被灯光硬裁切的高光核心：三通道都接近 255 且几乎无色差。

    只抓信息已经丢失的纯白核；柔和光晕里的近白纸面不归这里管
    （交给光照归一化 + CLAHE 恢复）。偏色纸在通道裁切后通道间差异大、
    最低通道低，不会被误判。
    """
    b, g, r = img_bgr[:, :, 0], img_bgr[:, :, 1], img_bgr[:, :, 2]
    cmin = np.minimum(np.minimum(b, g), r)
    cmax = np.maximum(np.maximum(b, g), r)
    clipped_white = (cmin >= 253) & ((cmax - cmin) <= 8)
    mask = clipped_white.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    return mask


def highlight_blob_ratio(mask: np.ndarray, min_area: int = 300) -> float:
    """面积超过 min_area 的高光连通块占整图比例（区分局部灯团与零散白点）。"""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    total = int(img_area(mask))
    if count <= 1 or total == 0:
        return 0.0
    blob = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)
               if int(stats[i, cv2.CC_STAT_AREA]) >= min_area)
    return round(blob / float(mask.shape[0] * mask.shape[1]), 5)


def img_area(mask: np.ndarray) -> int:
    return int(mask.shape[0] * mask.shape[1])


def _lowfreq_background(img_bgr: np.ndarray, target_width: int = 180,
                        blur_frac: float = 0.12) -> np.ndarray:
    """在小尺度上估计低频光照背景再放大，避免在全分辨率上跑超大核高斯。"""
    h, w = img_bgr.shape[:2]
    tw = max(24, min(target_width, w))
    th = max(24, int(round(h * tw / w)))
    small = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    k = max(3, int(min(tw, th) * blur_frac) | 1)
    if k % 2 == 0:
        k += 1
    bg_small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def glare_field_mask(img_bgr: np.ndarray) -> np.ndarray:
    """较宽的反光区域（含柔和光晕），用于可视化与 ROI 度量。

    相对低频背景找局部显著偏亮的中性区域。
    """
    gray = to_gray(img_bgr)
    bg = to_gray(_lowfreq_background(img_bgr))
    excess = gray.astype(np.int16) - bg.astype(np.int16)
    mask = ((excess >= 18) & (gray >= 205)).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)), iterations=2)


def suppress_glare(img_bgr: np.ndarray, core_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """压制灯光反光：硬裁切核心用 Telea 修复，宽光晕交给光照归一化。

    core_mask 可由调用方在白平衡之前的原图上算好传入（白平衡的通道增益
    会把 255 白核压到检测阈值以下）；形状不符或未传时在当前图上重算。
    """
    if core_mask is None or core_mask.shape != img_bgr.shape[:2]:
        core = specular_core_mask(img_bgr)
    else:
        core = core_mask
    core_ratio = float((core > 0).mean())
    out = img_bgr
    inpainted = False
    if int((core > 0).sum()) >= 16:
        out = cv2.inpaint(img_bgr, core, 5, cv2.INPAINT_TELEA)
        inpainted = True
    return out, {"core_ratio": round(core_ratio, 5), "inpaint_core": inpainted,
                 "core_pixels": int((core > 0).sum())}


def flatten_illumination(img_bgr: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """大核背景除法归一化光照，压平灯下中间亮团 / 逆光渐变。

    与原图按 strength 混合，避免暗部噪声被除法放大。
    """
    bg = _lowfreq_background(img_bgr, target_width=200, blur_frac=0.5)
    f = img_bgr.astype(np.float32) / (bg.astype(np.float32) + 1.0) * 235.0
    normalized = np.clip(f, 0, 255)
    blended = normalized * strength + img_bgr.astype(np.float32) * (1.0 - strength)
    return np.clip(blended, 0, 255).astype(np.uint8)


def stretch_levels(img_bgr: np.ndarray, low_p: float = 0.5, high_p: float = 99.5) -> np.ndarray:
    """逐通道百分位色阶拉伸，把发灰/低动态范围拉回全动态。"""
    f = img_bgr.astype(np.float32)
    out = np.empty_like(f)
    for c in range(3):
        channel = f[:, :, c]
        lo = float(np.percentile(channel, low_p))
        hi = float(np.percentile(channel, high_p))
        if hi - lo < 1.0:
            out[:, :, c] = channel
        else:
            out[:, :, c] = np.clip((channel - lo) * 255.0 / (hi - lo), 0, 255)
    return out.astype(np.uint8)


def clahe_luminance(img_bgr: np.ndarray, clip_limit: float = 2.0,
                    tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def denoise_text_safe(img_bgr: np.ndarray, noise_sigma: float) -> tuple[np.ndarray, dict]:
    """保边去噪：噪声明显时用双边滤波（边缘保持、速度快），强度随噪声受限。

    刻意不用大强度非局部均值/强模糊——那正是“纸纹没了、小字糊成一片”
    的典型来源。
    """
    if noise_sigma < 4.5:
        return img_bgr, {"denoised": False, "strength": 0}
    sigma_color = float(min(34.0, max(14.0, noise_sigma * 2.6)))
    out = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=sigma_color, sigmaSpace=7)
    return out, {"denoised": True, "strength": round(sigma_color, 2)}


def unsharp_text(img_bgr: np.ndarray, sigma: float = 1.1,
                 amount: float = 0.65, threshold: int = 3) -> np.ndarray:
    """小半径 USM 强化笔画边缘（addWeighted 快速实现）。

    threshold 参数保留接口兼容；保守 amount + 小 sigma 本身就不会明显
    放大纸纹，质量门还会检查过冲。
    """
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
    sharp = cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)
    if threshold <= 0:
        return sharp
    # 只在差异足够大的像素上混合锐化结果，平纸区保持原样
    diff = cv2.absdiff(img_bgr, blur).max(axis=2)
    mask = (diff >= threshold).astype(np.uint8) * 255
    return np.where(mask[:, :, None] > 0, sharp, img_bgr)


def adaptive_binarize(img_bgr: np.ndarray, block: int = 31, c: float = 15.0) -> np.ndarray:
    gray = to_gray(img_bgr)
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, c)


def detect_gray_fog(img_bgr: np.ndarray) -> dict:
    """识别“增强完整体发灰”的错误增强产物：动态范围被压平、反差低。"""
    gray = to_gray(img_bgr)
    lo, hi, spread = percentile_spread(gray, 1.0, 99.0)
    std = float(gray.std())
    mean_l = float(hsv_of(img_bgr)[:, :, 2].mean())
    fog = bool(spread < 150 and std < 48 and 110 < mean_l < 215)
    return {"gray_fog": fog, "tone_spread": round(spread, 2),
            "gray_std": round(std, 2), "mean_l": round(mean_l, 2)}


def over_enhancement_flags(before: np.ndarray, after: np.ndarray,
                          before_metrics: dict | None = None,
                          after_metrics: dict | None = None) -> dict:
    """增强副作用检查：高光裁切比例、纸区噪声放大、边缘过冲。"""
    bm = before_metrics or image_metrics(before)
    am = after_metrics or image_metrics(after)
    clip_jump = am["clip_ratio"] - bm["clip_ratio"]
    noise_jump = am["noise_sigma"] - bm["noise_sigma"]
    # 边缘过冲：强锐化后梯度最大值/均值异常抬高
    g0 = cv2.Sobel(to_gray(before), cv2.CV_32F, 1, 0, ksize=3)
    g1 = cv2.Sobel(to_gray(after), cv2.CV_32F, 1, 0, ksize=3)
    overshoot = float(np.percentile(np.abs(g1), 99.9) /
                     max(float(np.percentile(np.abs(g0), 99.9)), 1e-6))
    return {
        "clip_ratio_before": bm["clip_ratio"],
        "clip_ratio_after": am["clip_ratio"],
        "clip_jump": round(clip_jump, 5),
        "noise_jump": round(noise_jump, 2),
        "gradient_overshoot_ratio": round(overshoot, 2),
        "over_enhanced_risk": bool(clip_jump > 0.02 or noise_jump > 6.0 or overshoot > 2.2),
    }
