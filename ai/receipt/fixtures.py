"""可控的票据样例与六类拍摄故障场景生成器。

这些合成样例用于在没有真实照片时提供可重复的回归基准：每张样例都由
真实的中文票据版面（PIL 排版 + cv2 生成的可解码 QR）经像素级退化得到，
退化方式对应题面描述的六类故障。仓库 tests/fixtures/real_receipts 下另放
从公开手机拍摄票据数据集精选的真实照片，selfcheck 会同时跑两条线。
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import imaging as im

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = Path(__file__).resolve().parent / "assets"
BUNDLED_FONT = ASSET_DIR / "wqy-microhei.ttc"
REAL_DIR = ROOT / "tests" / "fixtures" / "real_receipts"

_FONT_CANDIDATES = [
    BUNDLED_FONT,
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/tmp/fontdl/extracted/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def font_path() -> Path:
    for candidate in _FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    return _FONT_CANDIDATES[-1]


@functools.lru_cache(maxsize=16)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(font_path()), size)
    except Exception:
        return ImageFont.load_default()


@dataclass
class Scenario:
    key: str
    title: str
    symptom: str
    image: np.ndarray                 # 输入“手机照片”，BGR uint8
    clean: np.ndarray                 # 未退化底版（对照用）
    expect_label: int
    amount_box: tuple[int, int, int, int] | None = None
    qr_box: tuple[int, int, int, int] | None = None
    legacy_output: np.ndarray | None = None   # 旧链路对应错误产物（回归对照）
    tags: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 版面渲染
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def qr_matrix(text: str = "https://reimburse.example.com/receipt/12850",
              version: int = 5) -> np.ndarray:
    params = cv2.QRCodeEncoder_Params()
    params.version = version
    try:
        params.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
    except Exception:
        pass
    encoder = cv2.QRCodeEncoder_create(params)
    return np.array(encoder.encode(text), dtype=np.uint8)


def qr_pil(size_px: int = 150, quiet_modules: int = 4) -> Image.Image:
    qr = qr_matrix()
    q = cv2.copyMakeBorder(qr, quiet_modules, quiet_modules, quiet_modules,
                           quiet_modules, cv2.BORDER_CONSTANT, value=255)
    scale = max(1, size_px // q.shape[0])
    big = cv2.resize(q, (q.shape[1] * scale, q.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)
    if big.ndim == 2:
        return Image.fromarray(big, mode="L").convert("RGB")
    return Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))


ITEMS = [
    ("矿泉水 550ml", "2", "3.00", "6.00"),
    ("红烧牛肉面", "1", "28.00", "28.00"),
    ("抽纸 三包", "1", "12.50", "12.50"),
    ("折叠雨伞", "1", "45.00", "45.00"),
    ("五号电池", "2", "8.00", "16.00"),
    ("一次性筷子", "2", "1.00", "2.00"),
]


def render_receipt(seed: int = 11, width: int = 900, height: int = 1240
                   ) -> tuple[np.ndarray, dict]:
    """渲染一张中文报销票据，返回 BGR 图与关键区域坐标（像素）。"""
    rng = np.random.RandomState(seed)
    paper = Image.new("RGB", (width, height), (248, 246, 240))
    draw = ImageDraw.Draw(paper)

    f_title = load_font(46)
    f_sub = load_font(22)
    f_head = load_font(24)
    f_row = load_font(25)
    f_price = load_font(24)
    f_total = load_font(36)
    f_small = load_font(20)

    def center_text(y, text, font, fill=(30, 30, 30)):
        box = draw.textbbox((0, 0), text, font=font)
        tw = box[2] - box[0]
        draw.text(((width - tw) // 2, y), text, font=font, fill=fill)
        return y + (box[3] - box[1])

    y = 34
    y = center_text(y, "鑫隆便利商店", f_title, (20, 20, 20)) + 10
    y = center_text(y, "XINLONG CONVENIENCE STORE", f_sub, (90, 90, 90)) + 6
    y = center_text(y, "上海市浦东新区张江路 88 号", f_head, (60, 60, 60)) + 2
    y = center_text(y, "电话 021-5888-1234", f_small, (90, 90, 90)) + 14

    draw.line((60, y, width - 60, y), fill=(40, 40, 40), width=2)
    y += 14
    draw.text((64, y), "订单号：XS20261212018", font=f_small, fill=(70, 70, 70))
    draw.text((width - 300, y), "2026-12-12 18:42", font=f_small, fill=(70, 70, 70))
    y += 38
    draw.line((60, y, width - 60, y), fill=(120, 120, 120), width=1)
    y += 12

    # 表头
    draw.text((64, y), "商品", font=f_head, fill=(30, 30, 30))
    draw.text((380, y), "数量", font=f_head, fill=(30, 30, 30))
    draw.text((520, y), "单价", font=f_head, fill=(30, 30, 30))
    draw.text((720, y), "金额", font=f_head, fill=(30, 30, 30))
    y += 44
    draw.line((60, y, width - 60, y), fill=(150, 150, 150), width=1)
    y += 10

    for name, qty, price, amount in ITEMS:
        draw.text((64, y), name, font=f_row, fill=(25, 25, 25))
        draw.text((400, y), qty, font=f_price, fill=(25, 25, 25))
        draw.text((520, y), price, font=f_price, fill=(25, 25, 25))
        draw.text((700, y), amount, font=f_price, fill=(25, 25, 25))
        y += 52

    y += 6
    draw.line((60, y, width - 60, y), fill=(40, 40, 40), width=2)
    y += 16
    draw.text((64, y), "小计", font=f_head, fill=(40, 40, 40))
    draw.text((700, y), "107.50", font=f_price, fill=(40, 40, 40))
    y += 42
    draw.text((64, y), "税额（6%）", font=f_head, fill=(40, 40, 40))
    draw.text((700, y), "6.38", font=f_price, fill=(40, 40, 40))
    y += 48

    amount_y0 = y - 6
    amount_text = "合计金额  TOTAL：¥128.50"
    draw.text((60, y), amount_text, font=f_total, fill=(0, 0, 0))
    abox = draw.textbbox((60, y), amount_text, font=f_total)
    amount_box = (abox[0] - 8, abox[1] - 6, min(width - 40, abox[2] + 12), abox[3] + 8)
    # 金额行下划线，强化“那一行”
    draw.line((60, abox[3] + 6, width - 60, abox[3] + 6), fill=(0, 0, 0), width=3)
    y = abox[3] + 26

    draw.text((64, y), "支付方式：微信支付（已付款）", font=f_head, fill=(40, 40, 40))
    y += 40
    draw.text((64, y), "收银员：07    桌号：外带", font=f_small, fill=(80, 80, 80))
    y += 46

    # 二维码（右下角），留出白色 quiet zone 底
    qr_img = qr_pil(168)
    qx, qy = width - 230, height - 250
    draw.rectangle((qx - 14, qy - 14, qx + qr_img.width + 14, qy + qr_img.height + 40),
                   fill=(255, 255, 255))
    paper.paste(qr_img, (qx, qy))
    draw.text((qx - 6, qy + qr_img.height + 8), "扫码核验 / 开票", font=f_small, fill=(60, 60, 60))
    qr_box = (qx - 14, qy - 14, qx + qr_img.width + 14, qy + qr_img.height + 30)

    center_text(height - 70, "谢谢惠顾 · 欢迎再次光临", f_head, (70, 70, 70))

    # 纸纹：轻微颗粒 + 少量纤维丝 + 边缘自然暗角
    arr = np.asarray(paper).astype(np.float32)
    noise = rng.normal(0, 2.6, arr.shape[:2])[:, :, None]
    arr += noise
    for _ in range(120):
        x0 = int(rng.randint(0, width)); y0 = int(rng.randint(0, height))
        length = int(rng.randint(12, 60))
        shade = int(rng.randint(180, 235))
        cv2.line(arr, (x0, y0), (min(width - 1, x0 + length), y0 + int(rng.randint(-3, 4))),
                 (shade, shade, shade), 1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:height, 0:width]
    vig = 1.0 - 0.05 * (((xx - width / 2) / (width / 2)) ** 2
                        + ((yy - height / 2) / (height / 2)) ** 2)
    arr *= vig[:, :, None]
    bgr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    meta = {"amount_box": amount_box, "qr_box": qr_box, "width": width, "height": height}
    return bgr, meta


# ---------------------------------------------------------------------------
# 退化算子
# ---------------------------------------------------------------------------

def add_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    out = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def motion_blur(img: np.ndarray, length: int = 11, angle: float = 12.0) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, matrix, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def add_glare(img: np.ndarray, center: tuple[int, int], radius: int,
              max_alpha: float = 0.9, hard_core: int = 0, seed: int = 1) -> np.ndarray:
    """在 center 叠加径向白光；hard_core>0 时中心圆直接裁切到纯白。"""
    h, w = img.shape[:2]
    cx, cy = center
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    alpha = max_alpha * np.exp(-dist2 / (2.0 * (radius / 2.2) ** 2))
    # 大范围柔和光晕
    alpha = np.clip(alpha + 0.10 * np.exp(-dist2 / (2.0 * radius ** 2)), 0, 1)
    white = np.full_like(img, 255)
    out = img.astype(np.float32) * (1 - alpha[:, :, None]) + white.astype(np.float32) * alpha[:, :, None]
    if hard_core:
        cv2.circle(out, (cx, cy), hard_core, (255, 255, 255), thickness=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_backlight(img: np.ndarray, factor: float = 0.55, seed: int = 3) -> np.ndarray:
    """逆光：主体欠曝，带一角亮背景光与渐变。"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 0.75 + 0.45 * (xx / w) * (yy / h)
    out = img.astype(np.float32) * factor * grad[:, :, None]
    glow = np.exp(-(((xx - w * 0.92) ** 2 + (yy - h * 0.08) ** 2) / (2 * (w * 0.35) ** 2)))
    out += glow[:, :, None] * 60
    return add_noise(np.clip(out, 0, 255).astype(np.uint8), 6, seed)


def legacy_gray_enhance(img: np.ndarray) -> np.ndarray:
    """题面里“增强完整体发灰”的旧链路典型产物：线性抬黑压白、反差被压平。"""
    f = img.astype(np.float32) * 0.55 + 108.0
    return np.clip(f, 0, 255).astype(np.uint8)


def place_on_desk(receipt: np.ndarray, meta: dict, canvas_wh: tuple[int, int] = (1100, 1400),
                  seed: int = 5, angle: float = -4.0) -> tuple[np.ndarray, dict]:
    """把票据透视放到深色木纹桌面，模拟手机随手拍（四周有桌面、票据完整）。"""
    rng = np.random.RandomState(seed)
    cw, ch = canvas_wh
    desk = np.zeros((ch, cw, 3), np.uint8)
    base = np.array([86, 62, 44], dtype=np.float32)  # BGR 深木色
    grain = rng.normal(0, 7, (ch, cw, 1))
    for x in range(0, cw, 7):
        grain[:, x:x + 2] += rng.normal(0, 10)
    desk[:] = np.clip(base + grain, 0, 255).astype(np.uint8)
    # 木纹横线
    for _ in range(60):
        y = int(rng.randint(0, ch))
        cv2.line(desk, (0, y), (cw, y + int(rng.randint(-6, 6))), (60, 42, 30), 1, cv2.LINE_AA)

    rh, rw = receipt.shape[:2]
    scale = min((cw * 0.82) / rw, (ch * 0.80) / rh)
    r2 = cv2.resize(receipt, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_AREA)
    h2, w2 = r2.shape[:2]
    cx, cy = cw // 2 + int(rng.randint(-30, 30)), ch // 2 + int(rng.randint(-20, 20))
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = np.array([[-w2 / 2, -h2 / 2], [w2 / 2, -h2 / 2],
                        [w2 / 2, h2 / 2], [-w2 / 2, h2 / 2]])
    # 轻微透视，模拟角度
    persp = np.array([[1.0, 0.02 * rng.uniform(-1, 1)],
                       [0.02 * rng.uniform(-1, 1), 1.0]])
    transformed = corners @ rot.T @ persp.T
    dst = transformed + np.array([cx, cy])
    src = np.array([[0, 0], [w2 - 1, 0], [w2 - 1, h2 - 1], [0, h2 - 1]], dtype=np.float32)
    hom = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    photo = cv2.warpPerspective(r2, hom, (cw, ch), borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), hom, (cw, ch),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    desk[mask > 0] = photo[mask > 0]

    def map_box(box):
        if box is None:
            return None
        x0, y0, x1, y1 = box
        pts = np.array([[x0 * scale, y0 * scale], [x1 * scale, y0 * scale],
                        [x1 * scale, y1 * scale], [x0 * scale, y1 * scale]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts.reshape(1, -1, 2), hom).reshape(-1, 2)
        return tuple(int(v) for v in (mapped[:, 0].min(), mapped[:, 1].min(),
                                      mapped[:, 0].max(), mapped[:, 1].max()))

    return desk, {"amount_box": map_box(meta.get("amount_box")),
                  "qr_box": map_box(meta.get("qr_box"))}


def crop_old_center(photo: np.ndarray, cut_right: float = 0.16, cut_bottom: float = 0.20) -> np.ndarray:
    """复现旧管线的激进中心裁剪：右缘/下缘内容（含二维码）被切掉。"""
    h, w = photo.shape[:2]
    return photo[: int(h * (1 - cut_bottom)), : int(w * (1 - cut_right))].copy()


def tight_crop_qr_half(receipt: np.ndarray, meta: dict) -> np.ndarray:
    """源照片本身取景过紧：二维码只有一半在画面内。"""
    qx0, qy0, qx1, qy1 = meta["qr_box"]
    h, w = receipt.shape[:2]
    # 裁到二维码中线附近，并带上一点票据边缘
    x1 = min(w, int(qx0 + (qx1 - qx0) * 0.55))
    y1 = min(h, int(qy1 + 30))
    x0 = max(0, int(qx0 - 260))
    y0 = max(0, int(qy0 - 520))
    return receipt[y0:y1, x0:x1].copy()


# ---------------------------------------------------------------------------
# 场景集
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def base_receipt() -> tuple[np.ndarray, dict]:
    return render_receipt(seed=11)


def build_scenarios() -> dict[str, Scenario]:
    clean, meta = base_receipt()
    abox = meta["amount_box"]
    qbox = meta["qr_box"]
    ax = (abox[0] + abox[2]) // 2
    ay = (abox[1] + abox[3]) // 2
    scenarios: dict[str, Scenario] = {}

    healthy = add_noise(clean, 3.0, seed=1)
    scenarios["healthy"] = Scenario(
        "healthy", "正常清晰票据", "正常拍摄，轻度噪声", healthy, clean,
        im.LABEL_ENHANCE, abox, qbox, tags=["baseline"])

    glare_mid = add_glare(clean, (ax, ay), radius=210, max_alpha=0.80, seed=2)
    scenarios["glare_recoverable"] = Scenario(
        "glare_recoverable", "灯下反光（可恢复）", "中间一团白光压在金额行",
        glare_mid, clean, im.LABEL_ENHANCE, abox, qbox,
        tags=["glare"], detail={"center": (ax, ay)})

    glare_severe = add_glare(clean, (ax, ay), radius=230, max_alpha=0.97,
                             hard_core=52, seed=3)
    scenarios["glare_severe"] = Scenario(
        "glare_severe", "灯下强反光（金额行全白）", "金额那行完全看不见，关键像素硬裁切",
        glare_severe, clean, im.LABEL_RETRY, abox, qbox,
        tags=["glare", "retry"], detail={"center": (ax, ay), "hard_core": 52})

    blue = im.apply_channel_gains(clean, np.array([1.30, 0.97, 0.80], np.float32))
    blue = add_noise(blue, 3.5, seed=4)
    scenarios["cast_blue"] = Scenario(
        "cast_blue", "换角度偏蓝", "同一纸张冷色灯光下整体偏蓝", blue, clean,
        im.LABEL_COLOR_CAST, abox, qbox, tags=["cast", "angle"])

    yellow = im.apply_channel_gains(clean, np.array([0.70, 1.10, 1.24], np.float32))
    yellow = add_noise(yellow, 3.5, seed=5)
    scenarios["cast_yellow"] = Scenario(
        "cast_yellow", "换角度偏黄", "同一纸张暖色灯下整体偏黄", yellow, clean,
        im.LABEL_COLOR_CAST, abox, qbox, tags=["cast", "angle"])

    blurred = motion_blur(add_noise(clean, 9.0, seed=6), length=11, angle=12.0)
    blurred = cv2.GaussianBlur(blurred, (5, 5), 1.6)
    scenarios["text_blur"] = Scenario(
        "text_blur", "增强后小字糊化", "失焦+抖动+强平滑后纸纹清楚、小字糊成一片",
        blurred, clean, im.LABEL_TEXT_BLUR, abox, qbox,
        tags=["blur", "small_text"])

    desk_photo, desk_meta = place_on_desk(clean, meta, seed=7, angle=-4.0)
    old_crop = crop_old_center(desk_photo)
    scenarios["crop_recoverable"] = Scenario(
        "crop_recoverable", "边缘被裁/二维码只剩一半（源图完整）",
        "旧裁剪丢了右缘二维码；新链路应从完整照片重新检测四边形",
        desk_photo, desk_photo, im.LABEL_ENHANCE,
        desk_meta["amount_box"], desk_meta["qr_box"],
        legacy_output=old_crop, tags=["crop", "qr", "geometry"])

    half_qr = tight_crop_qr_half(clean, meta)
    scenarios["qr_half_source"] = Scenario(
        "qr_half_source", "二维码在源图中只剩一半", "取景过紧，二维码物理残缺",
        half_qr, half_qr, im.LABEL_SIZE_MISMATCH, None, None,
        tags=["crop", "qr", "size"])

    backlit = add_backlight(clean, factor=0.55, seed=8)
    gray_bad = legacy_gray_enhance(backlit)
    scenarios["backlit_gray"] = Scenario(
        "backlit_gray", "逆光增强完整体发灰", "逆光照片经错误增强后灰雾一片",
        backlit, clean, im.LABEL_ENHANCE, abox, qbox,
        legacy_output=gray_bad, tags=["backlight", "tone"])

    scenarios["bad_gray_artifact"] = Scenario(
        "bad_gray_artifact", "灰雾增强产物再处理", "把旧链路发灰结果作为输入记录",
        gray_bad, clean, im.LABEL_OVER_ENHANCED, abox, qbox,
        tags=["over_enhanced", "gray_fog"], detail={"from": "backlit_gray"})

    return scenarios


def build_batch_images(n: int = 60, seed: int = 20261212,
                       size: tuple[int, int] = (520, 720)) -> list[np.ndarray]:
    """生成 n 张逐张独立光照的票据图，用于批量状态漂移回归。

    用较小尺寸：批量回归关注的是“跨记录状态/亮度漂移”，不是分辨率性能。
    """
    clean, _ = base_receipt()
    if size is not None:
        clean = cv2.resize(clean, size, interpolation=cv2.INTER_AREA)
    rng = np.random.RandomState(seed)
    images = []
    for i in range(n):
        factor = float(rng.uniform(0.82, 1.16))
        img = np.clip(clean.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        gains = np.array([rng.uniform(0.94, 1.06), rng.uniform(0.96, 1.04),
                          rng.uniform(0.94, 1.06)], dtype=np.float32)
        img = im.apply_channel_gains(img, gains)
        img = add_noise(img, float(rng.uniform(2.0, 6.0)), seed=seed + i)
        images.append(img)
    return images


def list_real_receipts() -> list[Path]:
    if not REAL_DIR.exists():
        return []
    return sorted(p for p in REAL_DIR.glob("*.jpg"))


def load_real_receipts(limit: int | None = None) -> list[tuple[str, np.ndarray, dict]]:
    out = []
    for path in list_real_receipts()[: limit] if limit else list_real_receipts():
        img = im.load_bgr(path)
        manifest = {}
        mf = path.with_suffix(".json")
        if mf.exists():
            import json
            manifest = json.loads(mf.read_text(encoding="utf-8"))
        out.append((path.stem, img, manifest))
    return out
