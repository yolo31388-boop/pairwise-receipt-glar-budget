"""票据去反光增强业务包：真实图像链路 + 六类故障的量化自检。"""

from .imaging import (
    LABEL_COLOR_CAST,
    LABEL_ENHANCE,
    LABEL_FAILED,
    LABEL_NAMES,
    LABEL_OVER_ENHANCED,
    LABEL_RETRY,
    LABEL_SIZE_MISMATCH,
    LABEL_SKIP,
    LABEL_TEXT_BLUR,
    ReceiptImageError,
    load_bgr,
)
from .pipeline import ReceiptResult, enhance_image, process_image_record

__all__ = [
    "LABEL_NAMES",
    "LABEL_ENHANCE",
    "LABEL_SKIP",
    "LABEL_FAILED",
    "LABEL_OVER_ENHANCED",
    "LABEL_TEXT_BLUR",
    "LABEL_COLOR_CAST",
    "LABEL_SIZE_MISMATCH",
    "LABEL_RETRY",
    "ReceiptImageError",
    "ReceiptResult",
    "load_bgr",
    "enhance_image",
    "process_image_record",
]
