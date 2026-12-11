# 验证证据索引

本目录保存一次完整跑通的关键产物，全部可由仓库命令重新生成：

- `S1_*`：灯下反光。`S1_glare_severe_compare.jpg` 是金额行被硬裁切、
  管线判定 `label=7 需重试` 并 inpaint 白核；`S1_glare_mild_compare.jpg`
  是可恢复反光，增强后金额行笔画密度提升。
- `S2_cast_blue/yellow_compare.jpg`：同一底版施加蓝/黄光照，白平衡后
  纸张通道离散度降到个位数，两角度色差从约 86 降到约 7。
- `S3_text_blur_compare.jpg`：失焦+抖动+噪声的小字，保边去噪与文字向
  USM 后 Laplacian 锐度 312 -> 约 1400，强平滑对照仅 41。
- `S4_crop_recover_compare.jpg`：旧中心裁剪切掉半张 QR（左），新链路
  四边形透视校正后完整 QR 解码成功（右）；`S4_qr_half_compare.jpg` 是
  源图本身只有半张 QR，正确判 `label=6 尺寸不符`。
- `S5_backlit_compare.jpg`：逆光低动态照片经色阶+CLAHE 恢复（跨度
  161 -> 252）；灰雾增强产物被识别为 `label=3 过度增强`。
- `real_receipt_contact_sheet.jpg`：8 张真实手机票据（Zenodo
  13633335）增强前后联系表，`real_metrics.json` 是逐条指标。
- `ocr_report.json`：可选 RapidOCR 对照人工转录的金额/词元命中
  （`python3 scripts/ocr_evidence.py` 可复现；真实数据集原图 OCR 基线
  已较高，温和增强后金额命中 59 -> 58/62，未造成实质损伤）。
- `demo_metrics.json`：`python3 -m ai.pipeline demo` 的 10 项检查结果。
- `logs/`：最终一轮四条命令的完整输出：`pytest.log`（33 passed）、
  `selfcheck.log`（13/13）、`demo.log`（10/10）、`probe.log`（全门禁
  PASS，quality=1.0，p50≈31–35ms，peak≈7.3MB）。

重新生成：

```bash
python3 -m pytest -q
python3 scripts/selfcheck.py
python3 -m ai.pipeline demo
python3 -m ai.pipeline probe
```
