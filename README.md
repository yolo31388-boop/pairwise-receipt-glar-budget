# pairwise-receipt-glar-budget

## 场景

手机拍报销票据，常见六类问题：

1. 灯下拍的那张中间一团白光，金额那行完全看不见；
2. 同一张纸换个角度，颜色一会儿偏蓝一会儿偏黄；
3. 增强之后纸纹清楚了，小字却糊成一片；
4. 票据边缘被裁掉，二维码只剩一半；
5. 逆光拍的那张增强完整体发灰；
6. 批量处理五十张，前二十张正常，后面全变暗。

入口是 `ai/pipeline.py`，对外只有三个函数：`prepare(items)`、
`process(batch, options=None)`、`reset()`。本次实现把六类问题做成一条
真实的票据图像增强与业务判定链路，同时保留仓库既有的数值记录契约。

## 两条输入轨道

`process` 按记录形态分派，返回与 `batch` 等长、同序的结果列表：

- 图像记录：`{"image": <路径 | bytes | numpy BGR | PIL.Image>}`，也支持
  `path/image_path/file/bytes/data` 等键，或直接传路径/数组。返回
  `{"label", "category", "issues", "metrics_before", "metrics_after",
  "diagnosis", ...}`，`label` 取 0–7 的业务类别。
- 数值编码记录：`{"values": [int, ...]}`。这是仓库 `bench/probe.py` 与
  `tests/test_objectives.py` 定义的既有契约（11 个 0–159 字段），输出
  `{"label": sum(values) % 8}`，与探针基准逐条一致。两类记录可以混批。
- 空批/`None` 返回 `[]`；单条畸形图像记录隔离为 `label=2`，不中断同批；
  无法识别的记录返回 `label=1`。

类别语义与题面故障的对应：

| label | 类别 | 对应题面情况 |
| --- | --- | --- |
| 0 | enhance 增强 | 票据有效，增强后通过质量门（含可恢复的反光/色偏/逆光） |
| 1 | skip 跳过 | 不是票据、空白/无文字结构或无图像字段 |
| 2 | failed 失败 | 图像无法解码或处理异常（批内隔离） |
| 3 | over_enhanced 过度/错误增强 | 输入是被错误增强压平的灰雾产物（“增强完整体发灰”） |
| 4 | text_blurred 文字糊化 | 失焦/抖动/强平滑导致小字笔画锐度不足 |
| 5 | color_cast 色偏 | 纸张通道色温离散超阈（偏蓝/偏黄） |
| 6 | size_mismatch 尺寸不符 | 边带切断笔画、二维码物理残缺或旧裁剪丢边 |
| 7 | retry 需重试 | 灯光硬裁切高光压住金额行，关键信息不可恢复 |

## 六类问题的修法（`ai/receipt/`）

- `imaging.py` 是无状态算子库，所有统计只来自当前这一张图，不持有跨记录
  状态：
  - 反光：`specular_core_mask` 用“三通道均 ≥253 且色差 ≤8”识别真正硬裁切
    的中性白核（不会把偏蓝/偏黄的纸误判成高光），`suppress_glare` 用
    Telea inpaint 修复白核；`glare_field_mask` 与 `flatten_illumination`
    在 180–200px 小尺度估计低频光照背景再放大，做背景除法归一化，压平
    灯下中间亮团和逆光渐变。
  - 色偏：`white_balance_gains` 在“最亮且低饱和”的纸张像素上估计 BGR
    通道均值，把纸色拉回三者中性灰，增益限幅 [0.55, 1.9]；蓝/黄两个角度
    校正后纸张通道最大差从约 86 降到 13 以内（见自检 S2c）。
  - 小字糊化：噪声估计只在 Sobel 平坦区用 MAD，去噪改用保边的双边滤波
    （强度随噪声受限，不再用大强度 NLM/强模糊抹字）；锐化用小半径
    USM（`unsharp_text`，`addWeighted` 实现 + 差异阈值），模糊记录自动
    加大锐化量；另提供 `adaptive_binarize` 给 OCR/归档用。
  - 边缘/二维码：`detect_receipt_quad` 用 Canny + 外轮廓 + 多边形/最小
    外接矩形找纸张四边形，`warp_receipt` 透视拉正；检测不到四边形时
    原样返回、绝不做激进中心裁剪。透视校正后加 12px 白安全边距。
    `check_qr` 用 `QRCodeDetector` 多形态解码（原生 + 可选 2x/自适应二值），
    `count_qr_finders` 统计回字形定位符；`border_dark_ratio` 用“相对边带
    中位数的暗笔画”度量切断内容，避免逆光暗纸被误报；只有边带以纸为主
    （`border_paper_fraction`）时才按紧裁判定 6。
  - 逆光发灰：`stretch_levels` 逐通道 0.5/99.5 百分位色阶把压平的动态
    范围拉开，`clahe_luminance` 在 LAB 的 L 通道做受限 CLAHE（灰雾输入
    用 clip 3.0），恢复全动态与反差；`detect_gray_fog` 识别旧链路那种
    `0.55*x+108` 的灰雾产物并归到 label 3。
  - 批量后段变暗：根因是跨记录累积的亮度/状态或共享统计。本实现每条记录
    独立走完整诊断与自适应参数，模块级没有任何处理状态；`reset()` 清理
    缓存语义。`check_batch_stability` 跑 40 张逐张独立光照的票据，验证
    批处理标签与抽样单跑一致、重复批次与 `reset()` 后结果逐字节相同、
    增强后明度前/后段均值差 <14、尾部最小明度 >216、全批标准差 <6
    （40 张实测 std≈5.3）。

`pipeline.py`（receipt 包）的 `enhance_image` 串起“诊断 → 几何校正 →
白平衡 → 高光修复 → 光照归一化 → 色阶/CLAHE → 保边去噪 → 文字锐化 →
过度增强质量门（触发风险时用温和参数重做一次）→ QR 复核 → 标签判定”，
并返回前后全部可复核度量。

## 验证

依赖：Python 3.14，`numpy`、`opencv-python`（或 headless）、`Pillow`
（本机已装；见 `requirements.txt`）。中文字体随仓库放在
`ai/receipt/assets/wqy-microhei.ttc`，合成票据可离线渲染中文。

```bash
python3 -m pytest -q            # 33 passed：仓库原有 15 个目标用例 + 18 个业务用例
python3 scripts/selfcheck.py   # 13 项量化检查全过（六类故障 + 40 张批量 + 8 张真实照片 + 接口契约）
python3 -m ai.pipeline demo     # 10 项六故障演示检查，输出对照图到 artifacts/demo/
python3 -m ai.pipeline probe    # 按 bench/probe.py 同口径测 p50/p99/吞吐/内存/质量并按测试方向判门禁
```

可选的独立 OCR 佐证（需要 `pip install rapidocr_onnxruntime`）：

```bash
python3 scripts/ocr_evidence.py
```

自检与 demo 会生成 before/after 对照图、联系表和指标 JSON：

- `docs/evidence/`：随仓库保存的关键证据（六类故障对照图、8 张真实手机
  票据 before/after 联系表、指标 JSON、OCR 报告）；
- `artifacts/selfcheck/`、`artifacts/demo/`、`artifacts/real/`：每次运行
  重新生成的全部证据图。

真实照片夹具在 `tests/fixtures/real_receipts/`，精选自公开数据集
[Zenodo 13633335](https://zenodo.org/records/13633335)《A labeled dataset
of hand-captured images of restaurant receipts》的 8 张手机拍摄小票
（含人工转录 `transcripts/`），覆盖模糊（1097）、暖黄偏色（1145）、
弱光欠曝（1178）、反光卷曲（1016）、深色桌面低反差（1048）、倾斜
（1000/1162）与清晰基线（1032）。自检 R 段对它们逐条跑全链路，8 张全部
成功、色调跨度与锐度均显著提升（见 `docs/evidence/real_metrics.json`
与联系表）。

合成故障样例由 `ai/receipt/fixtures.py` 用真实中文版面 + cv2 生成的可解码
QR 经像素级退化得到，每张都带金额行/QR 坐标和期望标签，是可重复的回归
基准；业务测试与会话级结果缓存共用同一批场景。

## 目录

```
ai/pipeline.py            # 对外 prepare/process/reset + demo/selfcheck/probe 子命令
ai/receipt/imaging.py     # 加载、度量、几何、QR、增强算子（无状态）
ai/receipt/fixtures.py    # 中文票据渲染 + 六类故障场景 + 批量/真实夹具加载
ai/receipt/pipeline.py     # 诊断、增强链、质量门、0..7 标签判定、记录分派
ai/receipt/checks.py       # S1..S6/R/C 量化检查与证据图
ai/receipt/selfcheck.py    # scripts/selfcheck.py 对应的运行器
scripts/selfcheck.py       # 全量自检入口
scripts/ocr_evidence.py    # 可选 RapidOCR 独立佐证
bench/probe.py             # 仓库既有数值探针（保持原样，未改阈值）
tests/test_objectives.py  # 仓库既有 15 个目标用例（保持原样）
tests/test_receipt_business.py  # 图像业务链路用例
tests/fixtures/real_receipts/   # 8 张真实手机票据 + 清单 + 转录
docs/evidence/             # 随仓库提交的关键验证证据
```
