# 真实手机票据测试夹具

这 8 张图片精选自公开数据集《A labeled dataset of hand-captured images of
restaurant receipts》（Zenodo record 13633335，
https://zenodo.org/records/13633335 ），原始数据为手机手持拍摄的餐厅小票，
随数据集附带人工转录文本（见 transcripts/）。

选片对应题面中的真实故障形态：

- 1000：手持倾斜、正常光照
- 1016：票据卷曲 + 塑封/灯光反光
- 1032：平铺清晰基线
- 1048：深色桌面、偏暗低反差
- 1097：严重失焦模糊 + 偏暗（小字糊化）
- 1145：暖黄灯光色偏 + 角度
- 1178：弱光欠曝、小字
- 1162：深色桌面、倾斜略虚

图片仅做了等比缩小（最长边 <=1100）与 JPEG 重编码，未做任何增强或内容修改。
每个 `<stem>.json` 记录来源与故障标签；`scripts/selfcheck.py` 的 R 段会对它们
逐条跑完整增强链路并把指标与增强结果写到 artifacts/real/。
