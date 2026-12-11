"""票据图像业务链路的 pytest 用例（会话内共享一次增强结果，保持套件快速）。

仓库原有的 tests/test_objectives.py 覆盖数值探针的 15 个目标；本文件覆盖
题面六个故障在真实图像链路上的行为、批量隔离与真实照片冒烟。
完整的量化自检在 scripts/selfcheck.py（含 40 张批量与 8 张真实照片）。
"""
import json

import cv2
import numpy as np
import pytest

import ai.pipeline as facade
from ai.receipt import checks, fixtures as F
from ai.receipt import imaging as im
from ai.receipt.pipeline import enhance_image


@pytest.fixture(scope="module")
def scenarios():
    return F.build_scenarios()


@pytest.fixture(scope="module")
def results(scenarios):
    out = {}
    out["severe"] = enhance_image(scenarios["glare_severe"].image,
                                  {"focus_box": scenarios["glare_severe"].amount_box})
    out["mild"] = enhance_image(scenarios["glare_recoverable"].image,
                                {"focus_box": scenarios["glare_recoverable"].amount_box})
    out["blue"] = enhance_image(scenarios["cast_blue"].image)
    out["yellow"] = enhance_image(scenarios["cast_yellow"].image)
    out["blur"] = enhance_image(scenarios["text_blur"].image)
    out["desk"] = enhance_image(scenarios["crop_recoverable"].image, {"qr_thorough": True})
    out["half"] = enhance_image(scenarios["qr_half_source"].image)
    out["backlit"] = enhance_image(scenarios["backlit_gray"].image)
    out["graybad"] = enhance_image(scenarios["bad_gray_artifact"].image)
    return out


def test_api_surface_and_empty():
    for name in ("prepare", "process", "reset"):
        assert callable(getattr(facade, name))
    assert facade.prepare([{"values": [1]}]) is None
    assert facade.reset() is None
    assert facade.process([]) == []
    assert facade.process(None) == []


def test_numeric_probe_cases_match_oracle():
    import probe  # conftest.py 已把 bench/ 加入 sys.path
    cases = probe.build_cases(seed=probe.SEED, n=300)
    outs = facade.process([c["input"] for c in cases])
    assert len(outs) == len(cases)
    for c, o in zip(cases, outs):
        assert set(o) == {"label"}
        assert o["label"] == c["expect"]["label"] == sum(c["input"]["values"]) % 8


@pytest.mark.parametrize("seed", [0, 11, 42, 20261212])
def test_numeric_independent_oracle(seed):
    import random
    rnd = random.Random(seed)
    payloads, wants = [], []
    for _ in range(80):
        v = [rnd.randrange(0, 160) for _ in range(rnd.randrange(1, 12))]
        payloads.append({"values": v})
        wants.append(sum(v) % 8)
    assert [o["label"] for o in facade.process(payloads)] == wants


def test_s1_glare_labels_and_recovery(results, scenarios):
    assert results["severe"].label == im.LABEL_RETRY
    assert results["mild"].label == im.LABEL_ENHANCE
    box = scenarios["glare_recoverable"].amount_box
    margin = results["mild"].diagnosis["geometry"].get("margin", 0)
    bs0 = checks.band_stroke_score(scenarios["glare_recoverable"].image, box)
    bs1 = checks.band_stroke_score(results["mild"].enhanced, box, margin=margin)
    assert bs1["dark_density"] >= bs0["dark_density"] * 1.12


def test_s2_color_cast_neutralized(results, scenarios):
    assert results["blue"].label == im.LABEL_COLOR_CAST
    assert results["yellow"].label == im.LABEL_COLOR_CAST
    for key in ("blue", "yellow"):
        before = checks.paper_channel_means(scenarios[f"cast_{key}"].image)
        after = checks.paper_channel_means(results[key].enhanced)
        assert max(before) - min(before) > 40
        assert max(after) - min(after) < 25


def test_s3_text_blur_label_and_sharpness(results):
    r = results["blur"]
    assert r.label == im.LABEL_TEXT_BLUR
    assert r.metrics_after["focus_lapvar"] > r.metrics_before["focus_lapvar"] * 3


def test_s4_crop_and_qr(results):
    assert results["desk"].label == im.LABEL_ENHANCE
    assert results["desk"].diagnosis["qr_after"]["decoded"]
    assert results["desk"].diagnosis["qr_after"]["text"].startswith("https://")
    legacy = F.crop_old_center(F.build_scenarios()["crop_recoverable"].image)
    assert not im.check_qr(legacy, thorough=True)["decoded"]
    assert results["half"].label == im.LABEL_SIZE_MISMATCH
    assert not results["half"].diagnosis["qr_after"]["decoded"]


def test_s5_backlit_and_gray_artifact(results):
    assert results["backlit"].label == im.LABEL_ENHANCE
    assert results["backlit"].metrics_after["tone_spread"] > \
        results["backlit"].metrics_before["tone_spread"] * 1.4
    assert results["graybad"].label == im.LABEL_OVER_ENHANCED
    assert results["graybad"].metrics_after["tone_spread"] > 200


def test_s6_batch_stability_fast():
    result = checks.check_batch_stability(n=24, single_sample=4)
    assert result.ok, result.detail


def test_contract_check():
    result = checks.check_contract()
    assert result.ok, result.detail


def test_real_receipts_smoke():
    result = checks.check_real_receipts(limit=2)
    assert result.ok, result.detail
    assert len(result.data.get("rows", [])) == 2


def test_corrupt_and_blank_records_isolated():
    batch = [{"values": [3] * 11}, {"image": b"not-an-image"},
             {"image": np.zeros((32, 32, 3), dtype=np.uint8)}]
    outs = facade.process(batch)
    assert len(outs) == 3
    assert outs[0]["label"] == 33 % 8
    assert outs[1]["label"] == im.LABEL_FAILED
    assert outs[2]["label"] == im.LABEL_SKIP
    json.dumps(outs, ensure_ascii=False)


def test_image_result_deterministic(scenarios):
    img = scenarios["cast_blue"].image
    r1 = enhance_image(img)
    r2 = enhance_image(img)
    assert np.array_equal(r1.enhanced, r2.enhanced)
    assert r1.to_dict() == r2.to_dict()


def test_process_image_path_record(tmp_path, scenarios):
    p = tmp_path / "receipt.png"
    ok, buf = cv2.imencode(".png", scenarios["healthy"].image)
    assert ok
    buf.tofile(str(p))
    outs = facade.process([{"path": str(p)}])
    assert len(outs) == 1 and outs[0]["label"] == 0
    json.dumps(outs[0], ensure_ascii=False)


def test_input_ndarray_not_mutated(scenarios):
    img = scenarios["healthy"].image.copy()
    snapshot = img.copy()
    facade.process([{"image": img}], {"qr": False})
    assert np.array_equal(img, snapshot)
