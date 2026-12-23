# -*- coding: utf-8 -*-
"""
YOLO-World Flask 服务端校验、并发锁与 HTTP 接口单元测试
"""

import base64
import io
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from yolo_world import yolo_world as yw  # noqa: E402


def _make_b64_png(width=32, height=32):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(255, 0, 0)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestYoloWorldService(unittest.TestCase):
    def test_validate_detect_payload_valid_and_invalid(self):
        b64 = _make_b64_png()
        img_out, classes, conf = yw.validate_detect_payload(
            {"image": b64, "classes": [" apple ", "cup"], "conf": 0.25}
        )
        self.assertEqual(img_out, b64)
        self.assertEqual(classes, ["apple", "cup"])
        self.assertAlmostEqual(conf, 0.25)

        for bad in [
            None,
            [],
            {"image": "", "classes": ["cup"]},
            {"image": b64, "classes": []},
            {"image": b64, "classes": ["  "]},
            {"image": b64, "classes": ["cup"] * (yw.MAX_CLASSES + 1)},
            {"image": b64, "classes": ["cup"], "conf": 0.0},
            {"image": b64, "classes": ["cup"], "conf": 1.5},
        ]:
            with self.assertRaises(ValueError):
                yw.validate_detect_payload(bad)

    def test_flask_endpoints(self):
        client = yw.app.test_client()

        # 1. /health
        res_health = client.get("/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.get_json(), {"status": "ok"})

        # 2. 缺失字段返回 400（而非在 set_classes 处 500 崩溃）
        res_bad = client.post("/detect", json={"image": _make_b64_png()})
        self.assertEqual(res_bad.status_code, 400)

        # 3. 非法 Base64 返回 400
        res_bad_b64 = client.post("/detect", json={"image": "not-valid-base64!!!", "classes": ["cup"]})
        self.assertEqual(res_bad_b64.status_code, 400)

        # 4. 正常推理返回 200 并调用 set_classes + predict
        fake_box = MagicMock()
        fake_box.data.tolist.return_value = [[1.0, 2.0, 20.0, 25.0, 0.88, 0.0]]
        fake_res = MagicMock()
        fake_res.boxes = fake_box
        fake_model = MagicMock()
        fake_model.predict.return_value = [fake_res]

        with patch.object(yw, "get_model", return_value=fake_model):
            res_ok = client.post("/detect", json={"image": _make_b64_png(), "classes": ["cup"]})

        self.assertEqual(res_ok.status_code, 200)
        self.assertEqual(res_ok.get_json()["detections"], [[1.0, 2.0, 20.0, 25.0, 0.88, 0.0]])
        fake_model.set_classes.assert_called_once_with(["cup"])
        fake_model.predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
