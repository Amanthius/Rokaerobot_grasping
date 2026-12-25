# -*- coding: utf-8 -*-
import base64
import io
import os
import threading

try:
    from flask import Flask, jsonify, request
except ImportError:
    Flask = None
    jsonify = None
    request = None

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    Image = None
    UnidentifiedImageError = Exception

try:
    from ultralytics import YOLOWorld
except ImportError:
    YOLOWorld = None

MAX_IMAGE_PIXELS = 4096 * 4096
MAX_CLASSES = 32
DEFAULT_CONF = float(os.getenv("YOLO_CONF", "0.05"))
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

_model = None
_model_lock = threading.Lock()


def get_model():
    """延迟加载并复用全局 YOLOWorld 模型实例（线程安全）"""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                if YOLOWorld is None:
                    raise RuntimeError("未安装 ultralytics，无法加载 YOLOWorld 模型")
                default_weights = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "yolov8l-worldv2.pt"
                )
                weights_path = os.getenv("YOLO_WORLD_WEIGHTS", default_weights)
                _model = YOLOWorld(weights_path)
    return _model


def validate_detect_payload(data):
    """
    校验 /detect 请求 JSON 载荷。
    返回: (image_b64: str, classes: list[str], conf: float)
    异常: 参数非法时抛出 ValueError
    """
    if not isinstance(data, dict):
        raise ValueError("请求体必须为 JSON 对象")

    image_b64 = data.get("image")
    if not isinstance(image_b64, str) or not image_b64.strip():
        raise ValueError("缺少有效的 'image' Base64 字符串")

    classes_raw = data.get("classes")
    if not isinstance(classes_raw, list) or len(classes_raw) == 0:
        raise ValueError("'classes' 必须为非空字符串列表")
    if len(classes_raw) > MAX_CLASSES:
        raise ValueError(f"'classes' 数量 ({len(classes_raw)}) 超过上限 ({MAX_CLASSES})")

    classes = []
    for item in classes_raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("'classes' 中的每个类别都必须为非空字符串")
        classes.append(item.strip())

    conf = DEFAULT_CONF
    if "conf" in data and data["conf"] is not None:
        try:
            conf = float(data["conf"])
        except (TypeError, ValueError) as e:
            raise ValueError("'conf' 必须为数值") from e
        if not (0.0 < conf <= 1.0):
            raise ValueError("'conf' 必须在 (0.0, 1.0] 区间内")

    return image_b64.strip(), classes, conf


def create_app():
    if Flask is None:
        raise RuntimeError("未安装 Flask，无法创建 HTTP 服务")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/detect", methods=["POST"])
    def detect():
        data = request.get_json(silent=True)
        try:
            image_b64, classes, conf = validate_detect_payload(data)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        if Image is None:
            return jsonify({"error": "服务端未安装 Pillow"}), 500

        try:
            image_bytes = base64.b64decode(image_b64, validate=True)
            image = Image.open(io.BytesIO(image_bytes))
            width, height = image.size
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                return jsonify({"error": f"图像尺寸非法或过大: {width}x{height}"}), 400
            image = image.convert("RGB")
        except (ValueError, UnidentifiedImageError, OSError):
            return jsonify({"error": "无效的 Base64 图像数据"}), 400

        try:
            model = get_model()
            with _model_lock:
                model.set_classes(classes)
                results = model.predict(source=image, conf=conf)
            detections = results[0].boxes.data.tolist() if results else []
            return jsonify({"detections": detections}), 200
        except Exception:
            return jsonify({"error": "模型推理服务内部错误"}), 500

    return app


app = create_app() if Flask is not None else None

if __name__ == "__main__":
    if app is None:
        raise RuntimeError("未安装 Flask，无法启动 YOLO-World 服务")
    host = os.getenv("YOLO_HOST", "127.0.0.1")
    port = int(os.getenv("YOLO_PORT", "5000"))
    app.run(host=host, port=port, debug=False)
