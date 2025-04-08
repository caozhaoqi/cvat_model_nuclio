import json
import base64
from PIL import Image
import io
import nuclio_sdk
from ultralytics import YOLO
import numpy as np

def init_context(context: nuclio_sdk.Context):
    """初始化函数上下文，加载模型"""
    context.logger.info("Initializing YOLOv8 model...")
    # 从函数工作目录加载模型文件 (假设 .pt 文件和 main.py 在同一目录)
    # 或者提供模型的绝对路径（如果在 function.yaml 中挂载了）
    model_path = "/detect/yolov8/yolov8x.pt"
    model = YOLO(model_path)
    context.user_data.model = model
    context.logger.info("Model loaded successfully.")

def handler(context: nuclio_sdk.Context, event: nuclio_sdk.Event):
    """处理输入的 HTTP 请求"""
    context.logger.info("Received event.")

    # 检查请求体类型
    if isinstance(event.body, bytes):
        try:
            data = json.loads(event.body.decode('utf-8'))
        except Exception as e:
            context.logger.error(f"Failed to decode JSON body: {e}")
            return context.Response(body=f"Bad request: {e}", status_code=400)
    elif isinstance(event.body, dict):
        data = event.body
    else:
        return context.Response(body="Unsupported event body type", status_code=400)

    # 从请求中获取 base64 编码的图像数据
    if 'image' not in data:
        return context.Response(body="Missing 'image' field in request body", status_code=400)

    try:
        image_b64 = data['image']
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB') # 确保是 RGB
    except Exception as e:
        context.logger.error(f"Failed to decode base64 image: {e}")
        return context.Response(body=f"Invalid image data: {e}", status_code=400)

    # 使用加载的模型进行预测
    context.logger.info("Performing inference...")
    model = context.user_data.model
    results = model(image) # results 是一个列表，通常包含一个 Results 对象
    context.logger.info("Inference complete.")

    # 处理预测结果
    detections = []
    if results and results[0]:
        result = results[0] # 获取第一个图像的结果
        boxes = result.boxes  # Boxes object
        names = result.names  # Class names dict {id: name}

        for i in range(len(boxes)):
            box = boxes[i]
            xyxy = box.xyxy.cpu().numpy().flatten().tolist() # [x1, y1, x2, y2]
            conf = float(box.conf.cpu().numpy()) # 置信度
            cls_id = int(box.cls.cpu().numpy())   # 类别 ID
            label = names[cls_id]                 # 类别名称

            detections.append({
                "label": label,
                "confidence": conf,
                # CVAT 通常需要 [xtl, ytl, xbr, ybr] 格式的整数坐标
                "points": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
                # 或者根据需要返回归一化坐标或其他格式
                # "xtl": xyxy[0], "ytl": xyxy[1], "xbr": xyxy[2], "ybr": xyxy[3]
            })

    context.logger.info(f"Detected {len(detections)} objects.")

    # 返回 JSON 格式的检测结果
    return context.Response(body=json.dumps(detections),
                            content_type='application/json',
                            status_code=200)