# -*- coding: utf-8 -*-
"""
Time:     2025/4/15 16:24
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     main.py.py
date:     2025/4/15.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import os
import json
import base64
import cv2
import numpy as np
from ultralytics import YOLO
import nuclio_sdk # Nuclio SDK for logging and context

# --- 全局变量 ---
# 在 init_context 中加载模型，避免每次请求都加载
yolo_model = None

def init_context(context: nuclio_sdk.Context):
    """
    Nuclio 初始化函数，在 worker 启动时运行一次。
    适合加载模型等耗时操作。
    """
    global yolo_model
    context.logger.info("Initializing YOLOv8 model...")

    # --- 获取模型路径 ---
    # 优先从环境变量获取，如果设置了的话
    model_path = os.getenv("MODEL_PATH", "yolov8x-seg.pt") # 默认使用同目录下的文件

    # 如果模型文件不存在（例如挂载失败或路径错误）
    if not os.path.exists(model_path):
        context.logger.error(f"Model file not found at: {model_path}")
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    # --- 加载模型 ---
    try:
        # 确定设备：优先使用 GPU (如果可用且在 function.yaml 中配置)
        device = 'cuda' if os.getenv('NVIDIA_VISIBLE_DEVICES') else 'cpu'
        context.logger.info(f"Loading model on device: {device}")

        yolo_model = YOLO(model_path) # 加载模型
        # 可选：如果模型支持，可以强制指定设备
        # yolo_model.to(device)

        # 进行一次 "热身" 推理（可选，有时可以减少第一次真实请求的延迟）
        # yolo_model.predict(np.zeros((640, 640, 3)), verbose=False)

        context.logger.info("YOLOv8 model loaded successfully.")
        # 将模型存储在 context 中，以便 handler 访问 (或者使用全局变量如上)
        # context.user_data.model = yolo_model
    except Exception as e:
        context.logger.error(f"Error loading YOLOv8 model: {e}", exc_info=True)
        raise RuntimeError(f"Error loading YOLOv8 model: {e}")


def handler(context: nuclio_sdk.Context, event: nuclio_sdk.Event):
    """
    Nuclio 处理函数，每次 HTTP 请求都会调用。
    """
    global yolo_model
    # 或者: model = context.user_data.model

    if yolo_model is None:
        context.logger.error("Model is not loaded. Check init_context logs.")
        return nuclio_sdk.Response(body="Internal server error: Model not loaded",
                                   content_type="text/plain",
                                   status_code=500)

    try:
        # --- 1. 解析输入 ---
        # 假设输入是 JSON，包含 base64 编码的图片
        # 例如: {"image": "base64_encoded_string"}
        if isinstance(event.body, bytes):
            body = json.loads(event.body.decode('utf-8'))
        else: # Nuclio 有时会自动解码 JSON
             body = event.body

        if 'image' not in body:
            return nuclio_sdk.Response(body="Bad request: 'image' field missing in JSON payload",
                                       content_type="text/plain",
                                       status_code=400)

        img_b64 = body['image']
        img_bytes = base64.b64decode(img_b64)

        # --- 2. 图像解码 ---
        img_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR) # 解码为 OpenCV BGR 格式

        if img is None:
             return nuclio_sdk.Response(body="Bad request: Could not decode image data",
                                       content_type="text/plain",
                                       status_code=400)

        context.logger.info(f"Received image of size: {img.shape}")

        # --- 3. 模型推理 ---
        # 使用 verbose=False 避免打印过多日志
        # 可以调整 conf (置信度阈值), iou (IoU 阈值) 等参数
        results = yolo_model.predict(source=img, task='segment', verbose=False, conf=0.25)

        # --- 4. 处理结果 ---
        output_results = []
        if results and results[0].masks is not None:
            # 获取边界框、置信度、类别 ID
            boxes = results[0].boxes.xyxyn.cpu().numpy()  # 归一化坐标 [x1, y1, x2, y2]
            confs = results[0].boxes.conf.cpu().numpy()
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            # 获取分割掩码（多边形点，归一化坐标）
            masks_segments = results[0].masks.xyn

            # 获取类别名称映射
            class_names = results[0].names

            for i in range(len(boxes)):
                # 将掩码多边形点列表转换为标准 list
                mask_polygon = masks_segments[i].tolist()

                output_results.append({
                    "box_normalized": boxes[i].tolist(), # [x_min, y_min, x_max, y_max]
                    "confidence": float(confs[i]),
                    "class_id": int(cls_ids[i]),
                    "class_name": class_names[int(cls_ids[i])],
                    "mask_polygon_normalized": mask_polygon # [[x1, y1], [x2, y2], ...]
                })

        context.logger.info(f"Detected {len(output_results)} instances.")

        # --- 5. 返回结果 ---
        return nuclio_sdk.Response(body=json.dumps(output_results),
                                   content_type="application/json",
                                   status_code=200)

    except json.JSONDecodeError:
         context.logger.warn("Failed to decode JSON body", exc_info=True)
         return nuclio_sdk.Response(body="Bad request: Invalid JSON format",
                                   content_type="text/plain",
                                   status_code=400)
    except Exception as e:
        context.logger.error(f"Error during inference: {e}", exc_info=True)
        return nuclio_sdk.Response(body=f"Internal server error: {e}",
                                   content_type="text/plain",
                                   status_code=500)