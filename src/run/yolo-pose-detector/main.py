# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 11:46
Author:   ZhaoQi Cao(czq)
Version:  V 1.1 (修复 event.body 处理)
File:     main.py
date:     2025/4/10
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
import json
import base64
import io
import logging
import os

from PIL import Image
import torch # Import torch to check device availability

# Import YOLO from ultralytics
from ultralytics import YOLO

# Initialize logger
logger = logging.getLogger(__name__) # Use __name__ for logger best practice
logger.setLevel(os.environ.get("LOGGING_LEVEL", logging.INFO))
# Add handler if not already configured by Nuclio/platform
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# Global variable to hold the loaded model
pose_model = None

def init_context(context):
    """
    初始化函数上下文，在Worker启动时运行一次。
    加载 YOLOv8 姿态估计模型。
    """
    global pose_model
    context.logger.info("Initializing YOLOv8 Pose Estimation context...")

    # 确定设备：优先使用GPU，否则使用CPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    context.logger.info(f"Using device: {device}")

    # --- 模型路径 ---
    # 假设模型文件 yolov8s-pose.pt 在构建时被复制到了 /opt/nuclio/ 目录下
    # 或者在 function.yaml 的 build.path 指定的目录中
    model_name = 'yolov8s-pose.pt' # 或者 yolov8n-pose.pt 等其他模型
    # Nuclio 通常将 build context 放在 /opt/nuclio
    model_path = os.path.join("/opt/nuclio", model_name)

    if not os.path.exists(model_path):
         # 备用检查，以防路径不同
         alt_model_path = os.path.join("./", model_name) # 当前工作目录通常也是 /opt/nuclio
         if os.path.exists(alt_model_path):
              model_path = alt_model_path
         else:
              context.logger.error(f"Model file not found at {model_path} or {alt_model_path}. Cannot initialize.")
              raise RuntimeError(f"Model file {model_name} not found.")

    context.logger.info(f"Loading YOLOv8 pose model from: {model_path}")

    try:
        # 加载模型
        pose_model = YOLO(model_path)
        # 将模型移动到指定设备 (如果需要)
        # 对于 Ultralytics YOLO，通常在推理时指定 device 参数更常见
        # pose_model.to(device) # 可以在这里移动，也可以在 handler 中推理时指定

        # 将模型和设备存储在上下文中以便handler访问
        context.user_data.model = pose_model
        context.user_data.device = device
        context.logger.info("YOLOv8 Pose model loaded successfully.")

    except Exception as e:
        context.logger.error(f"Failed to load YOLOv8 Pose model: {e}", exc_info=True) # 添加 exc_info 获取 traceback
        raise RuntimeError(f"Model loading failed: {e}")

def handler(context, event):
    """
    处理传入的HTTP事件。
    期望请求体为包含Base64编码图像的JSON。
    {"image": "base64_encoded_string"}
    """
    global pose_model
    context.logger.info("Received pose estimation request.")

    # 检查模型是否已加载
    if not hasattr(context.user_data, 'model') or context.user_data.model is None:
        context.logger.error("Model is not loaded. Cannot process request.")
        return context.Response(body="Internal server error: Model not loaded",
                                content_type='text/plain',
                                status_code=500)

    model = context.user_data.model
    device = context.user_data.device

    # --- 解析输入 ---
    try:
        # 检查内容类型是否为 application/json
        if not event.content_type or 'application/json' not in event.content_type.lower():
            context.logger.error(f"Invalid content type: {event.content_type}. Expected application/json.")
            return context.Response(body="Bad Request: Content-Type must be application/json",
                                    content_type='text/plain',
                                    status_code=400)

        # --- 修复: 处理预解析的字典或原始字节 ---
        data = None
        if isinstance(event.body, dict):
            # 如果 Nuclio/框架 已经解析为字典，直接使用
            data = event.body
            context.logger.debug("Event body is already a dict.")
        elif isinstance(event.body, bytes):
             # 如果由于某种原因它仍然是字节，则解码并解析 JSON
             context.logger.debug("Event body is bytes, decoding and loading JSON.")
             # 使用 event.get_body() 或 event.body.decode()
             try:
                 body_str = event.body.decode('utf-8')
                 data = json.loads(body_str)
             except UnicodeDecodeError as e:
                  context.logger.error(f"Failed to decode event body as UTF-8: {e}")
                  return context.Response(body=f"Bad Request: Cannot decode body as UTF-8 - {e}",
                                        content_type='text/plain', status_code=400)
             except json.JSONDecodeError as e:
                  context.logger.error(f"Failed to parse JSON from decoded body: {e}")
                  return context.Response(body=f"Bad Request: Invalid JSON format - {e}",
                                        content_type='text/plain', status_code=400)
        else:
             # 处理未知类型
             context.logger.error(f"Unexpected event body type: {type(event.body)}")
             return context.Response(body=f"Bad Request: Unexpected body type {type(event.body)}",
                                     content_type='text/plain',
                                     status_code=400)
        # --- 结束修复 ---


        # 检查解析后的 'data' 是否有效以及 'image' 键是否存在
        if data is None or 'image' not in data:
            context.logger.error("Missing or invalid 'image' key in request body.")
            return context.Response(body="Bad Request: Missing or invalid 'image' key in JSON body",
                                    content_type='text/plain',
                                    status_code=400)

        # 解码 Base64 图像
        image_b64 = data['image']
        if not isinstance(image_b64, str):
             context.logger.error(f"Value for 'image' key is not a string (type: {type(image_b64)}).")
             return context.Response(body="Bad Request: Value for 'image' key must be a base64 encoded string.",
                                     content_type='text/plain', status_code=400)

        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB') # 确保是RGB格式

    # 从原始 except 块中移除了 JSONDecodeError，因为它在修复逻辑中被更早处理了
    except (base64.binascii.Error, ValueError) as e:
         context.logger.error(f"Failed to decode base64 image: {e}", exc_info=True)
         return context.Response(body=f"Bad Request: Invalid base64 image data - {e}",
                                 content_type='text/plain',
                                 status_code=400)
    except Exception as e:
        # 捕获其他可能的输入处理错误
        context.logger.error(f"Error processing input: {e}", exc_info=True)
        return context.Response(body=f"Bad Request: Error processing input - {e}",
                                content_type='text/plain',
                                status_code=400)

    # --- 执行推理 ---
    try:
        context.logger.info("Performing pose estimation inference...")
        # 在指定设备上运行模型推理
        # Ultralytics v8 推荐在调用时传递 device
        results = model(image, device=device, verbose=False) # verbose=False 减少控制台输出
        context.logger.info("Inference complete.")

        # --- 格式化输出 ---
        output_data = []
        if results:
            result = results[0] # results 是列表，通常包含一个 result 对象对应输入图像
            # 检查是否有检测结果
            if result.boxes is not None and result.keypoints is not None:
                boxes = result.boxes
                keypoints = result.keypoints
                names = result.names # 获取类别名称 {id: name}

                # 遍历检测到的每个实例
                for i in range(len(boxes)):
                    box_data = boxes[i]
                    # 确保关键点索引有效
                    if i < len(keypoints):
                        kpt_data = keypoints[i]
                    else:
                        # 如果关键点数量少于边界框数量（理论上不应发生），跳过
                        context.logger.warning(f"Keypoint data missing for box index {i}. Skipping.")
                        continue

                    # 边界框信息
                    # 使用 .data 访问底层 tensor 再进行操作更安全
                    xyxy_tensor = box_data.xyxy.data.squeeze() # 移除多余维度
                    conf_tensor = box_data.conf.data.squeeze()
                    cls_tensor = box_data.cls.data.squeeze()

                    xyxy = xyxy_tensor.cpu().numpy().tolist() if xyxy_tensor.numel() > 0 else []
                    confidence = float(conf_tensor.cpu().numpy()) if conf_tensor.numel() > 0 else 0.0
                    class_id = int(cls_tensor.cpu().numpy()) if cls_tensor.numel() > 0 else -1
                    class_name = names.get(class_id, f"unknown_id_{class_id}") if class_id != -1 else "unknown"


                    # 关键点信息
                    # 使用 .data 访问底层 tensor
                    kpt_xy_tensor = kpt_data.xy.data.squeeze(0) # 移除可能的批次维度
                    kpt_conf_tensor = kpt_data.conf.data.squeeze(0) # 移除可能的批次维度

                    kpt_xy = kpt_xy_tensor.cpu().numpy().tolist() if kpt_xy_tensor.numel() > 0 else []
                    kpt_conf = kpt_conf_tensor.cpu().numpy().tolist() if kpt_conf_tensor.numel() > 0 else []

                    # 组合关键点数据为 [x, y, confidence] 格式
                    formatted_keypoints = []
                    if kpt_xy and kpt_conf and len(kpt_xy) == len(kpt_conf): # 确保数据匹配
                        for idx in range(len(kpt_xy)):
                             # kpt_conf 可能已经是 [c1, c2,...] 或 [[c1], [c2], ...]
                            conf_val = kpt_conf[idx][0] if isinstance(kpt_conf[idx], (list, tuple)) else kpt_conf[idx]
                            formatted_keypoints.append([
                                float(kpt_xy[idx][0]), # x
                                float(kpt_xy[idx][1]), # y
                                float(conf_val)        # confidence
                            ])
                    elif kpt_xy: # 如果只有坐标，置信度设为 0
                         for idx in range(len(kpt_xy)):
                              formatted_keypoints.append([float(kpt_xy[idx][0]), float(kpt_xy[idx][1]), 0.0])


                    output_data.append({
                        "box": xyxy, # [xmin, ymin, xmax, ymax]
                        "confidence": confidence,
                        "class_id": class_id,
                        "class_name": class_name,
                        "keypoints": formatted_keypoints # [[x, y, conf], ...]
                    })
            else:
                 context.logger.info("No boxes or keypoints detected in the results.")
        else:
             context.logger.info("Inference returned empty results.")


        context.logger.info(f"Prepared {len(output_data)} instances for response.")
        # 将结果编码为JSON
        response_body = json.dumps(output_data)
        return context.Response(body=response_body,
                                content_type='application/json',
                                status_code=200)

    except Exception as e:
        context.logger.error(f"Error during inference or result processing: {e}", exc_info=True) # 添加 exc_info
        return context.Response(body=f"Internal server error during inference: {e}",
                                content_type='text/plain',
                                status_code=500)