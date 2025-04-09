# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 11:46
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     main.py
date:     2025/4/9.py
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
logger = logging.getLogger()
logger.setLevel(logging.INFO)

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
    # 请确保模型文件存在于预期路径
    model_name = 'yolov8s-pose.pt' # 或者 yolov8n-pose.pt 等其他模型
    model_path = os.path.join("/opt/nuclio", model_name)

    if not os.path.exists(model_path):
         # 尝试备用路径 (如果使用 build.path: '.')
         alt_model_path = os.path.join("./", model_name)
         if os.path.exists(alt_model_path):
              model_path = alt_model_path
         else:
              context.logger.error(f"Model file not found at {model_path} or {alt_model_path}. Cannot initialize.")
              # 在实际部署中，可能需要更健壮的错误处理或下载逻辑
              raise RuntimeError(f"Model file {model_name} not found.")

    context.logger.info(f"Loading YOLOv8 pose model from: {model_path}")

    try:
        # 加载模型，并指定设备
        pose_model = YOLO(model_path)
        pose_model.to(device) # 将模型移动到指定设备
        context.user_data.model = pose_model # 将模型存储在上下文中以便handler访问
        context.user_data.device = device   # 存储设备信息
        context.logger.info("YOLOv8 Pose model loaded successfully.")

    except Exception as e:
        context.logger.error(f"Failed to load YOLOv8 Pose model: {e}")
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
        # 检查内容类型
        if not event.content_type or event.content_type != 'application/json':
            context.logger.error(f"Invalid content type: {event.content_type}")
            return context.Response(body="Bad Request: Content-Type must be application/json",
                                    content_type='text/plain',
                                    status_code=400)

        # 解析 JSON 请求体
        body = event.body.decode('utf-8')
        data = json.loads(body)

        # 检查 'image' 键是否存在
        if 'image' not in data:
            context.logger.error("Missing 'image' key in request body.")
            return context.Response(body="Bad Request: Missing 'image' key in JSON body",
                                    content_type='text/plain',
                                    status_code=400)

        # 解码 Base64 图像
        image_b64 = data['image']
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB') # 确保是RGB格式

    except json.JSONDecodeError as e:
        context.logger.error(f"Failed to decode JSON body: {e}")
        return context.Response(body=f"Bad Request: Invalid JSON format - {e}",
                                content_type='text/plain',
                                status_code=400)
    except (base64.binascii.Error, ValueError) as e:
         context.logger.error(f"Failed to decode base64 image: {e}")
         return context.Response(body=f"Bad Request: Invalid base64 image data - {e}",
                                 content_type='text/plain',
                                 status_code=400)
    except Exception as e:
        context.logger.error(f"Error processing input: {e}")
        return context.Response(body=f"Bad Request: Error processing input - {e}",
                                content_type='text/plain',
                                status_code=400)

    # --- 执行推理 ---
    try:
        context.logger.info("Performing pose estimation inference...")
        # 在指定设备上运行模型推理
        results = model(image, device=device) # results 是一个列表
        context.logger.info("Inference complete.")

        # --- 格式化输出 ---
        output_data = []
        if results:
            result = results[0] # 处理第一张（也是唯一一张）图像的结果
            boxes = result.boxes
            keypoints = result.keypoints
            names = result.names # 获取类别名称 {id: name}

            # 遍历检测到的每个实例
            for i in range(len(boxes)):
                box_data = boxes[i]
                kpt_data = keypoints[i]

                # 边界框信息
                xyxy = box_data.xyxy.cpu().numpy().flatten().tolist()
                confidence = float(box_data.conf.cpu().numpy())
                class_id = int(box_data.cls.cpu().numpy())
                class_name = names.get(class_id, f"unknown_id_{class_id}")

                # 关键点信息
                kpt_xy = kpt_data.xy.cpu().numpy().tolist() # [[x1, y1], [x2, y2], ...]
                kpt_conf = kpt_data.conf.cpu().numpy().tolist() # [[c1], [c2], ...]

                # 组合关键点数据为 [x, y, confidence] 格式
                formatted_keypoints = []
                if kpt_xy and kpt_conf: # 确保关键点数据存在
                    for idx in range(len(kpt_xy)):
                        try:
                            conf_val = kpt_conf[idx][0] if isinstance(kpt_conf[idx], (list, tuple)) else kpt_conf[idx]
                            formatted_keypoints.append([
                                kpt_xy[idx][0], # x
                                kpt_xy[idx][1], # y
                                float(conf_val) # confidence
                            ])
                        except IndexError:
                             # 处理可能的索引越界（如果 conf 格式不符合预期）
                             formatted_keypoints.append([kpt_xy[idx][0], kpt_xy[idx][1], 0.0])


                output_data.append({
                    "box": xyxy, # [xmin, ymin, xmax, ymax]
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name,
                    "keypoints": formatted_keypoints # [[x, y, conf], ...]
                })

        context.logger.info(f"Detected {len(output_data)} instances.")
        # 将结果编码为JSON
        response_body = json.dumps(output_data)
        return context.Response(body=response_body,
                                content_type='application/json',
                                status_code=200)

    except Exception as e:
        context.logger.error(f"Error during inference or result processing: {e}", exc_info=True)
        return context.Response(body=f"Internal server error during inference: {e}",
                                content_type='text/plain',
                                status_code=500)