# -*- coding: utf-8 -*-
"""
Time:     2025/4/10 18:25
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     main.py.py
date:     2025/4/10.py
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
import tempfile
from pathlib import Path
import time # For timing inference

import torch # To set device to CPU
# --- MMDetection3D 相关导入 ---
try:
    from mmdet3d.apis import init_model, inference_detector
    # from mmdet3d.utils import register_all_modules # Older versions might need this
    # register_all_modules()
    mmdet3d_available = True
except ImportError as e:
    logging.error(f"MMDetection3D 或其依赖未安装/导入失败: {e}。请检查 function.yaml 中的构建命令。")
    mmdet3d_available = False
    init_model = None
    inference_detector = None
# ------------------------------

# 初始化 logger
logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOGGING_LEVEL", logging.INFO))
if not logger.handlers:
    handler_stream = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler_stream.setFormatter(formatter)
    logger.addHandler(handler_stream)

# 全局变量
model = None
device = 'cpu' # 强制使用 CPU

def init_context(context):
    """加载 MMDetection3D 模型到 CPU"""
    global model, device
    if not mmdet3d_available:
         raise RuntimeError("MMDetection3D is not available due to import errors.")

    context.logger.info("Initializing MMDetection3D context for CPU...")
    context.logger.info(f"Forcing device: {device}")

    # --- 配置模型和权重路径 ---
    # 假设配置文件和权重文件在构建时放到了 /opt/nuclio/
    config_filename = 'pointpillars_hv_secfpn_8xb6-160e_kitti-3d-3class.py' # <<<--- 确认文件名
    checkpoint_filename = 'hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth' # <<<--- 确认文件名

    config_path = Path("/opt/nuclio") / config_filename
    checkpoint_path = Path("/opt/nuclio") / checkpoint_filename

    if not config_path.is_file():
        raise RuntimeError(f"Config file not found: {config_path}")
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Checkpoint file not found: {checkpoint_path}")
    # ---------------------------

    context.logger.info(f"Loading model from config: {config_path.name}")
    context.logger.info(f"Loading weights from checkpoint: {checkpoint_path.name}")
    load_start_time = time.time()
    try:
        # 初始化模型，明确指定 device='cpu'
        model = init_model(str(config_path), str(checkpoint_path), device=device)
        # model.cfg = cfg # Older versions might need this
        context.user_data.model = model
        load_end_time = time.time()
        context.logger.info(f"MMDetection3D model loaded successfully to CPU in {load_end_time - load_start_time:.2f} seconds.")
    except Exception as e:
        context.logger.error(f"Failed to load MMDetection3D model: {e}", exc_info=True)
        raise RuntimeError(f"Model loading failed: {e}")

def handler(context, event):
    """处理包含 Base64 点云数据的请求 (CPU 推理)"""
    global model, device
    if model is None:
        context.logger.error("Model is not loaded.")
        return context.Response(body="Internal server error: Model not loaded",
                                content_type='text/plain', status_code=500)

    context.logger.info("Received point cloud inference request (CPU).")
    inference_start_time = time.time()

    # --- 解析输入 ---
    temp_pcd_path = None # 初始化临时文件路径变量
    try:
        if not event.content_type or 'application/json' not in event.content_type.lower():
            raise ValueError("Content-Type must be application/json")

        data = None
        if isinstance(event.body, dict): data = event.body
        elif isinstance(event.body, bytes): data = json.loads(event.body.decode('utf-8'))
        else: raise TypeError(f"Unexpected event body type: {type(event.body)}")

        if 'point_cloud' not in data: raise ValueError("Missing 'point_cloud' key in JSON body")
        if 'filename' not in data: raise ValueError("Missing 'filename' key in JSON body (e.g., 'frame_001.ply')")

        point_cloud_b64 = data['point_cloud']
        original_filename = data['filename']
        point_cloud_bytes = base64.b64decode(point_cloud_b64)

        # --- 将点云数据写入临时文件 ---
        suffix = Path(original_filename).suffix
        if suffix.lower() not in ['.ply', '.pcd', '.bin']: # 检查后缀
             logger.warning(f"Filename '{original_filename}' has invalid/missing suffix for point cloud. Assuming default.")
             # 需要根据你的模型输入确定默认或必须的格式，这里假设 .bin for KITTI PointPillars
             suffix = '.bin' if 'kitti' in str(context.user_data.model.cfg.dataset_type).lower() else '.ply'

        # 使用 delete=False 确保文件在 with 块外可用，之后手动删除
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_pcd_file:
            temp_pcd_file.write(point_cloud_bytes)
            temp_pcd_path = temp_pcd_file.name
        context.logger.info(f"Point cloud data saved to temporary file: {temp_pcd_path}")
        # -------------------------------

    except (ValueError, TypeError, json.JSONDecodeError, base64.binascii.Error) as e:
         logger.error(f"Error processing input: {e}", exc_info=True)
         if temp_pcd_path and os.path.exists(temp_pcd_path): os.unlink(temp_pcd_path) # 清理
         return context.Response(body=f"Bad Request: {e}", content_type='text/plain', status_code=400)
    except Exception as e:
         logger.error(f"Unexpected error during input processing: {e}", exc_info=True)
         if temp_pcd_path and os.path.exists(temp_pcd_path): os.unlink(temp_pcd_path) # 清理
         return context.Response(body="Internal server error during input processing.", content_type='text/plain', status_code=500)
    # --- 结束输入解析 ---

    # --- 执行推理 ---
    results_json = None
    try:
        context.logger.info(f"Running CPU inference on {Path(temp_pcd_path).name}...")
        inf_start = time.time()
        # MMDetection3D 推理 - model 已在 CPU 上
        results_list = inference_detector(model, temp_pcd_path)
        inf_time = time.time() - inf_start
        context.logger.info(f"MMDetection3D inference finished in {inf_time:.3f} seconds.")

        # --- 结果后处理: 提取 3D 边界框 (同前 GPU 版本示例，需适配你的模型) ---
        processed_results = []
        if results_list and hasattr(results_list, 'pred_instances_3d'):
             pred_instances = results_list.pred_instances_3d
             if 'bboxes_3d' in pred_instances and 'labels_3d' in pred_instances and 'scores_3d' in pred_instances:
                 bboxes_3d = pred_instances.bboxes_3d
                 labels_3d = pred_instances.labels_3d.cpu().numpy() # 已经在 CPU 上，但习惯性写上
                 scores_3d = pred_instances.scores_3d.cpu().numpy()
                 class_names = model.dataset_meta.get('CLASSES', [f'class_{i}' for i in range(max(labels_3d)+1)])

                 for i in range(len(bboxes_3d)):
                     box_tensor = bboxes_3d.tensor[i].cpu().numpy()
                     label_id = int(labels_3d[i])
                     score = float(scores_3d[i])
                     class_name = class_names[label_id] if label_id < len(class_names) else f'class_{label_id}'

                     if len(box_tensor) >= 7:
                         cx, cy, cz, l, w, h, yaw = box_tensor[:7]
                         processed_results.append({
                             "label": class_name,
                             "score": score,
                             "center_xyz": [float(cx), float(cy), float(cz)],
                             "dimensions_lwh": [float(l), float(w), float(h)],
                             "yaw_angle": float(yaw)
                         })
                     else: logger.warning(f"Box tensor length unexpected: {len(box_tensor)}")
             else: logger.warning("Missing keys in pred_instances_3d.")
        else: logger.warning(f"Unexpected inference result structure: {type(results_list)}")

        results_json = json.dumps(processed_results)
        # -------------------------------------------------------------------

    except Exception as e:
        context.logger.error(f"Error during MMDetection3D inference or processing: {e}", exc_info=True)
        # 返回 500 错误

    finally:
        # --- 清理临时文件 ---
        if temp_pcd_path and os.path.exists(temp_pcd_path):
             try: os.unlink(temp_pcd_path); context.logger.info(f"Temporary file removed: {temp_pcd_path}")
             except OSError as e_rm: logger.error(f"Error removing temp file {temp_pcd_path}: {e_rm}")
        # -------------------

    # --- 返回结果 ---
    inference_total_time = time.time() - inference_start_time
    if results_json is not None:
         logger.info(f"Request processed successfully in {inference_total_time:.2f} seconds. Returning {len(processed_results)} detections.")
         return context.Response(body=results_json, content_type='application/json', status_code=200)
    else:
         logger.error(f"Request failed during inference after {inference_total_time:.2f} seconds.")
         return context.Response(body="Internal server error during inference.", content_type='text/plain', status_code=500)
    # ---------------