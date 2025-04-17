# -*- coding: utf-8 -*-
"""
Time:     2025/4/10
Author:   ZhaoQi Cao(czq) - Modified for Manual-Like XML Output & Video Annotation
Version:  V 2.0 (中文) (视频姿态估计测试 - 输出XML和带标注的视频, 关键点隐藏)
File:     test_nuclio_pose_video_ANNOTATED.py # 重命名
Describe: 用于测试部署在Nuclio上的YOLOv8姿态估计函数 (处理视频输入, 保存XML和带标注的视频, 关键点隐藏)
"""
import cv2
import base64
import requests
import json
import os
import argparse
import logging
import time
from datetime import timedelta
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom # 用于美化打印XML
from pathlib import Path # 使用 Pathlib 处理路径
import html # 用于转义 SVG 中的特殊字符

# --- 配置区 ---
DEFAULT_NUCLIO_POSE_URL = "http://192.168.10.158:32773" # <<--- 确认姿态估计函数 URL
DEFAULT_VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/5e361209ab7274e1ba9957a672e75b88.mov" # 默认输入视频路径
DEFAULT_OUTPUT_BASE_DIR = "./data/pose_output_annotated/" # 修改输出目录名
DEFAULT_FRAME_SKIP = 1
DEFAULT_SAVE_VIDEO = True # 默认保存带标注的视频
REQUEST_TIMEOUT = 60
KEYPOINT_CONF_THRESHOLD = 0.5 # 用于XML中occluded标志 和 绘图标注
VIDEO_CODEC = 'mp4v' # 输出视频的编码器 (如 'mp4v' for .mp4, 'XVID' for .avi)
VIDEO_EXTENSION = '.mp4' # 输出视频的文件扩展名

# 创建日志和输出目录
os.makedirs('./logs/', exist_ok=True)
output_base_dir = Path(DEFAULT_OUTPUT_BASE_DIR)
output_xmls_dir = output_base_dir / "annotations"
output_videos_dir = output_base_dir / "annotated_videos" # <--- 新增: 带标注视频目录
output_xmls_dir.mkdir(parents=True, exist_ok=True)
output_videos_dir.mkdir(parents=True, exist_ok=True) # <--- 新增: 创建目录

LOG_FILE = "./logs/video_pose_testing_annotated.log" # 日志文件名

# --- 设置日志记录 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# --- COCO 关键点名称列表 (顺序必须与模型输出一致) ---
COCO_KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# --- COCO 骨架连接定义 (索引基于 COCO_KP_NAMES, 0-based) ---
# 用于绘图
SKELETON_CONNECTIONS = [
    # 头颈部
    (0, 1), (0, 2), (1, 3), (2, 4),
    # 躯干
    (5, 6), (5, 11), (6, 12), (11, 12),
    # 左臂
    (5, 7), (7, 9),
    # 右臂
    (6, 8), (8, 10),
    # 左腿
    (11, 13), (13, 15),
    # 右腿
    (12, 14), (14, 16)
]

# --- 绘图颜色 (BGR格式) ---
KEYPOINT_COLOR = (0, 255, 0) # 绿色
SKELETON_COLOR = (255, 0, 0) # 蓝色
TEXT_COLOR = (0, 0, 255) # 红色

# --- 辅助函数 (encode_frame_to_base64, call_nuclio_pose_estimator, pretty_print_xml) ---
# (保持不变)
def encode_frame_to_base64(frame):
    try: is_success, buffer = cv2.imencode(".jpg", frame); return base64.b64encode(buffer).decode('utf-8') if is_success else None
    except Exception as e: logging.error(f"帧编码出错: {e}"); return None

def call_nuclio_pose_estimator(base64_image_string, nuclio_url, frame_number):
    payload = json.dumps({"image": base64_image_string})
    headers = {'Content-Type': 'application/json'}
    logging.debug(f"帧 {frame_number}: 发送请求到 {nuclio_url}...")
    try:
        start_time = time.time()
        response = requests.post(nuclio_url, headers=headers, data=payload, timeout=REQUEST_TIMEOUT)
        end_time = time.time(); logging.debug(f"帧 {frame_number}: Nuclio 请求耗时 {end_time - start_time:.2f} 秒。")
        if response.status_code == 200:
            try:
                results = response.json()
                if isinstance(results, list):
                    logging.info(f"帧 {frame_number}: 收到 {len(results)} 个检测实例。")
                    valid_results = []
                    for instance in results:
                        if isinstance(instance, dict) and 'class_name' in instance and 'keypoints' in instance and isinstance(instance['keypoints'], list):
                            if len(instance['keypoints']) == 17: valid_results.append(instance)
                            else: logging.warning(f"帧 {frame_number}: 实例关键点数量 ({len(instance['keypoints'])}) != 17，跳过。实例: {instance}")
                        else: logging.warning(f"帧 {frame_number}: 跳过无效实例: {instance}")
                    return valid_results
                else: logging.error(f"帧 {frame_number}: Nuclio 响应非列表。类型: {type(results)}"); return None
            except json.JSONDecodeError: logging.error(f"帧 {frame_number}: 解析 Nuclio JSON 失败。状态码: {response.status_code}, 响应: {response.text[:200]}..."); return None
        else: logging.error(f"帧 {frame_number}: Nuclio 错误。状态码: {response.status_code}, 响应: {response.text[:200]}..."); return None
    except requests.exceptions.Timeout: logging.error(f"帧 {frame_number}: 请求 Nuclio 超时 ({REQUEST_TIMEOUT} 秒)。"); return None
    except requests.exceptions.RequestException as e: logging.error(f"帧 {frame_number}: 请求 Nuclio 失败: {e}"); return None
    except Exception as e: logging.error(f"帧 {frame_number}: 调用 Nuclio 时意外错误: {e}"); return None

def pretty_print_xml(elem):
    try: rough_string = ET.tostring(elem, 'utf-8'); reparsed = minidom.parseString(rough_string); return '\n'.join([line for line in reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8').split('\n') if line.strip()])
    except Exception as e: logging.error(f"XML美化打印出错: {e}"); return None

# --- 新增: 绘图函数 ---
def draw_pose(frame, detections):
    """在帧上绘制姿态关键点和骨架，仅绘制置信度高于阈值的点。"""
    h, w, _ = frame.shape
    annotated_frame = frame.copy() # 创建副本以绘制

    for det in detections:
        keypoints = det.get('keypoints') # [[x, y, conf], ...]
        label = det.get('class_name', 'unknown')

        if label != 'person' or not keypoints or len(keypoints) != 17:
            continue # 只绘制识别为 person 且有17个关键点的

        # 存储有效的点及其索引
        points_dict = {}
        for i, kpt in enumerate(keypoints):
            if len(kpt) == 3:
                x, y, conf = kpt
                if conf >= KEYPOINT_CONF_THRESHOLD: # 只处理置信度足够的点
                    px, py = int(x), int(y)
                    # 确保点在图像边界内 (可选，防御性编程)
                    if 0 <= px < w and 0 <= py < h:
                        points_dict[i] = (px, py)
                        # 绘制关键点
                        cv2.circle(annotated_frame, (px, py), 3, KEYPOINT_COLOR, -1) # 绘制实心圆

        # 绘制骨架连接线
        for start_idx, end_idx in SKELETON_CONNECTIONS:
            # 检查连接的两个点是否都有效（置信度足够且在图像内）
            if start_idx in points_dict and end_idx in points_dict:
                start_point = points_dict[start_idx]
                end_point = points_dict[end_idx]
                cv2.line(annotated_frame, start_point, end_point, SKELETON_COLOR, 2) # 绘制线条

    return annotated_frame

# --- XML 生成函数 (save_results_to_cvat_manual_like_xml) ---
def save_results_to_cvat_manual_like_xml(all_results, xml_output_path, video_filename, frame_width, frame_height, total_processed_frames, original_total_frames):
    logging.info(f"正在为 {total_processed_frames} 个处理过的帧构建类似手动标注的 CVAT 图像 XML...")
    root = ET.Element("annotations"); ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta"); task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "N/A"; task_name, _ = os.path.splitext(video_filename); ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(total_processed_frames); ET.SubElement(task, "mode").text = "annotation"; ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""; current_time_utc = time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "+00:00"; ET.SubElement(task, "created").text = current_time_utc
    ET.SubElement(task, "updated").text = current_time_utc; ET.SubElement(task, "start_frame").text = "0"; last_processed_frame_num = max(all_results.keys()) if all_results else 0
    ET.SubElement(task, "stop_frame").text = str(last_processed_frame_num - 1 if last_processed_frame_num > 0 else 0); ET.SubElement(task, "frame_filter").text = ""
    labels_elem = ET.SubElement(task, "labels"); main_label = ET.SubElement(labels_elem, "label"); ET.SubElement(main_label, "name").text = "person"
    ET.SubElement(main_label, "color").text = "#c06060"; ET.SubElement(main_label, "type").text = "skeleton"
    svg_string = '<svg><line x1="44.89966583251953" y1="73.41136932373047" x2="44.89966583251953" y2="44.9832763671875" data-type="edge" data-node-from="14" data-node-to="12"></line><line x1="46.57190704345703" y1="93.97993469238281" x2="44.89966583251953" y2="73.41136932373047" data-type="edge" data-node-from="16" data-node-to="14"></line><line x1="55.10033416748047" y1="73.07691955566406" x2="53.762542724609375" y2="94.9832763671875" data-type="edge" data-node-from="15" data-node-to="17"></line><line x1="55.434783935546875" y1="44.64883041381836" x2="55.10033416748047" y2="73.07691955566406" data-type="edge" data-node-from="13" data-node-to="15"></line><line x1="64.13043212890625" y1="38.79598617553711" x2="63.96321105957031" y2="51.00334548950195" data-type="edge" data-node-from="9" data-node-to="11"></line><line x1="55.434783935546875" y1="44.64883041381836" x2="50.25083541870117" y2="14.381271362304688" data-type="edge" data-node-from="13" data-node-to="1"></line><line x1="55.434783935546875" y1="13.043478012084961" x2="64.13043212890625" y2="38.79598617553711" data-type="edge" data-node-from="5" data-node-to="9"></line><line x1="52.25752639770508" y1="12.207357406616211" x2="55.434783935546875" y2="13.043478012084961" data-type="edge" data-node-from="4" data-node-to="5"></line><line x1="50.25083541870117" y1="14.381271362304688" x2="52.25752639770508" y2="12.207357406616211" data-type="edge" data-node-from="1" data-node-to="4"></line><line x1="50.25083541870117" y1="14.381271362304688" x2="44.89966583251953" y2="44.9832763671875" data-type="edge" data-node-from="1" data-node-to="12"></line><line x1="38.21070098876953" y1="37.62541961669922" x2="34.698997497558594" y2="50.501670837402344" data-type="edge" data-node-from="8" data-node-to="10"></line><line x1="40.886287689208984" y1="22.909698486328125" x2="38.21070098876953" y2="37.62541961669922" data-type="edge" data-node-from="6" data-node-to="8"></line><line x1="45.066890716552734" y1="13.879598617553711" x2="40.886287689208984" y2="22.909698486328125" data-type="edge" data-node-from="3" data-node-to="6"></line><line x1="48.57859420776367" y1="12.709030151367188" x2="45.066890716552734" y2="13.879598617553711" data-type="edge" data-node-from="2" data-node-to="3"></line><line x1="50.25083541870117" y1="14.381271362304688" x2="48.57859420776367" y2="12.709030151367188" data-type="edge" data-node-from="1" data-node-to="2"></line><circle r="0.75" cx="50.25083541870117" cy="14.381271362304688" data-type="element node" data-element-id="1" data-node-id="1" data-label-name="1"></circle><circle r="0.75" cx="48.57859420776367" cy="12.709030151367188" data-type="element node" data-element-id="2" data-node-id="2" data-label-name="2"></circle><circle r="0.75" cx="45.066890716552734" cy="13.879598617553711" data-type="element node" data-element-id="3" data-node-id="3" data-label-name="3"></circle><circle r="0.75" cx="52.25752639770508" cy="12.207357406616211" data-type="element node" data-element-id="4" data-node-id="4" data-label-name="4"></circle><circle r="0.75" cx="55.434783935546875" cy="13.043478012084961" data-type="element node" data-element-id="5" data-node-id="5" data-label-name="5"></circle><circle r="0.75" cx="40.886287689208984" cy="22.909698486328125" data-type="element node" data-element-id="6" data-node-id="6" data-label-name="6"></circle><circle r="0.75" cx="59.44816207885742" cy="23.2441463470459" data-type="element node" data-element-id="7" data-node-id="7" data-label-name="7"></circle><circle r="0.75" cx="38.21070098876953" cy="37.62541961669922" data-type="element node" data-element-id="8" data-node-id="8" data-label-name="8"></circle><circle r="0.75" cx="64.13043212890625" cy="38.79598617553711" data-type="element node" data-element-id="9" data-node-id="9" data-label-name="9"></circle><circle r="0.75" cx="34.698997497558594" cy="50.501670837402344" data-type="element node" data-element-id="10" data-node-id="10" data-label-name="10"></circle><circle r="0.75" cx="63.96321105957031" cy="51.00334548950195" data-type="element node" data-element-id="11" data-node-id="11" data-label-name="11"></circle><circle r="0.75" cx="44.89966583251953" cy="44.9832763671875" data-type="element node" data-element-id="12" data-node-id="12" data-label-name="12"></circle><circle r="0.75" cx="55.434783935546875" cy="44.64883041381836" data-type="element node" data-element-id="13" data-node-id="13"></circle><circle r="0.75" cx="44.89966583251953" cy="73.41136932373047" data-type="element node" data-element-id="14" data-node-id="14"></circle><circle r="0.75" cx="55.10033416748047" cy="73.07691955566406" data-type="element node" data-element-id="15" data-node-id="15"></circle><circle r="0.75" cx="46.57190704345703" cy="93.97993469238281" data-type="element node" data-element-id="16" data-node-id="16"></circle><circle r="0.75" cx="53.762542724609375" cy="94.9832763671875" data-type="element node" data-element-id="17" data-node-id="17"></circle></svg>'
    try: svg_elem = ET.fromstring(html.unescape(svg_string)); main_label.append(svg_elem)
    except ET.ParseError: logging.warning("无法解析SVG字符串。")
    ET.SubElement(main_label, "attributes")
    for i in range(1, 18): sub_label = ET.SubElement(labels_elem, "label"); ET.SubElement(sub_label, "name").text = str(i); ET.SubElement(sub_label, "color").text = ""; ET.SubElement(sub_label, "type").text = "points"; ET.SubElement(sub_label, "attributes"); ET.SubElement(sub_label, "parent").text = "person"
    segments = ET.SubElement(task, "segments"); segment = ET.SubElement(segments, "segment"); ET.SubElement(segment, "id").text = "0"; ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(original_total_frames - 1 if original_total_frames > 0 else 0); ET.SubElement(segment, "url").text = "N/A"
    ET.SubElement(task, "owner"); ET.SubElement(task, "assignee"); ET.SubElement(task, "subset").text = "Default"; original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(frame_width); ET.SubElement(original_size, "height").text = str(frame_height); ET.SubElement(meta, "dumped").text = current_time_utc
    if all_results:
        for frame_number in sorted(all_results.keys()):
            detections = all_results[frame_number]; image_elem = ET.SubElement(root, "image"); frame_id_0_based = frame_number - 1; image_elem.set("id", str(frame_id_0_based))
            image_elem.set("name", str(frame_id_0_based)); image_elem.set("width", str(frame_width)); image_elem.set("height", str(frame_height))
            if detections:
                for det_idx, det in enumerate(detections):
                    label_name = str(det.get('class_name', 'unknown')); keypoints = det.get('keypoints')
                    if label_name != 'person' or not keypoints or not isinstance(keypoints, list) or len(keypoints) != 17: logging.warning(f"帧 {frame_number}: 跳过无效检测: {label_name}"); continue
                    skeleton_elem = ET.SubElement(image_elem, "skeleton"); skeleton_elem.set("label", label_name); skeleton_elem.set("source", "manual"); skeleton_elem.set("occluded", "0"); skeleton_elem.set("outside", "0")
                    valid_point_added = False
                    for kpt_idx, kpt in enumerate(keypoints):
                        if isinstance(kpt, list) and len(kpt) == 3:
                            x, y, conf = kpt
                            if conf >= KEYPOINT_CONF_THRESHOLD: # 仅当置信度高于阈值时才添加 <points> 元素
                                point_label = str(kpt_idx + 1)
                                occluded = "0" # 置信度高，标记为未遮挡 (即使 KEYPOINT_CONF_THRESHOLD 可能大于 0.0)
                                outside = "0"
                                point_elem = ET.SubElement(skeleton_elem, "points")
                                point_elem.set("label", point_label)
                                point_elem.set("source", "manual")
                                point_elem.set("occluded", occluded)
                                point_elem.set("outside", outside)
                                point_elem.set("points", f"{float(x):.2f},{float(y):.2f}")
                                valid_point_added = True
                            # else:  如果置信度低于阈值，则不添加 <points> 元素，从而实现 XML 中隐藏
                        else: logging.warning(f"帧 {frame_number}, 实例 {det_idx}: 无效关键点格式 {kpt} @ {kpt_idx}")
                    if not valid_point_added: image_elem.remove(skeleton_elem); logging.warning(f"帧 {frame_number}, 实例 {det_idx}: 移除空 skeleton。")
    try:
        full_xml_string = pretty_print_xml(root)
        if full_xml_string and full_xml_string.strip().startswith("<?xml"):
            with open(xml_output_path, "w", encoding="utf-8") as f: f.write(full_xml_string)
            logging.info(f"XML 已保存: {xml_output_path}")
        else: raise ValueError("美化打印XML失败")
    except Exception as e: logging.error(f"保存 XML 失败: {e}"); tree = ET.ElementTree(root); ET.indent(tree, "  "); tree.write(str(xml_output_path), encoding='utf-8', xml_declaration=True); logging.info(f"XML 已保存 (后备): {xml_output_path}")

# --- 主执行逻辑 ---
def main(video_path, nuclio_url, output_dir, frame_skip, save_video_flag): # <-- 添加 save_video_flag
    """主函数，执行视频处理、保存XML和可选的带标注视频流程。"""
    output_dir = Path(output_dir)
    output_xmls_dir = output_dir / "annotations"
    output_videos_dir = output_dir / "annotated_videos" # <-- 视频输出目录
    output_xmls_dir.mkdir(parents=True, exist_ok=True)
    if save_video_flag: # <-- 仅在需要时创建视频目录
        output_videos_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"开始处理视频: {video_path}")
    logging.info(f"Nuclio URL: {nuclio_url}")
    logging.info(f"帧间隔: 每 {frame_skip} 帧")
    logging.info(f"XML 输出目录: {output_xmls_dir}")
    if save_video_flag:
        logging.info(f"带标注视频输出目录: {output_videos_dir}") # <-- 日志记录
    else:
        logging.info("不保存带标注的视频。")

    # 1. 检查视频
    if not os.path.exists(video_path): logging.error(f"视频未找到: {video_path}"); return

    # 2. 打开视频
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): logging.error(f"无法打开视频: {video_path}"); return

    # 3. 获取属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    original_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logging.info(f"视频信息 - 尺寸: {frame_width}x{frame_height}, FPS: {fps:.2f}, 总帧数: {original_total_frames if original_total_frames > 0 else '未知'}")

    # --- 新增: 初始化 VideoWriter ---
    video_writer = None
    output_video_path = None
    if save_video_flag:
        video_basename = os.path.basename(video_path)
        video_name_no_ext, _ = os.path.splitext(video_basename)
        output_video_filename = f"{video_name_no_ext}_annotated{VIDEO_EXTENSION}"
        output_video_path = output_videos_dir / output_video_filename
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        try:
            video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))
            if not video_writer.isOpened():
                logging.error(f"无法初始化 VideoWriter！请检查编解码器 '{VIDEO_CODEC}' 是否受支持。")
                video_writer = None # 标记为失败
                save_video_flag = False # 禁用后续写入尝试
            else:
                logging.info(f"将把带标注的视频保存到: {output_video_path}")
        except Exception as e:
            logging.error(f"初始化 VideoWriter 时出错: {e}")
            video_writer = None
            save_video_flag = False
    # -------------------------------

    # 4. 初始化
    frame_count = 0
    processed_frame_count = 0
    all_results = {}
    start_process_time = time.time()

    # 5. 逐帧处理
    while True:
        ret, frame = cap.read()
        if not ret: logging.info("视频处理结束或读取错误。"); break
        frame_count += 1

        current_frame_to_process = False
        if frame_skip <= 1 or frame_count % frame_skip == 0:
             current_frame_to_process = True
             processed_frame_count += 1
             logging.info(f"正在处理帧 {frame_count}{f'/{original_total_frames}' if original_total_frames > 0 else ''}...")

        annotated_frame = frame # 默认使用原始帧

        if current_frame_to_process:
            b64_string = encode_frame_to_base64(frame)
            if not b64_string:
                logging.warning(f"因编码错误跳过帧 {frame_count} 的处理。")
                detections = None
            else:
                detections = call_nuclio_pose_estimator(b64_string, nuclio_url, frame_count)

            if detections is not None:
                all_results[frame_count] = detections
                # --- 新增: 绘制标注 ---
                if save_video_flag and video_writer: # 只有需要保存且 writer 初始化成功时才绘制
                    annotated_frame = draw_pose(frame, detections) # 在副本上绘制
                # ------------------------
            else:
                all_results[frame_count] = []
                logging.warning(f"帧 {frame_count}: 未收到有效结果，将在XML中标记为空帧。")
                # 如果没有检测结果，写入视频的仍然是原始帧 (annotated_frame 默认为 frame)

        # --- 新增: 写入视频帧 ---
        if save_video_flag and video_writer:
            video_writer.write(annotated_frame) # 写入处理后的帧或原始帧
        # -------------------------

    # --- 清理与结束 ---
    cap.release()
    if video_writer: # <-- 新增: 释放 video writer
        video_writer.release()
        logging.info("带标注视频写入器已释放。")
    cv2.destroyAllWindows() # 实际上在此脚本中可能不需要

    # --- 保存 XML 文件 ---
    video_basename = os.path.basename(video_path)
    video_name_no_ext, _ = os.path.splitext(video_basename)
    xml_output_filename = f"{video_name_no_ext}_cvat_manual_like_pose.xml"
    xml_output_path = output_xmls_dir / xml_output_filename
    save_results_to_cvat_manual_like_xml(all_results, xml_output_path, video_basename, frame_width, frame_height, processed_frame_count, original_total_frames)

    # --- 结束日志 ---
    end_process_time = time.time(); total_time = max(0, end_process_time - start_process_time)
    logging.info("-" * 30); logging.info(f"视频处理完成。"); logging.info(f"总耗时: {timedelta(seconds=int(total_time))}")
    logging.info(f"总读取帧数: {frame_count}。"); logging.info(f"实际处理帧数: {processed_frame_count}。")
    logging.info(f"结果 XML 保存在: {xml_output_path}")
    if output_video_path: # <-- 新增: 如果生成了视频路径，则打印
        logging.info(f"带标注视频保存在: {output_video_path}")
    logging.info("-" * 30)


# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理视频, 调用Nuclio姿态估计, 保存XML和可选的带标注视频")
    parser.add_argument("-v", "--video", type=str, default=DEFAULT_VIDEO_PATH, help=f"输入视频路径 (默认: {DEFAULT_VIDEO_PATH})")
    parser.add_argument("-u", "--url", type=str, default=DEFAULT_NUCLIO_POSE_URL, help=f"Nuclio函数URL (默认: {DEFAULT_NUCLIO_POSE_URL})")
    parser.add_argument("-od", "--output-dir", type=str, default=DEFAULT_OUTPUT_BASE_DIR, help=f"保存结果的基础目录 (默认: {DEFAULT_OUTPUT_BASE_DIR})")
    parser.add_argument("-fs", "--frame-skip", type=int, default=DEFAULT_FRAME_SKIP, help=f"帧间隔 (1=处理所有) (默认: {DEFAULT_FRAME_SKIP})")
    parser.add_argument("-kpt", "--keypoint-threshold", type=float, default=KEYPOINT_CONF_THRESHOLD, help=f"关键点置信度阈值 (用于绘图和XML occluded) (默认: {KEYPOINT_CONF_THRESHOLD})")
    parser.add_argument("--save-video", action='store_true', default=DEFAULT_SAVE_VIDEO, help=f"是否保存带标注的视频文件 (默认: {DEFAULT_SAVE_VIDEO})") # <-- 新增参数

    args = parser.parse_args()

    KEYPOINT_CONF_THRESHOLD = args.keypoint_threshold
    frame_skip_value = max(1, args.frame_skip)
    save_video_flag = args.save_video # <-- 获取标志

    output_base_dir = Path(args.output_dir)
    output_xmls_dir = output_base_dir / "annotations"
    output_videos_dir = output_base_dir / "annotated_videos"
    output_xmls_dir.mkdir(parents=True, exist_ok=True)
    if save_video_flag: # <-- 根据标志创建目录
        output_videos_dir.mkdir(parents=True, exist_ok=True)

    main(args.video, args.url, args.output_dir, frame_skip_value, save_video_flag) # <-- 传递标志给 main