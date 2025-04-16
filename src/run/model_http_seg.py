# -*- coding: utf-8 -*-
"""
Time:     2025/4/15 16:34
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     model_http_seg.py
date:     2025/4/15.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/4/10 (Adaptation Date)
Author:   ZhaoQi Cao(czq) - Adapted for Instance Segmentation
Version:  V 1.0 (中文) (视频实例分割测试 - 输出XML和带标注的视频)
File:     test_nuclio_segmentation_video.py # 重命名
Describe: 用于测试部署在Nuclio上的YOLOv8实例分割函数 (处理视频输入, 保存XML和带标注的视频)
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
import random # 用于生成随机颜色 (可选)
# import html # 如果需要解析SVG (在此版本中未使用)

# --- 配置区 ---
DEFAULT_NUCLIO_SEG_URL = "http://192.168.10.158:32792" # <<--- **修改这里** 指向你的分割函数 URL
DEFAULT_VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/13.2.mp4" # <<--- **修改这里** 默认输入视频路径
DEFAULT_OUTPUT_BASE_DIR = "./data/segmentation_output_annotated/" # 修改输出目录名
DEFAULT_FRAME_SKIP = 1
DEFAULT_SAVE_VIDEO = True # 默认保存带标注的视频
REQUEST_TIMEOUT = 120 # 分割可能更耗时，增加超时
CONF_THRESHOLD = 0.35 # 用于过滤检测结果和绘图标注的置信度阈值
VIDEO_CODEC = 'mp4v' # 输出视频的编码器 (如 'mp4v' for .mp4, 'XVID' for .avi)
VIDEO_EXTENSION = '.mp4' # 输出视频的文件扩展名
DRAW_BOX = True # 是否绘制边界框
DRAW_MASK = True # 是否绘制分割掩码
DRAW_LABEL = True # 是否绘制类别和置信度标签
MASK_ALPHA = 0.4 # 分割掩码的透明度

# 创建日志和输出目录
os.makedirs('./logs/', exist_ok=True)
output_base_dir = Path(DEFAULT_OUTPUT_BASE_DIR)
output_xmls_dir = output_base_dir / "annotations"
output_videos_dir = output_base_dir / "annotated_videos"
output_xmls_dir.mkdir(parents=True, exist_ok=True)
output_videos_dir.mkdir(parents=True, exist_ok=True)

LOG_FILE = "./logs/video_segmentation_testing_annotated.log" # 日志文件名

# --- 设置日志记录 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# --- 颜色列表 (用于绘图) ---
# 你可以定义一个更长的颜色列表或使用随机颜色
COLOR_LIST_BGR = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (192, 192, 192), (128, 0, 0), (0, 128, 0), (0, 0, 128)
]

def get_color(index):
    """获取一个颜色用于绘制"""
    return COLOR_LIST_BGR[index % len(COLOR_LIST_BGR)]

# --- 辅助函数 (encode_frame_to_base64, call_nuclio_segmentor, pretty_print_xml) ---
def encode_frame_to_base64(frame):
    """将 OpenCV 帧编码为 Base64 字符串"""
    try:
        is_success, buffer = cv2.imencode(".jpg", frame)
        if is_success:
            return base64.b64encode(buffer).decode('utf-8')
        else:
            logging.warning("帧编码失败 (cv2.imencode 返回 False)。")
            return None
    except Exception as e:
        logging.error(f"帧编码时发生异常: {e}")
        return None

def call_nuclio_segmentor(base64_image_string, nuclio_url, frame_number):
    """调用 Nuclio 实例分割函数并解析结果"""
    payload = json.dumps({"image": base64_image_string})
    headers = {'Content-Type': 'application/json'}
    logging.debug(f"帧 {frame_number}: 发送请求到 {nuclio_url}...")
    try:
        start_time = time.time()
        response = requests.post(nuclio_url, headers=headers, data=payload, timeout=REQUEST_TIMEOUT)
        end_time = time.time()
        logging.debug(f"帧 {frame_number}: Nuclio 请求耗时 {end_time - start_time:.2f} 秒。")

        if response.status_code == 200:
            try:
                results = response.json()
                # --- 验证响应格式 ---
                if isinstance(results, list):
                    logging.info(f"帧 {frame_number}: 收到 {len(results)} 个检测实例。")
                    valid_results = []
                    for instance in results:
                        if (isinstance(instance, dict) and
                            'box_normalized' in instance and isinstance(instance['box_normalized'], list) and len(instance['box_normalized']) == 4 and
                            'confidence' in instance and isinstance(instance['confidence'], (float, int)) and
                            'class_name' in instance and isinstance(instance['class_name'], str) and
                            'mask_polygon_normalized' in instance and isinstance(instance['mask_polygon_normalized'], list)):
                            # 可选：进一步验证 mask_polygon_normalized 内部结构
                            valid_results.append(instance)
                        else:
                            logging.warning(f"帧 {frame_number}: 跳过无效或格式不正确的实例: {str(instance)[:200]}...") # 打印部分内容避免过长日志
                    return valid_results
                else:
                    logging.error(f"帧 {frame_number}: Nuclio 响应不是列表。类型: {type(results)}, 响应: {str(response.text)[:200]}...")
                    return None
            except json.JSONDecodeError:
                logging.error(f"帧 {frame_number}: 解析 Nuclio JSON 失败。状态码: {response.status_code}, 响应: {response.text[:200]}...")
                return None
        else:
            logging.error(f"帧 {frame_number}: Nuclio 错误。状态码: {response.status_code}, 响应: {response.text[:200]}...")
            return None
    except requests.exceptions.Timeout:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 超时 ({REQUEST_TIMEOUT} 秒)。")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 失败: {e}")
        return None
    except Exception as e:
        logging.error(f"帧 {frame_number}: 调用 Nuclio 时发生意外错误: {e}")
        return None

def pretty_print_xml(elem):
    """美化打印 XML Element"""
    try:
        rough_string = ET.tostring(elem, 'utf-8')
        reparsed = minidom.parseString(rough_string)
        # 移除空行
        pretty_xml = '\n'.join([line for line in reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8').split('\n') if line.strip()])
        return pretty_xml
    except Exception as e:
        logging.error(f"XML美化打印出错: {e}")
        # 提供一个基础的回退格式化
        try:
            ET.indent(elem, space="  ")
            return ET.tostring(elem, encoding='unicode')
        except Exception: # 如果连 ET.indent 都失败
             return ET.tostring(elem, encoding='unicode') # 返回原始格式


# --- 新增: 绘图函数 (用于实例分割) ---
def draw_segmentation(frame, detections, conf_threshold):
    """在帧上绘制实例分割结果 (边界框、掩码、标签)。"""
    h, w, _ = frame.shape
    annotated_frame = frame.copy() # 用于绘制的副本
    overlay = frame.copy() # 用于绘制透明掩码的图层

    instance_count = 0
    for i, det in enumerate(detections):
        confidence = det.get('confidence', 0)
        if confidence < conf_threshold:
            continue

        box_norm = det.get('box_normalized') # [x1, y1, x2, y2] normalized
        mask_poly_norm = det.get('mask_polygon_normalized') # [[x1, y1], [x2, y2], ...] normalized
        label = det.get('class_name', 'unknown')
        label_text = f"{label}: {confidence:.2f}"

        color = get_color(i) # 为每个实例获取颜色

        # --- 绘制掩码 ---
        if DRAW_MASK and mask_poly_norm:
            try:
                # 将归一化多边形点转换为像素坐标
                mask_points_px = np.array(mask_poly_norm) * np.array([w, h])
                mask_points_px = mask_points_px.astype(np.int32)
                # 绘制填充的多边形到 overlay 层
                cv2.fillPoly(overlay, [mask_points_px], color)
            except Exception as e:
                logging.warning(f"绘制掩码时出错 (实例 {i}): {e}. Mask data: {str(mask_poly_norm)[:100]}")


        # --- 绘制边界框 ---
        if DRAW_BOX and box_norm:
            try:
                x1, y1, x2, y2 = box_norm
                pt1 = (int(x1 * w), int(y1 * h))
                pt2 = (int(x2 * w), int(y2 * h))
                cv2.rectangle(annotated_frame, pt1, pt2, color, 2) # 绘制矩形框
            except Exception as e:
                logging.warning(f"绘制边界框时出错 (实例 {i}): {e}. Box data: {box_norm}")

        # --- 绘制标签 ---
        if DRAW_LABEL and box_norm: # 使用框的位置来放置标签
             try:
                x1, y1 = int(box_norm[0] * w), int(box_norm[1] * h)
                # 计算文本大小以创建背景
                (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                # 标签位置 (框的左上角上方)
                label_origin = (x1, max(0, y1 - text_height - baseline // 2)) # 确保不超出顶部
                # 绘制文本背景矩形
                cv2.rectangle(annotated_frame,
                              label_origin,
                              (label_origin[0] + text_width, label_origin[1] + text_height + baseline),
                              color, -1) # -1 表示填充
                # 绘制文本 (使用对比色，例如白色)
                cv2.putText(annotated_frame, label_text,
                            (label_origin[0], label_origin[1] + text_height + baseline // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
             except Exception as e:
                 logging.warning(f"绘制标签时出错 (实例 {i}): {e}. Label: {label_text}")

        instance_count += 1

    # --- 合并掩码图层 ---
    if instance_count > 0: # 只有在绘制了至少一个掩码时才合并
        cv2.addWeighted(overlay, MASK_ALPHA, annotated_frame, 1 - MASK_ALPHA, 0, annotated_frame)

    return annotated_frame


# --- XML 生成函数 (用于实例分割, CVAT 多边形格式) ---
def save_results_to_cvat_polygon_xml(all_results, xml_output_path, video_filename, frame_width, frame_height, total_processed_frames, original_total_frames, conf_threshold):
    """将实例分割结果保存为类似 CVAT 手动标注的多边形格式 XML"""
    logging.info(f"正在为 {total_processed_frames} 个处理过的帧构建 CVAT 多边形 XML...")
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    # --- Meta ---
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "N/A"
    task_name, _ = os.path.splitext(video_filename)
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(total_processed_frames) # 使用处理过的帧数
    ET.SubElement(task, "mode").text = "interpolation" # 或者 "annotation"，取决于你希望的模式
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    current_time_utc = time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "+00:00"
    ET.SubElement(task, "created").text = current_time_utc
    ET.SubElement(task, "updated").text = current_time_utc
    ET.SubElement(task, "start_frame").text = "0"
    # 计算停止帧号（基于处理过的帧的最大编号）
    last_processed_frame_num = max(all_results.keys()) if all_results else 0
    ET.SubElement(task, "stop_frame").text = str(last_processed_frame_num - 1 if last_processed_frame_num > 0 else 0) # 0-based
    ET.SubElement(task, "frame_filter").text = ""

    # --- Labels ---
    # 简化处理：不在此处预定义所有可能的标签。CVAT 通常可以从 polygon/track 标签中自动识别。
    # 如果需要严格预定义，可以在这里添加 <label> 元素。
    labels_elem = ET.SubElement(task, "labels")
    # 示例：可以添加一个通用标签，或者留空
    # generic_label = ET.SubElement(labels_elem, "label")
    # ET.SubElement(generic_label, "name").text = "object" # 或具体的类别名
    # ET.SubElement(generic_label, "color").text = "#ff0000"
    # ET.SubElement(generic_label, "type").text = "polygon"
    # ET.SubElement(generic_label, "attributes")

    # --- Segments ---
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    # 使用原始总帧数作为视频段的结束
    ET.SubElement(segment, "stop").text = str(original_total_frames - 1 if original_total_frames > 0 else last_processed_frame_num - 1) # 0-based
    ET.SubElement(segment, "url").text = "N/A" # 或实际的视频URL（如果CVAT需要）

    ET.SubElement(task, "owner")
    ET.SubElement(task, "assignee")
    ET.SubElement(task, "subset").text = "Default"
    original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(frame_width)
    ET.SubElement(original_size, "height").text = str(frame_height)
    ET.SubElement(meta, "dumped").text = current_time_utc

    # --- 添加图像和多边形数据 ---
    track_id_counter = 0 # 为每个实例分配 track id
    if all_results:
        for frame_number in sorted(all_results.keys()):
            detections = all_results[frame_number]
            frame_id_0_based = frame_number - 1 # CVAT 使用 0-based 帧 ID

            # 检查该帧是否有检测结果
            valid_detections_in_frame = [det for det in detections if det.get('confidence', 0) >= conf_threshold]

            if not valid_detections_in_frame:
                # 如果需要为空帧创建 <image> 标签 (可选)
                # image_elem = ET.SubElement(root, "image")
                # image_elem.set("id", str(frame_id_0_based))
                # image_elem.set("name", f"frame_{frame_id_0_based:06d}") # 示例名称
                # image_elem.set("width", str(frame_width))
                # image_elem.set("height", str(frame_height))
                continue # 跳过没有有效检测的帧，以减少XML大小 (或者添加空 image 标签)

            # 为有检测结果的帧创建 <track> (如果需要跨帧追踪) 或直接创建 <image> 包含 <polygon>
            # 这里我们为每个检测实例创建一个新的 track id (简化处理，不进行实际追踪)
            # 或者，可以直接在 <image> 下创建 <polygon>
            image_elem = ET.SubElement(root, "image")
            image_elem.set("id", str(frame_id_0_based))
            # image_elem.set("name", f"frame_{frame_id_0_based:06d}") # 可选名称
            image_elem.set("width", str(frame_width))
            image_elem.set("height", str(frame_height))


            for det_idx, det in enumerate(valid_detections_in_frame):
                label_name = det.get('class_name', 'unknown')
                mask_poly_norm = det.get('mask_polygon_normalized')

                if not mask_poly_norm:
                    logging.warning(f"帧 {frame_number}, 实例 {det_idx}: 缺少掩码数据，跳过。")
                    continue

                # --- 创建 <polygon> ---
                poly_elem = ET.SubElement(image_elem, "polygon") # 直接在 image 下创建 polygon
                poly_elem.set("label", label_name)
                # track_id = track_id_counter # 分配 ID
                # poly_elem.set("track_id", str(track_id)) # 如果使用 track
                poly_elem.set("source", "auto") # 标记为自动生成
                poly_elem.set("occluded", "0") # 简化处理，默认不遮挡
                poly_elem.set("outside", "0") # 简化处理，默认在图像内
                poly_elem.set("keyframe", "1") # 标记为关键帧

                # --- 处理多边形点 ---
                try:
                    # 将归一化坐标转换为绝对像素坐标
                    points_px = (np.array(mask_poly_norm) * np.array([frame_width, frame_height])).round(2)
                    # 格式化为 CVAT 期望的字符串 "x1,y1;x2,y2;..."
                    points_str = ";".join([f"{p[0]},{p[1]}" for p in points_px])
                    poly_elem.set("points", points_str)
                except Exception as e:
                    logging.error(f"帧 {frame_number}, 实例 {det_idx}: 转换或格式化掩码点时出错: {e}")
                    image_elem.remove(poly_elem) # 移除无效的多边形
                    continue

                # --- 添加属性 (可选) ---
                # attr_elem = ET.SubElement(poly_elem, "attribute", name="confidence")
                # attr_elem.text = f"{det.get('confidence', 0):.4f}"

                # track_id_counter += 1 # 增加 track id 计数器

    # --- 保存 XML ---
    try:
        full_xml_string = pretty_print_xml(root)
        if full_xml_string and xml_output_path:
             # 确保输出路径是字符串
            xml_output_path_str = str(xml_output_path)
            with open(xml_output_path_str, "w", encoding="utf-8") as f:
                # 确保写入 XML 声明
                if not full_xml_string.strip().startswith("<?xml"):
                    f.write('<?xml version="1.0" encoding="utf-8"?>\n')
                f.write(full_xml_string)
            logging.info(f"XML 已保存: {xml_output_path_str}")
        else:
            raise ValueError("XML美化打印失败或输出路径无效")
    except Exception as e:
        logging.error(f"保存 XML 失败: {e}")
        # 后备：使用 ElementTree 的默认写入器
        try:
             xml_output_path_str = str(xml_output_path)
             tree = ET.ElementTree(root)
             ET.indent(tree, "  ") # 尝试基础缩进
             tree.write(xml_output_path_str, encoding='utf-8', xml_declaration=True)
             logging.info(f"XML 已保存 (使用后备写入器): {xml_output_path_str}")
        except Exception as fallback_e:
             logging.error(f"后备 XML 写入也失败: {fallback_e}")


# --- 主执行逻辑 ---
def main(video_path, nuclio_url, output_dir, frame_skip, conf_threshold, save_video_flag):
    """主函数，执行视频处理、调用分割、保存XML和可选的带标注视频流程。"""
    output_dir = Path(output_dir)
    output_xmls_dir = output_dir / "annotations"
    output_videos_dir = output_dir / "annotated_videos"
    output_xmls_dir.mkdir(parents=True, exist_ok=True)
    if save_video_flag:
        output_videos_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"开始处理视频: {video_path}")
    logging.info(f"Nuclio 分割 URL: {nuclio_url}")
    logging.info(f"帧间隔: 每 {frame_skip} 帧")
    logging.info(f"置信度阈值: {conf_threshold}")
    logging.info(f"XML 输出目录: {output_xmls_dir}")
    if save_video_flag:
        logging.info(f"带标注视频输出目录: {output_videos_dir}")
    else:
        logging.info("不保存带标注的视频。")

    # 1. 检查视频
    if not os.path.exists(video_path):
        logging.error(f"视频未找到: {video_path}")
        return

    # 2. 打开视频
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.error(f"无法打开视频: {video_path}")
        return

    # 3. 获取属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    original_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logging.info(f"视频信息 - 尺寸: {frame_width}x{frame_height}, FPS: {fps:.2f}, 总帧数: {original_total_frames if original_total_frames > 0 else '未知'}")

    # --- 初始化 VideoWriter ---
    video_writer = None
    output_video_path = None
    if save_video_flag:
        video_basename = os.path.basename(video_path)
        video_name_no_ext, _ = os.path.splitext(video_basename)
        output_video_filename = f"{video_name_no_ext}_segmented{VIDEO_EXTENSION}"
        output_video_path = output_videos_dir / output_video_filename
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        try:
            video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))
            if not video_writer.isOpened():
                logging.error(f"无法初始化 VideoWriter！检查编解码器 '{VIDEO_CODEC}'。禁用视频保存。")
                video_writer = None
                save_video_flag = False # 禁用后续写入
            else:
                logging.info(f"将把带标注的视频保存到: {output_video_path}")
        except Exception as e:
            logging.error(f"初始化 VideoWriter 时出错: {e}. 禁用视频保存。")
            video_writer = None
            save_video_flag = False

    # 4. 初始化
    frame_count = 0
    processed_frame_count = 0
    all_results = {} # key: frame_number (1-based), value: list of detections
    start_process_time = time.time()

    # 5. 逐帧处理
    while True:
        ret, frame = cap.read()
        if not ret:
            logging.info("视频处理结束或读取错误。")
            break
        frame_count += 1 # 帧号从 1 开始计数

        current_frame_to_process = False
        # 应用帧跳过逻辑
        if frame_skip <= 1 or (frame_count - 1) % frame_skip == 0: # (frame_count-1) 使其从第0帧开始判断
             current_frame_to_process = True
             processed_frame_count += 1
             logging.info(f"正在处理帧 {frame_count}{f'/{original_total_frames}' if original_total_frames > 0 else ''}...")

        annotated_frame = frame # 默认写入原始帧，除非需要保存且有标注

        if current_frame_to_process:
            b64_string = encode_frame_to_base64(frame)
            if not b64_string:
                logging.warning(f"因编码错误跳过帧 {frame_count} 的处理。")
                detections = None
            else:
                detections = call_nuclio_segmentor(b64_string, nuclio_url, frame_count)

            # 存储结果 (即使为 None 或空列表，也要存储以表示该帧已被处理)
            all_results[frame_count] = detections if detections is not None else []

            # --- 绘制标注 ---
            if save_video_flag and video_writer:
                if detections: # 只有当有检测结果时才绘制
                    annotated_frame = draw_segmentation(frame, detections, conf_threshold)
                # else: annotated_frame 保持为原始帧 frame

        # --- 写入视频帧 ---
        if save_video_flag and video_writer:
            try:
                video_writer.write(annotated_frame) # 写入带标注的帧或原始帧
            except Exception as e:
                 logging.error(f"写入视频帧 {frame_count} 时出错: {e}")
                 # 可选：考虑停止写入或标记错误
                 # save_video_flag = False
                 # video_writer.release()
                 # video_writer = None


    # --- 清理与结束 ---
    cap.release()
    if video_writer:
        video_writer.release()
        logging.info("带标注视频写入器已释放。")

    # --- 保存 XML 文件 ---
    video_basename = os.path.basename(video_path)
    video_name_no_ext, _ = os.path.splitext(video_basename)
    xml_output_filename = f"{video_name_no_ext}_cvat_polygon.xml"
    xml_output_path = output_xmls_dir / xml_output_filename
    save_results_to_cvat_polygon_xml(
        all_results,
        xml_output_path,
        video_basename,
        frame_width,
        frame_height,
        processed_frame_count,
        original_total_frames,
        conf_threshold # 传递阈值给XML保存函数，以过滤写入的检测
    )

    # --- 结束日志 ---
    end_process_time = time.time()
    total_time = max(0, end_process_time - start_process_time)
    logging.info("-" * 30)
    logging.info(f"视频处理完成。")
    logging.info(f"总耗时: {timedelta(seconds=int(total_time))}")
    logging.info(f"总读取帧数: {frame_count}。")
    logging.info(f"实际处理帧数 (发送到Nuclio): {processed_frame_count}。")
    logging.info(f"结果 XML 保存在: {xml_output_path}")
    if output_video_path and os.path.exists(output_video_path):
        logging.info(f"带标注视频保存在: {output_video_path}")
    elif save_video_flag and not output_video_path:
         logging.warning("设置了保存视频但未能生成视频文件路径。")
    logging.info("-" * 30)


# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理视频, 调用Nuclio实例分割, 保存XML和可选的带标注视频")
    parser.add_argument("-v", "--video", type=str, default=DEFAULT_VIDEO_PATH, help=f"输入视频路径 (默认: {DEFAULT_VIDEO_PATH})")
    parser.add_argument("-u", "--url", type=str, default=DEFAULT_NUCLIO_SEG_URL, help=f"Nuclio实例分割函数URL (默认: {DEFAULT_NUCLIO_SEG_URL})")
    parser.add_argument("-od", "--output-dir", type=str, default=DEFAULT_OUTPUT_BASE_DIR, help=f"保存结果的基础目录 (默认: {DEFAULT_OUTPUT_BASE_DIR})")
    parser.add_argument("-fs", "--frame-skip", type=int, default=DEFAULT_FRAME_SKIP, help=f"帧间隔 (1=处理所有) (默认: {DEFAULT_FRAME_SKIP})")
    parser.add_argument("-ct", "--confidence-threshold", type=float, default=CONF_THRESHOLD, help=f"检测置信度阈值 (用于绘图和XML过滤) (默认: {CONF_THRESHOLD})")
    parser.add_argument("--save-video", action='store_true', default=DEFAULT_SAVE_VIDEO, help=f"是否保存带标注的视频文件 (默认: {DEFAULT_SAVE_VIDEO})")

    args = parser.parse_args()

    # 更新全局变量或传递参数
    CONF_THRESHOLD = args.confidence_threshold
    frame_skip_value = max(1, args.frame_skip) # 确保至少为 1
    save_video_flag = args.save_video

    # 再次确保目录存在 (以防 argparse 的默认值与常量不同步)
    output_base_dir_arg = Path(args.output_dir)
    output_xmls_dir_arg = output_base_dir_arg / "annotations"
    output_videos_dir_arg = output_base_dir_arg / "annotated_videos"
    output_xmls_dir_arg.mkdir(parents=True, exist_ok=True)
    if save_video_flag:
        output_videos_dir_arg.mkdir(parents=True, exist_ok=True)

    # 检查 URL 是否被修改
    if args.url == "http://<YOUR_NUCLIO_IP>:<YOUR_NUCLIO_PORT>":
        logging.warning("Nuclio URL 未通过命令行参数修改，请确保默认 URL 正确或使用 --url 参数指定!")
        # 可以选择在这里退出或继续使用默认值
        # import sys
        # sys.exit("错误：需要指定有效的 Nuclio URL。")

    main(args.video, args.url, args.output_dir, frame_skip_value, CONF_THRESHOLD, save_video_flag)