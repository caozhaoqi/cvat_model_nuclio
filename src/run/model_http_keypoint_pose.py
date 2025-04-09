# -*- coding: utf-8 -*-
"""
Time:     2025/4/10
Author:   ZhaoQi Cao(czq) - Modified for Pose Testing on Video with Combined XML Output
Version:  V 1.5 (中文) (视频姿态估计测试 - 输出合并的图像XML)
File:     test_nuclio_pose_video_combined_xml.py
Describe: 用于测试部署在Nuclio上的YOLOv8姿态估计函数 (处理视频输入, 保存每帧图像和单个CVAT XML)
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

# --- 配置区 ---
# ！！！修改这里为你部署的姿态估计函数的URL！！！
DEFAULT_NUCLIO_POSE_URL = "http://192.168.10.158:32772" # <<--- 假设姿态估计部署在此端口，请确认！
DEFAULT_VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/1.mp4" # 默认输入视频路径
DEFAULT_OUTPUT_BASE_DIR = "./data/pose_output_combined/" # 保存图像和XML的基础目录
DEFAULT_FRAME_SKIP = 5  # 默认处理每 N 帧 (1 = 处理所有)
REQUEST_TIMEOUT = 60  # 等待Nuclio响应的超时时间（秒）
KEYPOINT_CONF_THRESHOLD = 0.5 # 用于XML中occluded标志和可选绘制的关键点置信度阈值
BOX_CONF_THRESHOLD = 0.5    # 用于可选绘制的边界框置信度阈值

# 创建日志和输出目录（如果不存在）
os.makedirs('./logs/', exist_ok=True)
# 使用 Path 对象创建输出子目录
output_base_dir = Path(DEFAULT_OUTPUT_BASE_DIR)
output_images_dir = output_base_dir / "images"
output_xmls_dir = output_base_dir / "annotations" # XML现在只包含一个文件
output_images_dir.mkdir(parents=True, exist_ok=True)
output_xmls_dir.mkdir(parents=True, exist_ok=True)

LOG_FILE = "./logs/video_pose_testing_combined_xml.log" # 日志文件名

# --- 设置日志记录 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# --- COCO 关键点连接对 和 颜色 (用于可选的绘制，XML生成不直接使用) ---
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (6, 8),
    (7, 9), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (12, 14), (13, 15), (14, 16)
]
SKELETON_COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85)
]
KEYPOINT_COLOR = (0, 0, 255) # 红色
BOX_COLOR = (0, 255, 0) # 绿色

# --- 辅助函数 ---
def encode_frame_to_base64(frame):
    """将OpenCV帧编码为Base64字符串。"""
    try:
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            logging.error("无法将帧编码为JPEG。")
            return None
        b64_string = base64.b64encode(buffer).decode('utf-8')
        return b64_string
    except Exception as e:
        logging.error(f"帧编码过程中出错: {e}")
        return None

def call_nuclio_pose_estimator(base64_image_string, nuclio_url, frame_number):
    """将Base64编码的图像发送给Nuclio姿态估计函数并返回结果。"""
    payload = json.dumps({"image": base64_image_string})
    headers = {'Content-Type': 'application/json'}
    logging.debug(f"帧 {frame_number}: 正在向 {nuclio_url} 发送请求...")
    try:
        start_time = time.time()
        response = requests.post(nuclio_url, headers=headers, data=payload, timeout=REQUEST_TIMEOUT)
        end_time = time.time()
        logging.debug(f"帧 {frame_number}: Nuclio 请求耗时 {end_time - start_time:.2f} 秒。")
        if response.status_code == 200:
            try:
                results = response.json()
                if isinstance(results, list):
                    logging.info(f"帧 {frame_number}: 收到 {len(results)} 个检测实例。")
                    # 验证实例是否包含所需的 pose 结构
                    valid_results = []
                    for instance in results:
                        if isinstance(instance, dict) and \
                           'box' in instance and \
                           'confidence' in instance and \
                           'class_name' in instance and \
                           'keypoints' in instance and \
                           isinstance(instance['keypoints'], list):
                            valid_results.append(instance)
                        else:
                            logging.warning(f"帧 {frame_number}: 跳过格式不完整的实例: {instance}")
                    return valid_results
                else:
                    logging.error(f"帧 {frame_number}: Nuclio 响应不是预期的列表格式。收到: {type(results)}")
                    return None
            except json.JSONDecodeError:
                logging.error(f"帧 {frame_number}: 解析 Nuclio JSON 失败。状态码: {response.status_code}, 响应体: {response.text[:200]}...")
                return None
        else:
            logging.error(f"帧 {frame_number}: Nuclio 函数错误。状态码: {response.status_code}, 响应体: {response.text[:200]}...")
            return None
    except requests.exceptions.Timeout:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 超时 ({REQUEST_TIMEOUT} 秒)。")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 失败: {e}")
        return None
    except Exception as e:
        logging.error(f"帧 {frame_number}: 调用 Nuclio 时意外错误: {e}")
        return None

# --- XML 生成辅助函数 ---
def pretty_print_xml(elem):
    """返回包含声明且格式化（美化）的XML字符串。"""
    try:
        rough_string = ET.tostring(elem, 'utf-8')
        reparsed = minidom.parseString(rough_string)
        xml_str = reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')
        # 移除 minidom 可能产生的多余空行
        xml_str = '\n'.join([line for line in xml_str.split('\n') if line.strip()])
        return xml_str
    except Exception as e:
        logging.error(f"XML美化打印过程中出错: {e}")
        return None

# --- 保存所有结果到单个 CVAT XML 函数 ---
def save_combined_results_to_cvat_xml(all_results, xml_output_path, video_filename, frame_width, frame_height, total_processed_frames, original_total_frames):
    """将所有处理帧的检测结果保存为单个 CVAT XML 1.1 for Images 文件。"""
    logging.info(f"正在为 {total_processed_frames} 个处理过的帧构建合并的 CVAT 图像 XML...")

    # --- 构建XML结构 ---
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    # Meta元信息
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "N/A"
    task_name, _ = os.path.splitext(video_filename)
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(total_processed_frames) # 处理的帧数
    ET.SubElement(task, "mode").text = "annotation" # 图像模式
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    current_time_utc = time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "+00:00"
    ET.SubElement(task, "created").text = current_time_utc
    ET.SubElement(task, "updated").text = current_time_utc
    ET.SubElement(task, "start_frame").text = "0"
    last_processed_frame_num = max(all_results.keys()) if all_results else 0
    ET.SubElement(task, "stop_frame").text = str(last_processed_frame_num - 1 if last_processed_frame_num > 0 else 0)
    ET.SubElement(task, "frame_filter").text = ""

    # 提取并添加所有唯一标签信息
    labels = set()
    has_keypoints_map = {}
    if all_results:
        for frame_dets in all_results.values():
            if frame_dets:
                for det in frame_dets:
                    label_name = str(det.get('class_name', 'unknown'))
                    labels.add(label_name)
                    # 检查是否有有效的关键点数据来决定类型
                    if 'keypoints' in det and isinstance(det['keypoints'], list) and det['keypoints']:
                        has_keypoints_map[label_name] = True

    labels_elem = ET.SubElement(task, "labels")
    if not labels: labels.add('unknown')
    for label_name in sorted(list(labels)):
         label_elem = ET.SubElement(labels_elem, "label")
         ET.SubElement(label_elem, "name").text = label_name
         ET.SubElement(label_elem, "color").text = "" # CVAT会分配颜色
         # --- 根据是否有关键点决定标签类型 ---
         if has_keypoints_map.get(label_name, False):
              ET.SubElement(label_elem, "type").text = "points" # 如果有关节点，类型设为 points
         else:
              # 如果一个标签有时有关节点有时没有（理论上不该发生），则优先设为points
              # 如果确定一个标签永远只是box，则设为rectangle
              ET.SubElement(label_elem, "type").text = "rectangle" # 默认为矩形
         # -------------------------------------
         ET.SubElement(label_elem, "attributes") # 这里不定义属性

    # 添加最小 segments (使用原始总帧数)
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(original_total_frames - 1 if original_total_frames > 0 else 0)
    ET.SubElement(segment, "url").text = "N/A"

    ET.SubElement(task, "owner")
    ET.SubElement(task, "assignee")
    ET.SubElement(task, "subset").text = "Default"

    original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(frame_width)
    ET.SubElement(original_size, "height").text = str(frame_height)
    ET.SubElement(meta, "dumped").text = current_time_utc

    # --- 为每个处理过的帧添加 <image> 标注 ---
    if all_results:
        for frame_number in sorted(all_results.keys()): # 按视频帧号 (1-based) 排序
            detections = all_results[frame_number]

            # 创建 <image> 元素
            image_elem = ET.SubElement(root, "image")
            frame_id_0_based = frame_number - 1 # 计算 0-based 索引
            image_elem.set("id", str(frame_id_0_based))
            # 关键: name 属性使用 0-based 帧索引字符串
            image_elem.set("name", str(frame_id_0_based))
            image_elem.set("width", str(frame_width))
            image_elem.set("height", str(frame_height))

            # 在 <image> 元素内部添加标注
            if detections:
                object_id_counter = 0 # group_id 用于关联 box 和 points
                for det in detections:
                    label_name = str(det.get('class_name', 'unknown'))
                    box = det.get('box')
                    keypoints = det.get('keypoints') # [[x, y, conf], ...]

                    # --- 同时输出 Box 和 Points ---
                    # 1. 输出 Box (总是输出，即使标签类型是 points)
                    if box and len(box) == 4:
                        box_elem = ET.SubElement(image_elem, "box")
                        box_elem.set("label", label_name)
                        box_elem.set("occluded", "0")
                        box_elem.set("group_id", str(object_id_counter)) # 使用 group_id 关联

                        xtl, ytl, xbr, ybr = map(float, box)
                        box_elem.set("xtl", f"{xtl:.2f}")
                        box_elem.set("ytl", f"{ytl:.2f}")
                        box_elem.set("xbr", f"{xbr:.2f}")
                        box_elem.set("ybr", f"{ybr:.2f}")

                        attr_conf_box = ET.SubElement(box_elem, "attribute", name="confidence")
                        try: confidence_val_box = float(det.get('confidence', 0.0))
                        except (ValueError, TypeError): confidence_val_box = 0.0
                        attr_conf_box.text = f"{confidence_val_box:.4f}"

                    # 2. 输出 Points (如果存在有效的关键点数据)
                    if keypoints and isinstance(keypoints, list):
                        points_str_list = []
                        for kpt in keypoints:
                            # 确保每个关键点是 [x, y, conf] 格式
                            if isinstance(kpt, list) and len(kpt) == 3:
                                x, y, conf = kpt
                                # 使用阈值判断遮挡
                                occluded = "1" if conf < KEYPOINT_CONF_THRESHOLD else "0"
                                # CVAT points 格式: x,y,occluded,outside
                                points_str_list.append(f"{float(x):.2f},{float(y):.2f},{occluded},0")
                            else:
                                logging.warning(f"帧 {frame_number}, 物体 {object_id_counter}: 无效的关键点格式: {kpt}")


                        if points_str_list: # 只有当成功格式化了点才创建 <points> 元素
                            points_elem = ET.SubElement(image_elem, "points")
                            points_elem.set("label", label_name)
                            points_elem.set("occluded", "0") # Points 元素本身的 occluded
                            points_elem.set("group_id", str(object_id_counter)) # 使用相同的 group_id
                            points_elem.set("points", ";".join(points_str_list)) # 用分号分隔点

                            # 可选: 在 points 上添加属性，例如平均置信度
                            # avg_kpt_conf = sum(k[2] for k in keypoints if isinstance(k, list) and len(k)==3) / len(points_str_list)
                            # attr_conf_kpt = ET.SubElement(points_elem, "attribute", name="avg_kpt_confidence")
                            # attr_conf_kpt.text = f"{avg_kpt_conf:.4f}"

                    object_id_counter += 1 # 为下一个物体实例增加 group_id
            # else: 如果 detections 为空列表, 则该 <image> 标签下没有子元素

    # --- 结束构建XML结构 ---

    # --- 写入 XML 文件 ---
    try:
        full_xml_string = pretty_print_xml(root)
        if full_xml_string:
            if not full_xml_string.strip().startswith("<?xml"):
                 logging.error("美化打印未能生成有效的XML开头。")
                 raise ValueError("美化打印失败。")
            with open(xml_output_path, "w", encoding="utf-8") as f:
                f.write(full_xml_string)
            logging.info(f"合并的 CVAT 图像 XML 已保存: {xml_output_path}")
        else:
            logging.warning("美化打印失败，回退到基础XML写入器。")
            tree = ET.ElementTree(root)
            if hasattr(ET, 'indent'): ET.indent(tree, space="  ", level=0)
            tree.write(str(xml_output_path), encoding='utf-8', xml_declaration=True)
            logging.info(f"合并的 CVAT 图像 XML 已保存 (后备方案): {xml_output_path}")
    except Exception as e:
        logging.error(f"保存合并的 CVAT XML 文件失败: {e}")


# --- 主执行逻辑 ---
def main(video_path, nuclio_url, output_dir, frame_skip):
    """主函数，执行视频处理、保存帧和合并XML的流程。"""
    # 使用 Path 对象处理输出目录
    output_dir = Path(output_dir)
    output_images_dir = output_dir / "images"
    output_xmls_dir = output_dir / "annotations" # XML 现在只包含一个文件
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_xmls_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"开始处理视频: {video_path}")
    logging.info(f"Nuclio 姿态估计 URL: {nuclio_url}")
    logging.info(f"处理帧间隔: 每 {frame_skip} 帧")
    logging.info(f"输出目录 (图像和XML): {output_dir}")

    # 1. 检查输入视频文件是否存在
    if not os.path.exists(video_path): logging.error(f"输入视频文件未找到: {video_path}"); return

    # 2. 打开视频文件
    cap = cv2.VideoCapture(str(video_path)) # VideoCapture 需要字符串路径
    if not cap.isOpened(): logging.error(f"无法打开视频文件: {video_path}"); return

    # 3. 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    original_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if original_total_frames <= 0:
         logging.warning("无法获取视频总帧数。")
         if frame_width == 0 or frame_height == 0:
             ret, frame = cap.read();
             if ret: frame_height, frame_width, _ = frame.shape; cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
             else: logging.error("无法读取视频帧尺寸。"); cap.release(); return
    logging.info(f"视频信息 - 尺寸: {frame_width}x{frame_height}, FPS: {fps:.2f}, 总帧数: {original_total_frames if original_total_frames > 0 else '未知'}")

    # 4. 初始化计数器、计时器和结果累积器
    frame_count = 0
    processed_frame_count = 0
    all_results = {} # 存储所有帧的结果: {frame_number (1-based): [detections]}
    start_process_time = time.time()

    # 5. 逐帧处理视频
    while True:
        ret, frame = cap.read()
        if not ret: logging.info("视频处理到达结尾或读取错误。"); break
        frame_count += 1

        # --- 跳帧逻辑 ---
        if frame_skip > 1 and frame_count % frame_skip != 0: continue

        # --- 处理当前帧 ---
        processed_frame_count += 1
        logging.info(f"正在处理帧 {frame_count}{f'/{original_total_frames}' if original_total_frames > 0 else ''}...")

        # --- 保存原始帧图像 ---
        # 使用 0-based 索引命名图像文件
        frame_id_0_based = frame_count - 1
        frame_filename = f"{frame_id_0_based:06d}.jpg" # 例如 000000.jpg, 000005.jpg ...
        output_image_path = output_images_dir / frame_filename
        try:
            cv2.imwrite(str(output_image_path), frame)
            logging.debug(f"原始帧图像已保存: {output_image_path}")
        except Exception as e:
            logging.error(f"保存帧 {frame_count} 图像失败: {e}")
            continue
        # ----------------------

        # 编码帧
        b64_string = encode_frame_to_base64(frame)
        if not b64_string: logging.warning(f"因编码错误跳过帧 {frame_count} 的处理。"); continue

        # 调用 Nuclio 姿态估计函数
        detections = call_nuclio_pose_estimator(b64_string, nuclio_url, frame_count)

        # --- 累积结果 ---
        if detections is not None: # 存储处理成功的帧的结果 (包括空列表 [])
            all_results[frame_count] = detections # 使用 1-based 帧号作为键
        else:
            # 如果调用失败，也记录一个空列表，以在XML中生成对应的<image>标签，表示该帧无标注
            all_results[frame_count] = []
            logging.warning(f"帧 {frame_count}: 未收到有效结果，将在XML中标记为空帧。")
        # --------------------

        # --- 进度估计 (可选) ---
        if original_total_frames > 0 and processed_frame_count > 0 and processed_frame_count % 10 == 0:
            try: pass # 省略进度代码
            except Exception as e_est: logging.warning(f"无法估计剩余时间: {e_est}")

    # --- 清理与结束 ---
    cap.release()
    cv2.destroyAllWindows()

    # --- 保存合并的 XML 文件 ---
    # 确定输出XML文件名
    video_basename = os.path.basename(video_path)
    video_name_no_ext, _ = os.path.splitext(video_basename)
    xml_output_filename = f"{video_name_no_ext}_cvat_images_combined_pose.xml" # 新文件名
    xml_output_path = output_xmls_dir / xml_output_filename

    # 即使 all_results 为空（如果所有帧处理都失败），也尝试生成 XML 框架
    # if all_results: # 修改为总是尝试保存
    save_combined_results_to_cvat_xml(
        all_results,
        xml_output_path,
        video_basename, # 用于 <task><name>
        frame_width,
        frame_height,
        processed_frame_count, # 用于 <task><size>
        original_total_frames # 用于 <segments><segment><stop>
    )
    # else:
    #      logging.warning("没有记录到任何有效的检测结果，将不会创建合并的 CVAT XML 文件。")
    # -------------------------

    end_process_time = time.time()
    total_time = max(0, end_process_time - start_process_time)
    logging.info("-" * 30)
    logging.info(f"视频处理完成。")
    logging.info(f"总耗时: {timedelta(seconds=int(total_time))}")
    logging.info(f"总共读取帧数: {frame_count}。")
    logging.info(f"实际处理帧数: {processed_frame_count}。")
    logging.info(f"结果图像保存在: {output_images_dir}")
    logging.info(f"结果合并XML保存在: {xml_output_path}")
    logging.info("-" * 30)


# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理视频, 调用Nuclio姿态估计, 保存每帧图像和单个合并的CVAT XML")
    # ... (命令行参数定义保持不变) ...
    parser.add_argument("-v", "--video", type=str, default=DEFAULT_VIDEO_PATH, help=f"输入视频路径 (默认: {DEFAULT_VIDEO_PATH})")
    parser.add_argument("-u", "--url", type=str, default=DEFAULT_NUCLIO_POSE_URL, help=f"Nuclio函数URL (默认: {DEFAULT_NUCLIO_POSE_URL})")
    parser.add_argument("-od", "--output-dir", type=str, default=DEFAULT_OUTPUT_BASE_DIR, help=f"保存结果的基础目录 (默认: {DEFAULT_OUTPUT_BASE_DIR})")
    parser.add_argument("-fs", "--frame-skip", type=int, default=DEFAULT_FRAME_SKIP, help=f"帧间隔 (1=处理所有) (默认: {DEFAULT_FRAME_SKIP})")
    parser.add_argument("-kpt", "--keypoint-threshold", type=float, default=KEYPOINT_CONF_THRESHOLD, help=f"关键点置信度阈值 (用于XML occluded) (默认: {KEYPOINT_CONF_THRESHOLD})")
    parser.add_argument("-box", "--box-threshold", type=float, default=BOX_CONF_THRESHOLD, help=f"边界框置信度阈值 (用于可选绘制) (默认: {BOX_CONF_THRESHOLD})")


    args = parser.parse_args()

    KEYPOINT_CONF_THRESHOLD = args.keypoint_threshold
    BOX_CONF_THRESHOLD = args.box_threshold # 这个阈值现在只影响可选的绘制函数了
    frame_skip_value = max(1, args.frame_skip)
    output_base_dir = Path(args.output_dir) # 更新 output_base_dir
    output_images_dir = output_base_dir / "images"
    output_xmls_dir = output_base_dir / "annotations"
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_xmls_dir.mkdir(parents=True, exist_ok=True)

    main(args.video, args.url, args.output_dir, frame_skip_value)