# -*- coding: utf-8 -*-
"""
Time:     2025/4/8 09:56
Author:   ZhaoQi Cao(czq)
Version:  V 1.4 (中文) (输出CVAT图像XML - 解决持久化问题)
File:     model_http_yolo_to_cvat_images_cn.py # 重命名文件
date:     2025/4/9
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import cv2
import base64
import requests
import json
import os
import logging
import time
from datetime import timedelta
import xml.etree.ElementTree as ET
from xml.dom import minidom # 用于美化打印XML

# --- 配置区 ---
VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/大提琴515515.mp4"  # <<<--- 修改这里: 你的视频文件的完整路径
NUCLIO_FUNCTION_URL = "http://192.168.10.158:32774" # YOLOv8检测器的端口
OUTPUT_DIR = "./data/"  # 输出XML文件的目录
LOG_FILE = "./logs/video_processing_cvat_images_cn.log"  # 日志文件名
FRAME_SKIP = 5  # 处理每 N 帧 (1 = 处理所有帧, 5 = 每5帧处理1帧)
REQUEST_TIMEOUT = 30  # 等待Nuclio响应的超时时间（秒）

# 创建日志和数据目录（如果不存在）
os.makedirs('./logs/', exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- 设置日志记录 ---
logging.basicConfig(
    level=logging.INFO, # 日志级别
    format='%(asctime)s - %(levelname)s - %(message)s', # 日志格式
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),  # 输出日志到文件，使用utf-8编码
        logging.StreamHandler()  # 同时输出日志到控制台
    ]
)


# --- 辅助函数 ---
def encode_frame_to_base64(frame):
    """将OpenCV读取的帧(NumPy数组)编码为Base64字符串。"""
    try:
        # 将帧编码为内存中的JPEG格式
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            logging.error("无法将帧编码为JPEG。")
            return None
        # 将字节缓冲区编码为Base64字符串
        b64_string = base64.b64encode(buffer).decode('utf-8')
        return b64_string
    except Exception as e:
        logging.error(f"帧编码过程中出错: {e}")
        return None

def call_nuclio_detector(base64_image_string, frame_number):
    """将Base64编码的图像发送给Nuclio函数并返回检测结果。"""
    payload = json.dumps({"image": base64_image_string})
    headers = {'Content-Type': 'application/json'}

    try:
        start_time = time.time()
        # 发送POST请求
        response = requests.post(NUCLIO_FUNCTION_URL, headers=headers, data=payload, timeout=REQUEST_TIMEOUT)
        end_time = time.time()
        logging.info(f"帧 {frame_number}: Nuclio请求耗时 {end_time - start_time:.2f} 秒。")

        # 检查响应状态码
        if response.status_code == 200:
            try:
                detections = response.json()
                # 验证检测结果的基本结构
                if not isinstance(detections, list):
                     logging.error(f"帧 {frame_number}: Nuclio响应不是列表。收到类型: {type(detections)}")
                     return None
                valid_detections = []
                for det in detections:
                    if isinstance(det, dict) and 'label' in det and 'points' in det and 'confidence' in det:
                         if isinstance(det['points'], list) and len(det['points']) == 4:
                              valid_detections.append(det)
                         else:
                              logging.warning(f"帧 {frame_number}: 跳过无效'points'的检测结果: {det.get('points')}")
                    else:
                         logging.warning(f"帧 {frame_number}: 跳过缺少键或类型错误的检测结果: {det}")
                logging.info(f"帧 {frame_number}: 收到 {len(valid_detections)} 个有效检测结果。")
                return valid_detections
            except json.JSONDecodeError:
                logging.error(f"帧 {frame_number}: 解析Nuclio的JSON响应失败。状态码: {response.status_code}, 响应体(前200字符): {response.text[:200]}...")
                return None
            except Exception as e_val:
                 logging.error(f"帧 {frame_number}: 验证Nuclio响应结构时出错: {e_val}")
                 return None
        else:
            logging.error(f"帧 {frame_number}: Nuclio函数返回错误。状态码: {response.status_code}, 响应体(前200字符): {response.text[:200]}...")
            return None
    except requests.exceptions.Timeout:
        logging.error(f"帧 {frame_number}: 请求Nuclio函数超时 ({REQUEST_TIMEOUT}秒)。")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"帧 {frame_number}: 请求Nuclio函数失败: {e}")
        return None
    except Exception as e:
        logging.error(f"帧 {frame_number}: 调用Nuclio时发生意外错误: {e}")
        return None


# --- XML 生成 ---
def pretty_print_xml(elem):
    """返回包含声明且格式化（美化）的XML字符串。"""
    try:
        # 将ElementTree元素转换为utf-8字节字符串
        rough_string = ET.tostring(elem, 'utf-8')
        # 使用minidom解析字节字符串
        reparsed = minidom.parseString(rough_string)
        # 使用toprettyxml进行格式化，包含缩进和XML声明
        # 确保它返回utf-8编码的字节字符串，然后解码为python字符串
        xml_str = reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')
        return xml_str
    except Exception as e:
        logging.error(f"XML美化打印过程中出错: {e}")
        # 返回None，表示需要调用函数中的后备方案
        return None

def save_results_to_cvat_image_xml(all_results, xml_output_path, video_filename, frame_width, frame_height, total_processed_frames, original_total_frames):
    """将检测结果保存为 CVAT XML 1.1 for Images 格式。"""
    logging.info(f"正在为 {len(all_results)} 个处理过的帧构建CVAT图像XML输出...")

    # --- 构建XML结构 ---
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    # Meta元信息
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "N/A" # 占位符
    ET.SubElement(task, "name").text = video_filename # 使用视频名作为任务名
    # 注意: size在这里表示标注的图像数量 (即处理过的帧数)
    ET.SubElement(task, "size").text = str(total_processed_frames)
    ET.SubElement(task, "mode").text = "annotation" # 模式改为 annotation (图像模式)
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    current_time_utc = time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "+00:00" # 当前UTC时间
    ET.SubElement(task, "created").text = current_time_utc
    ET.SubElement(task, "updated").text = current_time_utc
    ET.SubElement(task, "start_frame").text = "0"
    # stop_frame对应最后一帧的索引(0-based)
    # 我们基于处理过的帧来计算，找到最大的帧号
    last_processed_frame_num = max(all_results.keys()) if all_results else 0
    ET.SubElement(task, "stop_frame").text = str(last_processed_frame_num - 1 if last_processed_frame_num > 0 else 0)

    ET.SubElement(task, "frame_filter").text = "" # 如果有跳帧，可以写在这里，但通常导入时不需要

    # 提取并添加标签信息
    labels = set()
    if all_results:
        for frame_dets in all_results.values():
            if frame_dets:
                for det in frame_dets:
                    labels.add(str(det.get('label', 'unknown')))

    labels_elem = ET.SubElement(task, "labels")
    if not labels: # 如果没有检测到任何标签，添加一个默认标签
        logging.warning("在检测结果中未找到标签，添加默认'unknown'标签。")
        labels.add('unknown')

    for label_name in sorted(list(labels)):
         label_elem = ET.SubElement(labels_elem, "label")
         ET.SubElement(label_elem, "name").text = label_name
         ET.SubElement(label_elem, "color").text = "" # CVAT会自动分配颜色
         ET.SubElement(label_elem, "type").text = "rectangle" # 假设都是矩形框
         ET.SubElement(label_elem, "attributes") # 这里不定义属性

    # 添加最小化的 segments 信息 (CVAT格式要求)
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(original_total_frames - 1) # 使用原始视频的总帧数
    ET.SubElement(segment, "url").text = "N/A" # 占位符

    ET.SubElement(task, "owner") # 空的 owner
    ET.SubElement(task, "assignee") # 空的 assignee
    ET.SubElement(task, "subset").text = "Default" # 默认子集

    # 原始尺寸信息 (需要)
    original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(frame_width)
    ET.SubElement(original_size, "height").text = str(frame_height)

    ET.SubElement(meta, "dumped").text = current_time_utc # 导出时间

    # 为每个处理过的帧添加 <image> 标注
    if all_results:
        for frame_number in sorted(all_results.keys()): # 按帧号排序
            detections = all_results[frame_number]
            if not detections: # 如果该帧没有检测结果，跳过（理论上不应发生，因为我们只存储有结果的帧）
                continue

            # 创建 <image> 元素
            image_elem = ET.SubElement(root, "image")
            # CVAT 使用 0-based 索引作为 id
            image_elem.set("id", str(frame_number - 1))
            # 生成一个规范的帧名 (可选，但推荐)
            image_elem.set("name", f"frame_{frame_number:06d}") # 格式化帧号，如 frame_000123
            image_elem.set("width", str(frame_width))
            image_elem.set("height", str(frame_height))

            # 在 <image> 元素内部添加 <box> 元素
            for det in detections:
                box_elem = ET.SubElement(image_elem, "box")
                box_elem.set("label", str(det.get('label', 'unknown')))

                points = det.get('points', [0, 0, 0, 0])
                # 坐标使用两位小数的浮点数格式
                box_elem.set("xtl", f"{float(points[0]):.2f}")
                box_elem.set("ytl", f"{float(points[1]):.2f}")
                box_elem.set("xbr", f"{float(points[2]):.2f}")
                box_elem.set("ybr", f"{float(points[3]):.2f}")

                # 对于图像格式，通常不需要 outside，但 occluded 可以保留
                box_elem.set("occluded", "0") # 0 表示未遮挡 (假设)
                # 在 CVAT for Images 格式中，不需要 keyframe 和 outside
                # box_elem.set("outside", "0") # 通常不需要为图像设置outside

                # 将置信度添加为属性
                attr_conf = ET.SubElement(box_elem, "attribute", name="confidence")
                try:
                    confidence_val = float(det.get('confidence', 0.0))
                except (ValueError, TypeError):
                    confidence_val = 0.0
                attr_conf.text = f"{confidence_val:.4f}"

    # --- 结束构建XML结构 ---


    # --- 写入 XML 文件 ---
    try:
        # 获取包含声明且格式化的完整XML字符串
        full_xml_string = pretty_print_xml(root)

        if full_xml_string:
            # 在写入前确保字符串以 <?xml 开头
            if not full_xml_string.strip().startswith("<?xml"):
                 logging.error("美化打印未能生成有效的XML开头。")
                 raise ValueError("美化打印失败。")

            with open(xml_output_path, "w", encoding="utf-8") as f:
                # 直接写入完整的字符串
                f.write(full_xml_string)
            logging.info(f"检测结果已保存至 CVAT 图像 XML: {xml_output_path}")
        else:
            # 如果 pretty_print_xml 返回 None，使用后备方案
            logging.warning("美化打印失败，回退到基础XML写入器。")
            tree = ET.ElementTree(root)
            # 如果 Python >= 3.9, 可以使用 ET.indent 添加基本缩进
            if hasattr(ET, 'indent'):
                 ET.indent(tree, space="  ", level=0)
            # 使用 ElementTree 写入，并请求 XML 声明
            tree.write(xml_output_path, encoding='utf-8', xml_declaration=True)
            logging.info(f"检测结果已保存至基础 CVAT XML (后备方案): {xml_output_path}")

    except Exception as e:
        logging.error(f"保存结果到 CVAT XML 文件失败: {e}")


# --- 主处理逻辑 ---
def main():
    logging.info(f"开始处理视频: {VIDEO_PATH}")
    logging.info(f"Nuclio 函数 URL: {NUCLIO_FUNCTION_URL}")
    logging.info(f"处理帧间隔: 每 {FRAME_SKIP} 帧")

    if not os.path.exists(VIDEO_PATH):
        logging.error(f"视频文件未找到: {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        logging.error(f"打开视频文件错误: {VIDEO_PATH}")
        return

    # 获取视频元数据
    original_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if original_total_frames <= 0:
        logging.error(f"视频文件似乎为空或元数据错误 (总帧数: {original_total_frames})。")
        cap.release()
        return
    logging.info(f"视频信息: 总帧数: {original_total_frames}, FPS: {fps:.2f}, 尺寸: {frame_width}x{frame_height}")

    frame_count = 0 # 已读取的帧计数 (1-based for logging)
    processed_frame_count = 0 # 实际处理的帧计数
    all_results = {} # 存储结果: {帧号 (1-based): [检测列表]}
    start_process_time = time.time() # 开始计时

    while True:
        # 读取一帧
        ret, frame = cap.read()

        # 检查是否成功读取
        if not ret:
            if frame_count < original_total_frames:
                logging.warning(f"无法读取帧 {frame_count + 1} (总帧数 {original_total_frames})，假定视频结束。")
            else:
                 logging.info("视频处理到达结尾。")
            break # 退出循环

        frame_count += 1 # 更新已读取帧计数

        # --- 跳帧逻辑 ---
        if FRAME_SKIP > 1 and frame_count % FRAME_SKIP != 0 :
            continue # 跳过当前帧

        # --- 处理当前帧 ---
        processed_frame_count += 1 # 更新已处理帧计数
        logging.info(f"正在处理帧 {frame_count}/{original_total_frames}...")

        # 编码帧
        b64_string = encode_frame_to_base64(frame)
        if not b64_string:
            logging.warning(f"因编码错误跳过帧 {frame_count}。")
            continue

        # 调用 Nuclio 检测器
        detections = call_nuclio_detector(b64_string, frame_count)

        # 存储检测结果 (仅当检测结果非空时存储)
        if detections:
            all_results[frame_count] = detections # 使用 1-based 帧号作为键

        # --- 进度估计 (可选) ---
        if processed_frame_count > 0 and processed_frame_count % 10 == 0: # 每处理10帧更新一次进度
            try:
                elapsed_time = time.time() - start_process_time
                # 估计总共需要处理的帧数
                estimated_total_to_process = (original_total_frames // FRAME_SKIP) if FRAME_SKIP > 1 else original_total_frames
                if estimated_total_to_process > 0:
                    fraction_done = processed_frame_count / estimated_total_to_process
                    # 避免除零错误和进度超过100%的情况
                    if fraction_done > 0 and fraction_done <= 1:
                        total_estimated_time = elapsed_time / fraction_done
                        estimated_remaining_time = max(0, total_estimated_time - elapsed_time) # 确保不为负
                        logging.info(
                            f"进度: 帧 {frame_count}/{original_total_frames}。已处理 {processed_frame_count} 帧。预计剩余时间: {timedelta(seconds=int(estimated_remaining_time))}")
            except ZeroDivisionError:
                logging.warning("无法估计剩余时间 (除零错误)。")
            except Exception as e_est:
                logging.warning(f"无法估计剩余时间: {e_est}")


    # --- 清理与保存 ---
    cap.release() # 释放视频捕获对象
    logging.info("视频捕获已释放。")

    # 确定输出XML文件名
    video_basename = os.path.basename(VIDEO_PATH)
    video_name_no_ext, _ = os.path.splitext(video_basename)
    # 文件名表明是CVAT图像格式
    xml_output_filename = f"{video_name_no_ext}_cvat_images.xml"
    xml_output_path = os.path.join(OUTPUT_DIR, xml_output_filename)

    # 保存为 CVAT 图像 XML
    if all_results:
         # 传递处理过的帧数给size字段
         save_results_to_cvat_image_xml(
             all_results,
             xml_output_path,
             video_basename,
             frame_width,
             frame_height,
             processed_frame_count, # 传递处理过的帧数
             original_total_frames # 传递原始总帧数
         )
    else:
         logging.warning("没有记录到任何检测结果，将不会创建CVAT XML文件。")

    # --- 结束处理 ---
    end_process_time = time.time()
    total_time = max(0, end_process_time - start_process_time) # 确保总时间非负
    logging.info(f"视频处理完成。总耗时: {timedelta(seconds=int(total_time))}")
    logging.info(f"总共读取帧数: {frame_count}。实际处理帧数: {processed_frame_count}")


# --- 程序入口 ---
if __name__ == "__main__":
    main()