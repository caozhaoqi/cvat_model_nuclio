# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 11:48
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     model_http_keypoint_pose.py
date:     2025/4/9.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/4/10
Author:   ZhaoQi Cao(czq) - Modified for Pose Testing on Video
Version:  V 1.1 (视频姿态估计测试脚本)
File:     test_nuclio_pose_video.py
Describe: 用于测试部署在Nuclio上的YOLOv8姿态估计函数 (处理视频输入)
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

# --- 配置区 ---
# ！！！修改这里为你部署的姿态估计函数的URL！！！
DEFAULT_NUCLIO_POSE_URL = "http://192.168.10.158:32775" # <<--- 假设姿态估计部署在此端口，请确认！
DEFAULT_VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/1.mp4" # 默认输入视频路径
DEFAULT_OUTPUT_VIDEO_PATH = "./pose_result_video.mp4" # 默认输出视频路径
DEFAULT_FRAME_SKIP = 5  # 默认处理每 N 帧 (1 = 处理所有)
REQUEST_TIMEOUT = 60  # 等待Nuclio响应的超时时间（秒）

# 创建日志目录（如果不存在）
os.makedirs('./logs/', exist_ok=True)
LOG_FILE = "./logs/video_pose_testing.log"

# --- 设置日志记录 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler() # 同时输出到控制台
    ]
)

# --- COCO 关键点连接对 和 颜色 (与之前脚本相同) ---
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

# --- 辅助函数 (encode_image_to_base64, call_nuclio_pose_estimator, draw_pose_results) ---
# (这些函数与之前的 test_nuclio_pose.py 脚本中的版本相同，直接复用)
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
                    return results
                else:
                    logging.error(f"帧 {frame_number}: Nuclio 响应不是预期的列表格式。收到: {type(results)}")
                    return None
            except json.JSONDecodeError:
                logging.error(f"帧 {frame_number}: 解析 Nuclio 的 JSON 响应失败。状态码: {response.status_code}, 响应体: {response.text[:200]}...")
                return None
        else:
            logging.error(f"帧 {frame_number}: Nuclio 函数返回错误。状态码: {response.status_code}, 响应体: {response.text[:200]}...")
            return None
    except requests.exceptions.Timeout:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 函数超时 ({REQUEST_TIMEOUT} 秒)。")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"帧 {frame_number}: 请求 Nuclio 函数失败: {e}")
        return None
    except Exception as e:
        logging.error(f"帧 {frame_number}: 调用 Nuclio 时发生意外错误: {e}")
        return None


def draw_pose_results(image, results, keypoint_conf_threshold=0.5, box_conf_threshold=0.5):
    """在图像上绘制边界框和关键点骨架。"""
    if results is None:
        # 如果没有结果，直接返回原图
        return image

    image_draw = image.copy() # 创建副本以绘制
    h, w, _ = image_draw.shape

    for instance in results:
        # --- 绘制边界框 ---
        box_conf = instance.get('confidence', 0.0)
        if box_conf >= box_conf_threshold:
            box = instance.get('box')
            if box and len(box) == 4:
                xmin, ymin, xmax, ymax = map(int, box)
                # 确保坐标在图像范围内
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(w - 1, xmax)
                ymax = min(h - 1, ymax)
                cv2.rectangle(image_draw, (xmin, ymin), (xmax, ymax), BOX_COLOR, 2)
                # 添加标签和置信度
                label = f"{instance.get('class_name', 'N/A')}: {box_conf:.2f}"
                (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(image_draw, (xmin, ymin - label_height - baseline), (xmin + label_width, ymin), BOX_COLOR, -1)
                cv2.putText(image_draw, label, (xmin, ymin - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # --- 绘制关键点和骨架 ---
        keypoints = instance.get('keypoints') # [[x, y, conf], ...]
        if keypoints:
            valid_points = {} # 存储有效关键点的索引和坐标
            # 绘制关键点
            for idx, kpt in enumerate(keypoints):
                if len(kpt) == 3:
                    x, y, conf = kpt
                    if conf >= keypoint_conf_threshold:
                        # 将坐标转换为整数
                        px, py = int(x), int(y)
                        # 检查坐标是否在图像内
                        if 0 <= px < w and 0 <= py < h:
                            cv2.circle(image_draw, (px, py), 3, KEYPOINT_COLOR, -1) # 绘制实心圆
                            valid_points[idx] = (px, py) # 记录有效点

            # 绘制骨架连接线
            for i, (idx1, idx2) in enumerate(SKELETON_CONNECTIONS):
                # 检查两个连接点是否都有效且置信度足够
                if idx1 in valid_points and idx2 in valid_points:
                    point1 = valid_points[idx1]
                    point2 = valid_points[idx2]
                    color = SKELETON_COLORS[i % len(SKELETON_COLORS)] # 循环使用颜色
                    cv2.line(image_draw, point1, point2, color, 2)

    return image_draw


# --- 主执行逻辑 ---
def main(video_path, nuclio_url, output_path, frame_skip):
    """主函数，执行视频处理测试流程。"""
    logging.info(f"开始处理视频: {video_path}")
    logging.info(f"Nuclio 姿态估计 URL: {nuclio_url}")
    logging.info(f"处理帧间隔: 每 {frame_skip} 帧")
    logging.info(f"输出视频路径: {output_path}")

    # 1. 检查输入视频文件是否存在
    if not os.path.exists(video_path):
        logging.error(f"输入视频文件未找到: {video_path}")
        return

    # 2. 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error(f"无法打开视频文件: {video_path}")
        return

    # 3. 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
         logging.warning("无法获取视频总帧数，进度估计可能不准确。")
         # 尝试读取第一帧来获取尺寸信息，如果前面失败了
         if frame_width == 0 or frame_height == 0:
             ret, frame = cap.read()
             if ret:
                 frame_height, frame_width, _ = frame.shape
                 cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # 重置到第一帧
             else:
                 logging.error("无法读取视频帧，也无法获取帧尺寸。")
                 cap.release()
                 return

    logging.info(f"视频信息 - 尺寸: {frame_width}x{frame_height}, FPS: {fps:.2f}, 总帧数: {total_frames if total_frames > 0 else '未知'}")

    # 4. 设置视频写入器
    # 定义编码器并创建 VideoWriter 对象
    # 对于 .mp4 文件，常用 'mp4v' 或 'avc1'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
         logging.error(f"无法创建视频写入器对象，请检查路径和编码器: {output_path}")
         cap.release()
         return

    # 5. 初始化计数器和计时器
    frame_count = 0             # 已读取的帧计数 (1-based)
    processed_frame_count = 0   # 实际处理的帧计数
    start_process_time = time.time() # 开始计时

    # 6. 逐帧处理视频
    while True:
        # 读取一帧
        ret, frame = cap.read()

        # 如果读取失败 (视频结束或错误)
        if not ret:
            logging.info("视频处理到达结尾或读取错误。")
            break

        frame_count += 1

        # --- 跳帧逻辑 ---
        if frame_skip > 1 and frame_count % frame_skip != 0:
            # 对于跳过的帧，仍然需要写入输出视频以保持时长一致
            # 如果不想写入跳过的帧，可以注释掉下面这行，但输出视频会变短
            # 或者，如果性能足够，可以不跳帧 (frame_skip=1)
            # 为了保持输出视频完整，我们写入原始帧
            out.write(frame)
            continue # 跳到下一帧

        # --- 处理当前帧 ---
        processed_frame_count += 1
        logging.info(f"正在处理帧 {frame_count}{f'/{total_frames}' if total_frames > 0 else ''}...")

        # 编码帧
        b64_string = encode_frame_to_base64(frame)
        if not b64_string:
            logging.warning(f"因编码错误跳过帧 {frame_count} 的处理。")
            # 写入原始帧到输出视频
            out.write(frame)
            continue

        # 调用 Nuclio 姿态估计函数
        results = call_nuclio_pose_estimator(b64_string, nuclio_url, frame_count)

        # 绘制结果 (如果成功检测到)
        if results is not None: # 即使 results 是空列表 [], 也绘制（意味着清空上一帧的绘制）
            result_image = draw_pose_results(frame, results) # 在当前原始帧上绘制
        else:
            logging.warning(f"帧 {frame_count}: 未收到有效结果，写入原始帧。")
            result_image = frame # 如果调用失败，使用原始帧

        # 写入处理后的帧到输出视频
        out.write(result_image)

        # --- 进度估计 (可选) ---
        if total_frames > 0 and processed_frame_count > 0 and processed_frame_count % 10 == 0:
            try:
                elapsed_time = time.time() - start_process_time
                estimated_total_to_process = (total_frames // frame_skip) if frame_skip > 1 else total_frames
                if estimated_total_to_process > 0:
                    fraction_done = processed_frame_count / estimated_total_to_process
                    if fraction_done > 0 and fraction_done <= 1:
                        total_estimated_time = elapsed_time / fraction_done
                        estimated_remaining_time = max(0, total_estimated_time - elapsed_time)
                        logging.info(
                            f"进度: 帧 {frame_count}/{total_frames}。已处理 {processed_frame_count} 帧。预计剩余时间: {timedelta(seconds=int(estimated_remaining_time))}")
            except Exception as e_est:
                logging.warning(f"无法估计剩余时间: {e_est}")


    # --- 清理与结束 ---
    cap.release() # 释放视频读取对象
    out.release() # 释放视频写入对象
    cv2.destroyAllWindows() # 关闭所有可能打开的 OpenCV 窗口 (虽然这个脚本默认不显示)

    end_process_time = time.time()
    total_time = max(0, end_process_time - start_process_time)
    logging.info("-" * 30)
    logging.info(f"视频处理完成。")
    logging.info(f"总耗时: {timedelta(seconds=int(total_time))}")
    logging.info(f"总共读取帧数: {frame_count}。")
    logging.info(f"实际处理帧数: {processed_frame_count}。")
    logging.info(f"结果视频已保存至: {output_path}")
    logging.info("-" * 30)


# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理视频并通过 Nuclio 进行 YOLOv8 姿态估计")
    parser.add_argument(
        "-v", "--video",
        type=str,
        default=DEFAULT_VIDEO_PATH,
        help=f"输入视频文件的路径 (默认: {DEFAULT_VIDEO_PATH})"
    )
    parser.add_argument(
        "-u", "--url",
        type=str,
        default=DEFAULT_NUCLIO_POSE_URL,
        help=f"Nuclio 姿态估计函数的 URL (默认: {DEFAULT_NUCLIO_POSE_URL})"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=DEFAULT_OUTPUT_VIDEO_PATH,
        help=f"保存结果视频的路径 (默认: {DEFAULT_OUTPUT_VIDEO_PATH})"
    )
    parser.add_argument(
        "-fs", "--frame-skip",
        type=int,
        default=DEFAULT_FRAME_SKIP,
        help=f"处理每 N 帧 (1=处理所有) (默认: {DEFAULT_FRAME_SKIP})"
    )

    args = parser.parse_args()

    # 确保 frame_skip >= 1
    frame_skip_value = max(1, args.frame_skip)

    main(args.video, args.url, args.output, frame_skip_value)