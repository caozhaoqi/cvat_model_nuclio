#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/10 14:16
# @Author  : CUI liuliu
# @File    : YOLO1.1_view0.2.py

import os
import cv2
import logging
import glob
from datetime import datetime

# 全局配置
BASE_DATASET_DIR = r"F:\cml_人物001"  # 数据集根目录
LOG_FILE = "batch_visualization.log"  # 日志文件路径

# 类别颜色配置（BGR格式）
COLOR_MAPPING = {
    "person": (0, 255, 0),  # 绿色
    "animal": (255, 0, 0),  # 蓝色
    "food": (0, 255, 255),  # 黄色
    "Transportation": (0, 0, 255),  # 红色
    # "plant":(128, 0, 128),# 紫色
    "人脸": (203, 192, 255), #粉色
    "视频内容描述": (),
    "障碍物": (),
    "交通工具": (128, 0, 128)
}
DEFAULT_COLOR = (0, 0, 255)  # 默认红色
BORDER_THICKNESS = 3  # 边框厚度


def setup_logger():
    """配置全局日志记录器"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 文件日志处理器
    file_handler = logging.FileHandler(LOG_FILE)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    # 控制台日志处理器
    console_handler = logging.StreamHandler()
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def get_class_colors(classes):
    """生成类别颜色映射"""
    return [next((v for k, v in COLOR_MAPPING.items() if k.lower() in cls.lower()), DEFAULT_COLOR) for cls in classes]


def process_single_folder(subdir_path, logger):
    """处理单个子文件夹"""
    # 构建路径
    annotations_dir = os.path.join(subdir_path, "obj_train_data")
    names_file = os.path.join(subdir_path, "obj.names")
    output_video = os.path.join(subdir_path, "output.mp4")

    # 验证必要文件
    if not os.path.isdir(annotations_dir):
        raise FileNotFoundError(f"Missing annotations directory: {annotations_dir}")
    if not os.path.isfile(names_file):
        raise FileNotFoundError(f"Missing names file: {names_file}")

    # 查找视频文件
    video_files = glob.glob(os.path.join(subdir_path, "*.mp4"))
    if not video_files:
        raise FileNotFoundError("No MP4 video found in directory")
    input_video = video_files[0]
    if len(video_files) > 1:
        logger.warning(f"Multiple videos found, using: {os.path.basename(input_video)}")

    logger.info(f"\n{'=' * 40}")
    logger.info(f"Processing: {subdir_path}")
    logger.info(f"Input video: {input_video}")
    start_time = datetime.now()

    try:
        # 读取类别名称
        with open(names_file, 'r', encoding='utf-8', errors='ignore') as f:
            classes = [line.strip() for line in f.readlines()]
        colors = get_class_colors(classes)
        logger.info(f"Loaded {len(classes)} classes")

        # 视频处理
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise IOError("Failed to open video file")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video info: {width}x{height} @ {fps}fps, Total frames: {total_frames}")

        # 初始化视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # 检测起始帧偏移
        start_frame_offset = 0
        test_path = os.path.join(annotations_dir, f"frame_{0:06d}.txt")
        if not os.path.exists(test_path):
            test_path = os.path.join(annotations_dir, f"frame_{1:06d}.txt")
            if os.path.exists(test_path):
                start_frame_offset = 1
                logger.info(f"Detected frame numbering starts from {start_frame_offset}")

        current_frame_idx = 0
        processed_boxes = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 处理标注
            frame_number = current_frame_idx + start_frame_offset
            txt_path = os.path.join(annotations_dir, f"frame_{frame_number:06d}.txt")

            if os.path.exists(txt_path):
                with open(txt_path, 'r') as f:
                    lines = f.readlines()

                for line in lines:
                    data = line.strip().split()
                    if len(data) != 5:
                        continue

                    try:
                        class_id, x_center, y_center, w, h = map(float, data)
                        class_id = int(class_id)
                    except ValueError as e:
                        logger.warning(f"Invalid data in frame {frame_number}: {e}")
                        continue

                    # 边界框计算
                    x_center *= width
                    y_center *= height
                    w *= width
                    h *= height
                    x1 = int(x_center - w / 2)
                    y1 = int(y_center - h / 2)
                    x2 = int(x_center + w / 2)
                    y2 = int(y_center + h / 2)

                    # 绘制边界框
                    if 0 <= class_id < len(classes):
                        color = colors[class_id]
                        label = classes[class_id]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)

                        # 绘制标签
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                        cv2.putText(frame, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        processed_boxes += 1

            # 写入帧
            out.write(frame)
            current_frame_idx += 1

            # 进度显示
            if current_frame_idx % 100 == 0:
                logger.info(f"Processed {current_frame_idx}/{total_frames} frames "
                            f"({current_frame_idx / total_frames:.1%})")

    except Exception as e:
        raise  # 异常传递给外层处理
    finally:
        # 确保资源释放
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        if 'out' in locals() and out.isOpened():
            out.release()
        cv2.destroyAllWindows()

        duration = datetime.now() - start_time
        logger.info(f"Processed {current_frame_idx} frames with {processed_boxes} boxes")
        logger.info(f"Processing time: {duration}")


def main():
    logger = setup_logger()
    logger.info("Starting batch processing...")
    total_start = datetime.now()

    # 遍历数据集目录
    processed = 0
    errors = 0
    for subdir in os.listdir(BASE_DATASET_DIR):
        subdir_path = os.path.join(BASE_DATASET_DIR, subdir)
        if not os.path.isdir(subdir_path):
            continue

        try:
            process_single_folder(subdir_path, logger)
            processed += 1
        except Exception as e:
            errors += 1
            logger.error(f"Error processing {subdir}: {str(e)}", exc_info=True)
            # 清理可能残留的未关闭文件
            cv2.destroyAllWindows()

    total_duration = datetime.now() - total_start
    logger.info(f"\n{'=' * 40}")
    logger.info(f"Batch processing completed")
    logger.info(f"Total processed folders: {processed}")
    logger.info(f"Total errors: {errors}")
    logger.info(f"Total time: {total_duration}")


if __name__ == "__main__":
    main()
