#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/10 9:35
# @Author  : CUI liuliu
# @File    : YOLO1.1_view.py

import cv2
import os
import logging
from datetime import datetime
import chardet
import cv2
import numpy as np
from PIL import ImageFont, ImageDraw, Image  # 添加Pillow依赖


# -------------------- 配置区域 --------------------
INPUT_VIDEO_PATH = r"Z:\标注\标注结果\目标检测标注结果\训练数据集\ljn_交通01 (1)\3858822_001.mp4"  # 原始视频路径
ANNOTATIONS_DIR = r"Z:\标注\标注结果\目标检测标注结果\训练数据集\ljn_交通01 (1)\obj_train_data"  # YOLO标注文件夹路径
OUTPUT_VIDEO_PATH = r"Z:\标注\标注结果\目标检测标注结果\训练数据集\ljn_交通01 (1)\output.mp4"  # 输出视频路径
NAMES_FILE = r"Z:\标注\标注结果\目标检测标注结果\训练数据集\ljn_交通01 (1)\obj.names"# 类别名称文件
LOG_FILE = "visualization.log"  # 日志文件路径

# 类别颜色配置（BGR格式）
COLOR_MAPPING = {
    "person": (0, 255, 0),  # 绿色
    "animal": (255, 0, 0),  # 蓝色
    "dog": (255, 0, 0),  # 蓝色
    "apple": (0, 255, 255),  # 黄色
    "pizza": (0, 255, 255),  # 黄色
    "人脸":(0, 255, 0),
    "视频内容描述":(),
    "障碍物":(),
    "交通工具":(128, 0, 128)

}
DEFAULT_COLOR = (0, 0, 255)  # 默认红色
BORDER_THICKNESS = 3  # 边框厚度


# ------------------------------------------------

def setup_logger():
    """配置日志记录器"""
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
    colors = []
    for cls in classes:
        # 查找匹配的颜色（不区分大小写）
        color = next((v for k, v in COLOR_MAPPING.items()
                      if k.lower() in cls.lower()), DEFAULT_COLOR)
        colors.append(color)
    return colors


def main():
    logger = setup_logger()
    logger.info("Starting video visualization...")
    start_time = datetime.now()

    try:
        # 读取类别名称
        with open(NAMES_FILE, 'r', encoding='utf-8', errors='ignore') as f:
            classes = [line.strip() for line in f.readlines()]
        colors = get_class_colors(classes)
        logger.info(f"Loaded {len(classes)} classes from {NAMES_FILE}")

        # 打开视频文件
        cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
        if not cap.isOpened():
            logger.error("Error opening video file")
            return

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video info: {width}x{height} @ {fps}fps, Total frames: {total_frames}")

        # 设置视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

        # 检测起始帧偏移
        start_frame_offset = 0
        test_path = os.path.join(ANNOTATIONS_DIR, f"frame_{0:06d}.txt")
        if not os.path.exists(test_path):
            test_path = os.path.join(ANNOTATIONS_DIR, f"frame_{1:06d}.txt")
            if os.path.exists(test_path):
                start_frame_offset = 1
                logger.info(f"Detected frame numbering starts from {start_frame_offset}")

        current_frame_idx = 0
        processed_boxes = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 生成标注文件路径
            frame_number = current_frame_idx + start_frame_offset
            txt_filename = f"frame_{frame_number:06d}.txt"
            txt_path = os.path.join(ANNOTATIONS_DIR, txt_filename)

            if os.path.exists(txt_path):
                # with open(txt_path, 'r') as f:
                #     lines = chardet.detect(f.readlines())
                #     print(f"Detected encoding: {lines['encoding']}")
                with open(txt_path, 'r') as f:
                    lines = f.readlines()

                for line in lines:
                    data = line.strip().split()
                    if len(data) != 5:
                        continue

                    try:
                        class_id = int(data[0])
                        x_center = float(data[1]) * width
                        y_center = float(data[2]) * height
                        w = float(data[3]) * width
                        h = float(data[4]) * height
                    except ValueError as e:
                        logger.warning(f"Invalid data in {txt_filename}: {e}")
                        continue

                    if class_id < 0 or class_id >= len(classes):
                        logger.warning(f"Invalid class ID {class_id} in {txt_filename}")
                        continue

                    # 计算边界框坐标
                    x1 = int(x_center - w / 2)
                    y1 = int(y_center - h / 2)
                    x2 = int(x_center + w / 2)
                    y2 = int(y_center + h / 2)

                    # 获取颜色和类别
                    color = colors[class_id]
                    label = classes[class_id]

                    # 绘制边界框
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)

                    # 添加类别标签
                    (text_width, text_height), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)

                    # 标签背景
                    cv2.rectangle(frame, (x1, y1 - text_height - 10),
                                  (x1 + text_width, y1), color, -1)
                    # 标签文字
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    processed_boxes += 1

            # 写入处理后的帧
            out.write(frame)
            current_frame_idx += 1

            # 显示进度
            if current_frame_idx % 100 == 0:
                logger.info(f"Processed {current_frame_idx}/{total_frames} frames "
                            f"({current_frame_idx / total_frames:.1%})")

    except Exception as e:
        logger.error(f"Error occurred: {str(e)}", exc_info=True)
    finally:
        # 释放资源
        if 'cap' in locals():
            cap.release()
        if 'out' in locals():
            out.release()
        cv2.destroyAllWindows()

        duration = datetime.now() - start_time
        logger.info(f"Visualization completed in {duration}")
        logger.info(f"Total processed boxes: {processed_boxes}")
        logger.info(f"Output saved to: {os.path.abspath(OUTPUT_VIDEO_PATH)}")


if __name__ == "__main__":
    main()