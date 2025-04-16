#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/15 13:49
# @Author  : CUI liuliu
# @File    : Ultra YOLO Pose 1.0 view plus.py

import cv2
import os
import yaml
import numpy as np
from tqdm import tqdm
import logging

# -------------------- 日志配置 --------------------
log_format = '%(asctime)s - %(levelname)s - %(message)s'
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.FileHandler('batch_pose_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# -------------------- 配置参数 --------------------
# 批量处理的根目录
INPUT_ROOT_DIR = r"Z:\标注\标注结果\关键点检测标注结果\00"

VIS_CONFIG = {
    'keypoint_radius': 5,  # 关节点绘制半径
    'skeleton_thickness': 2,  # 骨骼连接线粗细
    'bbox_thickness': 2,  # 边界框线粗细
    'keypoint_color': (0, 255, 0),  # 关节点颜色（BGR）
    'skeleton_color': (0, 165, 255),  # 骨骼连接颜色
    'bbox_color': (255, 0, 0),  # 边界框颜色
    'text_color': (255, 255, 255),  # 文本颜色
    'font_scale': 0.7,  # 字体大小
    'kpt_visibility_threshold': 0.5  # 关键点可见性阈值
}

# COCO格式关键点连接关系（17关键点）
SKELETON = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13),
    (6, 12), (7, 13), (6, 7), (6, 8), (7, 9),
    (8, 10), (9, 11), (2, 3), (1, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (5, 7)
]


# -------------------- 核心函数 --------------------
def load_dataset_config(yaml_path):
    """加载并兼容不同格式的YAML配置"""
    try:
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        # 处理names字段
        names = data.get('names', [])
        if isinstance(names, dict):
            names = list(names.values())

        # 自动推断类别数量
        nc = data.get('nc', len(names))

        # 处理kpt_shape格式
        kpt_shape = data.get('kpt_shape', [17, 3])
        if isinstance(kpt_shape, list) and len(kpt_shape) == 2:
            pass
        else:
            raise ValueError("Invalid kpt_shape format")

        return {
            'names': names,
            'nc': nc,
            'kpt_shape': kpt_shape
        }
    except Exception as e:
        logger.error(f"加载YAML配置失败: {str(e)}")
        return None


def parse_pose_label(label_path, img_width, img_height, kpt_shape):
    """解析姿态标注文件"""
    try:
        with open(label_path) as f:
            lines = f.readlines()

        annotations = []
        for line in lines:
            parts = list(map(float, line.strip().split()))
            if len(parts) < 5 + 3 * kpt_shape[0]:
                continue

            class_id = int(parts[0])
            x_center = parts[1] * img_width
            y_center = parts[2] * img_height
            width = parts[3] * img_width
            height = parts[4] * img_height

            keypoints = []
            for i in range(kpt_shape[0]):
                idx = 5 + i * 3
                x = parts[idx] * img_width
                y = parts[idx + 1] * img_height
                visibility = parts[idx + 2]
                keypoints.append((x, y, visibility))

            annotations.append({
                'class_id': class_id,
                'bbox': [x_center, y_center, width, height],
                'keypoints': keypoints
            })
        return annotations
    except Exception as e:
        logger.error(f"解析标注文件失败: {str(e)}")
        return []


def draw_single_pose(frame, annotation, config, dataset_config):
    """绘制单个人的姿态"""
    # 绘制边界框
    x_center, y_center, w, h = annotation['bbox']
    x1 = int(x_center - w / 2)
    y1 = int(y_center - h / 2)
    x2 = int(x_center + w / 2)
    y2 = int(y_center + h / 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2),
                  config['bbox_color'], config['bbox_thickness'])

    # 绘制关键点
    for kpt in annotation['keypoints']:
        x, y, vis = kpt
        if vis >= config['kpt_visibility_threshold']:
            cv2.circle(frame, (int(x), int(y)),
                       config['keypoint_radius'],
                       config['keypoint_color'], -1)

    # 绘制骨骼连接
    for (start, end) in SKELETON:
        if start > len(annotation['keypoints']) or end > len(annotation['keypoints']):
            continue
        kpt1 = annotation['keypoints'][start - 1]
        kpt2 = annotation['keypoints'][end - 1]

        if kpt1[2] >= config['kpt_visibility_threshold'] and \
                kpt2[2] >= config['kpt_visibility_threshold']:
            cv2.line(frame,
                     (int(kpt1[0]), int(kpt1[1])),
                     (int(kpt2[0]), int(kpt2[1])),
                     config['skeleton_color'],
                     config['skeleton_thickness'])

    # 添加类别标签
    class_id = annotation['class_id']
    # 添加错误处理以避免索引错误
    if 0 <= class_id < len(dataset_config['names']):
        label = f"{dataset_config['names'][class_id]}"
    else:
        label = f"类别{class_id}"  # 回退标签

    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, config['font_scale'],
                config['text_color'], 2)

    return frame


def process_video(input_video, output_video, labels_dir, dataset_config):
    """处理单个视频文件"""
    try:
        # 初始化视频读写器
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            logger.error(f"无法打开输入视频: {input_video}")
            return False

        # 获取视频参数
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 初始化视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # 处理进度条
        pbar = tqdm(total=total_frames, desc=f"处理视频 {os.path.basename(input_video)}")

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 生成对应标注文件路径
            label_path = os.path.join(labels_dir, f"frame_{frame_idx:06d}.txt")

            if os.path.exists(label_path):
                annotations = parse_pose_label(label_path, width, height, dataset_config['kpt_shape'])

                # 绘制每个检测目标
                for ann in annotations:
                    frame = draw_single_pose(frame, ann, VIS_CONFIG, dataset_config)

            # 写入输出视频
            out.write(frame)
            frame_idx += 1
            pbar.update(1)

        # 释放资源
        cap.release()
        out.release()
        pbar.close()
        logger.info(f"视频处理完成: {output_video}")
        return True

    except Exception as e:
        logger.error(f"处理视频时出错: {str(e)}")
        return False


def process_subfolder(subfolder):
    """处理单个子文件夹"""
    logger.info(f"开始处理子文件夹: {subfolder}")

    # 查找视频文件
    video_files = [f for f in os.listdir(subfolder)
                   if f.lower().endswith(('.mp4', '.avi', '.mov'))]

    if not video_files:
        logger.warning(f"子文件夹 {subfolder} 中没有找到视频文件")
        return False

    # 查找或确认配置文件
    yaml_path = os.path.join(subfolder, 'data.yaml')
    if not os.path.exists(yaml_path):
        logger.warning(f"子文件夹 {subfolder} 中没有找到data.yaml文件")
        return False

    # 查找或确认标注目录
    labels_dir = os.path.join(subfolder, 'labels', 'Train')
    if not os.path.exists(labels_dir):
        logger.warning(f"子文件夹 {subfolder} 中没有找到labels/Train目录")
        return False

    # 加载数据集配置
    dataset_config = load_dataset_config(yaml_path)
    if not dataset_config:
        logger.error(f"无法加载数据集配置: {yaml_path}")
        return False

    logger.info(f"成功加载配置: {dataset_config}")

    # 处理每个视频文件
    success_count = 0
    for video_file in video_files:
        input_video = os.path.join(subfolder, video_file)
        output_video = os.path.join(subfolder, f"output_{video_file}")

        logger.info(f"处理视频: {video_file}")
        success = process_video(input_video, output_video, labels_dir, dataset_config)
        if success:
            success_count += 1

    logger.info(f"子文件夹 {subfolder} 处理完成，成功处理 {success_count}/{len(video_files)} 个视频")
    return success_count > 0


def batch_process(root_dir):
    """批量处理主函数"""
    if not os.path.exists(root_dir):
        logger.error(f"根目录不存在: {root_dir}")
        return

    # 获取所有子文件夹
    subfolders = [os.path.join(root_dir, d) for d in os.listdir(root_dir)
                  if os.path.isdir(os.path.join(root_dir, d))]

    if not subfolders:
        logger.warning(f"根目录 {root_dir} 中没有找到子文件夹")
        return

    logger.info(f"找到 {len(subfolders)} 个子文件夹")

    # 处理每个子文件夹
    success_count = 0
    for i, subfolder in enumerate(subfolders, 1):
        logger.info(f"正在处理第 {i}/{len(subfolders)} 个子文件夹: {os.path.basename(subfolder)}")
        success = process_subfolder(subfolder)
        if success:
            success_count += 1
        logger.info("-" * 60)

    logger.info(f"批量处理完成，成功处理 {success_count}/{len(subfolders)} 个子文件夹")


# -------------------- 主流程 --------------------
if __name__ == "__main__":
    logger.info("开始批量处理关键点检测视频标注结果")
    batch_process(INPUT_ROOT_DIR)
    logger.info("处理完成")