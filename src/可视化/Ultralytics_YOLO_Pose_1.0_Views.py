#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/15 13:49
# @Author  : CUI liuliu
# @File    : Ultralytics YOLO Pose 1.0 Views.py

import cv2
import os
import yaml
import numpy as np
from tqdm import tqdm

# -------------------- 配置参数 --------------------
INPUT_VIDEO = r"Z:\标注\标注结果\关键点检测标注结果\ykk_keypoint\6. KOLOSOV Margarita (GER) - 2022 Rhythmic Worlds, Sofia (BUL) - Qualifications Hoop_no_head_tail_no_head_tail_002.mp4"  # 原始视频路径
OUTPUT_VIDEO = r"Z:\标注\标注结果\关键点检测标注结果\ykk_keypoint\output_pose.mp4"  # 输出视频路径
LABELS_DIR = r"Z:\标注\标注结果\关键点检测标注结果\ykk_keypoint\labels\Train"  # 标注文件目录
DATA_YAML = r"Z:\标注\标注结果\关键点检测标注结果\ykk_keypoint\data.yaml"  # 数据集配置文件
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


def parse_pose_label(label_path, img_width, img_height, kpt_shape):
    """解析姿态标注文件"""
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


def draw_single_pose(frame, annotation, config):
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
    label = f"{dataset_config['names'][annotation['class_id']]}"
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, config['font_scale'],
                config['text_color'], 2)

    return frame


# -------------------- 主流程 --------------------
if __name__ == "__main__":
    # 加载数据集配置
    dataset_config = load_dataset_config(DATA_YAML)
    print(f"Loaded dataset config: {dataset_config}")

    # 初始化视频读写器
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise ValueError("无法打开输入视频")

    # 获取视频参数
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # 处理进度条
    pbar = tqdm(total=total_frames, desc="Processing video")

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 生成对应标注文件路径
        label_path = os.path.join(LABELS_DIR, f"frame_{frame_idx:06d}.txt")

        if os.path.exists(label_path):
            print(f"当前帧使用的关键点形状: {dataset_config['kpt_shape']}")
            annotations = parse_pose_label(label_path, width, height, dataset_config['kpt_shape'])

            # 绘制每个检测目标
            for ann in annotations:
                frame = draw_single_pose(frame, ann, VIS_CONFIG)

        # 写入输出视频
        out.write(frame)
        frame_idx += 1
        pbar.update(1)

    # 释放资源
    cap.release()
    out.release()
    pbar.close()
    print(f"\n处理完成，结果保存至：{OUTPUT_VIDEO}")
