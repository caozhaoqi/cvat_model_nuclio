#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/14 18:14
# @Author  : CUI liuliu
# @File    : CVAT_image.py

import cv2
import xml.etree.ElementTree as ET
from tqdm import tqdm


def parse_cvat_xml(xml_path):
    """
    解析CVAT标注XML文件
    返回包含每帧标注信息的字典
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = {}

    # 遍历所有图片标注
    for image in root.findall('image'):
        frame_info = {
            'name': image.get('name'),
            'width': int(image.get('width')),
            'height': int(image.get('height')),
            'boxes': []
        }

        # 提取所有边界框标注
        for box in image.findall('box'):
            label = box.get('label')
            xtl = float(box.get('xtl'))
            ytl = float(box.get('ytl'))
            xbr = float(box.get('xbr'))
            ybr = float(box.get('ybr'))

            frame_info['boxes'].append({
                'label': label,
                'points': [(xtl, ytl), (xbr, ybr)]
            })

        annotations[image.get('id')] = frame_info

    return annotations


def draw_annotations(frame, annotations, frame_id):
    """
    在帧上绘制标注信息
    """
    if str(frame_id) not in annotations:
        return frame

    frame_info = annotations[str(frame_id)]

    for box in frame_info['boxes']:
        # 转换坐标为整数
        pt1 = tuple(map(int, box['points'][0]))
        pt2 = tuple(map(int, box['points'][1]))

        # 绘制矩形框
        cv2.rectangle(frame, pt1, pt2, (0, 255, 0), 2)

        # 添加标签文本
        label = box['label']
        cv2.putText(frame, label, (pt1[0], pt1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return frame


def visualize_cvat_annotations(video_path, xml_path, output_path):
    """
    主处理函数
    """
    # 解析XML标注文件
    annotations = parse_cvat_xml(xml_path)

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("无法打开视频文件")

    # 获取视频参数
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 创建视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # 进度条
    pbar = tqdm(total=total_frames, desc="处理进度")

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 绘制标注
        annotated_frame = draw_annotations(frame.copy(), annotations, frame_id)

        # 写入输出视频
        out.write(annotated_frame)

        frame_id += 1
        pbar.update(1)

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    pbar.close()


if __name__ == "__main__":
    # 使用示例
    input_video = r"F:\0414标注\132441.mp4"
    annotation_xml = r"F:\0414标注\132441_cvat_images.xml"
    output_video = r"F:\0414标注\132441_out.mp4"

    visualize_cvat_annotations(input_video, annotation_xml, output_video)
