#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/16 9:28
# @Author  : CUI liuliu
# @File    : CVAT1.1_views_plus.py

# !/usr/bin/env python
# -*- coding: utf-8 -*-
import cv2
import xml.etree.ElementTree as ET
from tqdm import tqdm
import logging
import os

# ===================== 日志配置 =====================
log_format = '%(asctime)s - %(levelname)s - %(message)s'
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.FileHandler(r'./logs/batch_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ===================================================

# ====== 自定义样式配置 ======
STYLE_CONFIG = {
    # 通用样式
    'default_color': (0, 255, 0),  # BGR格式默认颜色（绿色）
    'line_width': 2,
    'font': cv2.FONT_HERSHEY_SIMPLEX,
    'font_scale': 0.7,
    'text_thickness': 2,

    # 按类别设置颜色（BGR格式）
    'color_palette': {
        'person': (0, 255, 0),  # 绿色
        'car': (255, 0, 0),  # 蓝色
        'bicycle': (0, 0, 255),  # 红色
        'dog': (255, 255, 0)  # 青色
    },

    # 高级显示选项
    'show_confidences': True,  # 是否显示置信度
    'show_timestamps': True,  # 是否显示时间戳
    'box_alpha': 1,  # 矩形框透明度（0-1）
}


def parse_cvat_xml(xml_path):
    """
    解析CVAT视频标注XML文件（1.1格式）
    返回包含每帧标注信息的字典和视频元数据
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 从meta获取视频分辨率
    meta = root.find('meta')
    task = meta.find('task')
    size = task.find('original_size')
    video_width = int(size.find('width').text)
    video_height = int(size.find('height').text)

    annotations = {}

    # 遍历所有track（物体轨迹）
    for track in root.findall('track'):
        label = track.get('label')

        # 遍历轨迹中的所有box
        for box in track.findall('box'):
            frame_id = box.get('frame')
            if frame_id not in annotations:
                annotations[frame_id] = {
                    'width': video_width,
                    'height': video_height,
                    'boxes': []
                }

            # 解析坐标并转换为float
            try:
                xtl = float(box.get('xtl'))
                ytl = float(box.get('ytl'))
                xbr = float(box.get('xbr'))
                ybr = float(box.get('ybr'))
            except (TypeError, ValueError) as e:
                logger.error(f"解析坐标失败于frame {frame_id}: {e}")
                continue

            # 添加标注信息
            annotations[frame_id]['boxes'].append({
                'label': label,
                'points': [(xtl, ytl), (xbr, ybr)],
                'attributes': {
                    'occluded': box.get('occluded') == '1',
                    'keyframe': box.get('keyframe') == '1',
                    'outside': box.get('outside') == '1'
                }
            })

    # 调试输出
    logger.info(f"找到 {len(annotations)} 个标注帧")
    for frame_id in list(annotations.keys())[:3]:
        logger.info(f"Frame {frame_id}: {len(annotations[frame_id]['boxes'])} 个标注框")

    return annotations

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
    start_time = cv2.getTickCount()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 验证当前帧是否有标注
        current_frame_id = str(frame_id)
        if current_frame_id not in annotations:
            logger.warning(f"警告: 第 {frame_id} 帧无对应标注！")
        else:
            logger.info(f"处理帧 {frame_id}: 找到 {len(annotations[current_frame_id]['boxes'])} 个标注框")

        # 计算已过去的时间
        current_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()

        # 绘制标注（传入时间参数）
        annotated_frame = draw_annotations(
            frame.copy(),
            annotations,
            frame_id,
            current_time
        )
        # 写入输出视频
        out.write(annotated_frame)

        frame_id += 1
        pbar.update(1)

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    pbar.close()

def draw_annotations(frame, annotations, frame_id, time_elapsed):
    """
    在帧上绘制标注信息（带样式配置）
    """
    if str(frame_id) not in annotations:
        return frame

    frame_info = annotations[str(frame_id)]

    # 创建画布副本用于透明叠加
    overlay = frame.copy()

    for box in frame_info['boxes']:
        pt1 = tuple(map(int, box['points'][0]))
        pt2 = tuple(map(int, box['points'][1]))

        # 校验坐标有效性
        h, w = frame.shape[:2]
        if any([
            pt1[0] < 0, pt1[0] > w,
            pt2[0] < 0, pt2[0] > w,
            pt1[1] < 0, pt1[1] > h,
            pt2[1] < 0, pt2[1] > h
        ]):
            logger.info(f"无效坐标: {pt1} -> {pt2} (视频分辨率 {w}x{h})")
            continue
        # 获取类别颜色
        label = box['label']
        color = STYLE_CONFIG['color_palette'].get(
            label,
            STYLE_CONFIG['default_color']
        )

        # 绘制半透明矩形
        cv2.rectangle(
            overlay, pt1, pt2,
            color, STYLE_CONFIG['line_width']
        )

        # 创建标签文本
        label_text = label
        if STYLE_CONFIG['show_confidences'] and 'confidence' in box:
            label_text += f" {float(box['confidence']):.2f}"

        # 计算文本位置
        (text_width, text_height), _ = cv2.getTextSize(
            label_text,
            STYLE_CONFIG['font'],
            STYLE_CONFIG['font_scale'],
            STYLE_CONFIG['text_thickness']
        )

        # 绘制文本背景
        cv2.rectangle(
            overlay,
            (pt1[0], pt1[1] - text_height - 5),
            (pt1[0] + text_width, pt1[1] - 5),
            color,
            -1  # 填充矩形
        )

        # 添加标签文本
        cv2.putText(
            overlay,
            label_text,
            (pt1[0], pt1[1] - 5),
            STYLE_CONFIG['font'],
            STYLE_CONFIG['font_scale'],
            (255, 255, 255),  # 白色文本
            STYLE_CONFIG['text_thickness']
        )

    # 应用透明叠加
    cv2.addWeighted(
        overlay,
        STYLE_CONFIG['box_alpha'],
        frame,
        1 - STYLE_CONFIG['box_alpha'],
        0,
        frame
    )

    # 添加时间戳
    if STYLE_CONFIG['show_timestamps']:
        time_text = f"{time_elapsed:.2f}s"
        cv2.putText(
            frame,
            time_text,
            (10, 30),
            STYLE_CONFIG['font'],
            STYLE_CONFIG['font_scale'],
            (255, 255, 255),
            STYLE_CONFIG['text_thickness']
        )

    return frame

def process_single_folder(subfolder_path):
    """处理单个子文件夹"""
    # 自动检测文件
    video_files = [f for f in os.listdir(subfolder_path) if f.endswith(('.mp4', '.avi', '.mov'))]
    xml_files = [f for f in os.listdir(subfolder_path) if f.endswith('.xml')]

    if not video_files or not xml_files:
        logger.warning(f"子文件夹 {subfolder_path} 缺少视频或XML文件")
        return

    # 使用第一个找到的视频和XML文件
    input_video = os.path.join(subfolder_path, video_files[0])
    annotation_xml = os.path.join(subfolder_path, xml_files[0])

    # 创建输出文件名
    output_video = os.path.join(subfolder_path, f"{os.path.splitext(video_files[0])[0]}_annotated.mp4")

    try:
        logger.info(f"开始处理: {subfolder_path}")
        visualize_cvat_annotations(input_video, annotation_xml, output_video)
        logger.info(f"处理完成，输出文件: {output_video}")
    except Exception as e:
        logger.error(f"处理失败: {str(e)}", exc_info=True)


def batch_process(input_root):
    """批量处理主函数"""
    # 获取所有子文件夹
    subfolders = [f.path for f in os.scandir(input_root) if f.is_dir()]

    if not subfolders:
        logger.error("输入文件夹中没有子目录")
        return

    logger.info(f"找到 {len(subfolders)} 个子目录需要处理")

    for idx, subfolder in enumerate(subfolders, 1):
        logger.info(f"正在处理第 {idx}/{len(subfolders)} 个目录: {subfolder}")
        process_single_folder(subfolder)
        logger.info("-" * 60)


if __name__ == "__main__":
    # 配置输入根目录
    INPUT_ROOT = r"Z:\标注\标注结果\目标检测标注结果\动物"

    # 创建日志目录
    os.makedirs('./logs', exist_ok=True)

    # 执行批量处理
    try:
        logger.info(f"开始批量处理根目录: {INPUT_ROOT}")
        batch_process(INPUT_ROOT)
        logger.info("所有子目录处理完成！")
    except Exception as e:
        logger.error(f"批量处理异常终止: {str(e)}", exc_info=True)
