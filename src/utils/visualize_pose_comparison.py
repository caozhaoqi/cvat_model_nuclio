# -*- coding: utf-8 -*-
"""
Time:     2025/4/15 17:57
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     visualize_pose_comparison.py
date:     2025/4/15.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/04/15
Author:   AI Assistant (Based on user's scripts and requirements)
Version:  V 1.0 (中文) (姿态估计标注可视化对比脚本)
File:     visualize_pose_comparison.py
Describe: 读取预测和真值的姿态XML, 读取原始视频,
          为指定的帧绘制预测和真值关键点/骨架对比图并保存。
"""
import cv2
import numpy as np
import xml.etree.ElementTree as ET
import argparse
import logging
from pathlib import Path
from collections import defaultdict
import os

# --- 配置日志 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 绘图常量 ---
# 颜色 (BGR格式)
PRED_COLOR_POINT = (0, 0, 255)  # 红色 (预测点)
GT_COLOR_POINT = (0, 255, 0)    # 绿色 (真值点)
PRED_COLOR_SKEL = (0, 165, 255) # 橙色 (预测骨架)
GT_COLOR_SKEL = (255, 0, 0)     # 蓝色 (真值骨架)
TEXT_COLOR = (255, 255, 255)    # 白色 (标签文本)
BBOX_COLOR_PRED = (0, 0, 255)
BBOX_COLOR_GT = (0, 255, 0)

POINT_RADIUS = 3
LINE_THICKNESS = 2
FONT_SCALE = 0.4
FONT_THICKNESS = 1

# COCO 骨架连接定义 (索引基于 1-based 的关键点标签)
SKELETON_CONNECTIONS = [
    # 头颈部 (1-5)
    (1, 2), (1, 3), (2, 4), (3, 5),
    # 躯干 (需要肩和髋, 6,7, 12,13)
    (6, 7), (6, 12), (7, 13), (12, 13),
    # 左臂 (6, 8, 10)
    (6, 8), (8, 10),
    # 右臂 (7, 9, 11)
    (7, 9), (9, 11),
    # 左腿 (12, 14, 16)
    (12, 14), (14, 16),
    # 右腿 (13, 15, 17)
    (13, 15), (15, 17)
]

# --- 辅助函数 ---

def calculate_bbox_from_keypoints(keypoints_dict):
    """根据可见关键点计算边界框 [xmin, ymin, xmax, ymax]。"""
    visible_points = []
    for kpt_idx, data in keypoints_dict.items():
        if data.get('occluded', '1') == '0' and 'coords' in data:
            visible_points.append(data['coords'])
    if not visible_points: return None
    try:
        points_arr = np.array(visible_points)
        xmin = float(np.min(points_arr[:, 0]))
        ymin = float(np.min(points_arr[:, 1]))
        xmax = float(np.max(points_arr[:, 0]))
        ymax = float(np.max(points_arr[:, 1]))
        return [xmin, ymin, xmax, ymax]
    except Exception as e:
        logging.error(f"计算 BBox 时出错: {e}")
        return None

def parse_cvat_pose_xml(xml_path):
    """解析 CVAT 姿态 XML (<image> 格式)，返回按帧组织的标注数据。"""
    data = defaultdict(list)
    logging.info(f"尝试解析 XML: {xml_path}")
    if not xml_path.exists():
        logging.error(f"XML 文件未找到: {xml_path}")
        return data
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        logging.info(f"成功解析 XML 树: {xml_path}")
        image_tags = root.findall('.//image')
        logging.info(f"找到 {len(image_tags)} 个 <image> 标签。")
        processed_frames_count = 0
        for image_tag in image_tags:
            try:
                frame_id = int(image_tag.get('id')) # 0-based
                frame_annotations = []
                skeleton_tags = image_tag.findall('./skeleton[@label="person"]')
                for skel_tag in skeleton_tags:
                    points_data = {}
                    point_tags = skel_tag.findall('./points')
                    for pt_tag in point_tags:
                        try:
                            pt_label_str = pt_tag.get('label')
                            pt_coords_str = pt_tag.get('points')
                            pt_occluded = pt_tag.get('occluded', '1')
                            if pt_label_str and pt_coords_str:
                                pt_label = int(pt_label_str)
                                if 1 <= pt_label <= 17:
                                    coords = tuple(map(float, pt_coords_str.split(',')))
                                    points_data[pt_label] = {'coords': coords, 'occluded': pt_occluded}
                        except Exception as e_pt:
                            logging.warning(f"帧 {frame_id}: 解析点标签时出错: {e_pt}")

                    if points_data:
                        bbox = calculate_bbox_from_keypoints(points_data)
                        frame_annotations.append({
                            'label': 'person',
                            'keypoints': points_data,
                            'bbox': bbox
                        })
                if frame_annotations:
                   data[frame_id] = frame_annotations
                   processed_frames_count += 1
            except Exception as e_img:
                 logging.warning(f"处理图像标签 ID {image_tag.get('id')} 时出错: {e_img}")
    except Exception as e_gen:
        logging.error(f"处理 XML 时发生未知错误: {xml_path}. 错误: {e_gen}")
    logging.info(f"完成解析 {xml_path}. 共为 {processed_frames_count} 帧加载了数据。")
    return data

def draw_comparison(frame, pred_annos, gt_annos, draw_skeletons=True, draw_points=True, draw_indices=True, draw_bboxes=False):
    """在一帧上绘制预测和真值的对比标注。"""
    vis_frame = frame.copy()
    h, w, _ = vis_frame.shape

    # 绘制真值 (绿色/蓝色)
    for i, gt in enumerate(gt_annos):
        gt_kpts = gt.get('keypoints', {})
        gt_points_px = {} # 存储可见点的像素坐标 {kpt_idx: (px, py)}

        # 绘制可见关键点和索引
        if draw_points or draw_indices:
            for kpt_idx, data in gt_kpts.items():
                if data.get('occluded', '1') == '0':
                    coords = data.get('coords')
                    if coords:
                        # 假设坐标已经是像素坐标，如果不是，在这里转换
                        # px, py = int(coords[0] * w), int(coords[1] * h) # 如果是归一化坐标
                        px, py = int(coords[0]), int(coords[1]) # 如果是像素坐标
                        if 0 <= px < w and 0 <= py < h: # 检查边界
                             gt_points_px[kpt_idx] = (px, py)
                             if draw_points:
                                 cv2.circle(vis_frame, (px, py), POINT_RADIUS + 1, GT_COLOR_POINT, -1) # GT 点稍大一点
                             if draw_indices:
                                 cv2.putText(vis_frame, str(kpt_idx), (px + 3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

        # 绘制骨架
        if draw_skeletons:
            for start_idx, end_idx in SKELETON_CONNECTIONS:
                if start_idx in gt_points_px and end_idx in gt_points_px:
                    pt1 = gt_points_px[start_idx]
                    pt2 = gt_points_px[end_idx]
                    cv2.line(vis_frame, pt1, pt2, GT_COLOR_SKEL, LINE_THICKNESS)

        # 绘制 BBox (可选)
        if draw_bboxes and gt.get('bbox'):
             xmin, ymin, xmax, ymax = map(int, gt['bbox'])
             cv2.rectangle(vis_frame, (xmin, ymin), (xmax, ymax), GT_COLOR_POINT, LINE_THICKNESS)
             cv2.putText(vis_frame, f"GT_{i}", (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, GT_COLOR_POINT, FONT_THICKNESS)


    # 绘制预测 (红色/橙色) - 在 GT 上层绘制
    for i, pred in enumerate(pred_annos):
        pred_kpts = pred.get('keypoints', {})
        pred_points_px = {} # 存储可见点的像素坐标 {kpt_idx: (px, py)}

        # 绘制可见关键点和索引
        if draw_points or draw_indices:
            for kpt_idx, data in pred_kpts.items():
                 # 预测通常没有 'occluded'，假设模型输出的点都是 '可见' 的预测
                 # 或者如果预测XML中有置信度，可以在这里过滤
                 # if data.get('confidence', 1.0) > some_threshold:
                coords = data.get('coords')
                if coords:
                    # 假设坐标已经是像素坐标，如果不是，在这里转换
                    px, py = int(coords[0]), int(coords[1]) # 如果是像素坐标
                    if 0 <= px < w and 0 <= py < h:
                        pred_points_px[kpt_idx] = (px, py)
                        if draw_points:
                            cv2.circle(vis_frame, (px, py), POINT_RADIUS, PRED_COLOR_POINT, -1)
                        if draw_indices:
                            # 将预测索引放在点的另一侧以区分
                            cv2.putText(vis_frame, str(kpt_idx), (px - 8, py + 8), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)


        # 绘制骨架
        if draw_skeletons:
            for start_idx, end_idx in SKELETON_CONNECTIONS:
                if start_idx in pred_points_px and end_idx in pred_points_px:
                    pt1 = pred_points_px[start_idx]
                    pt2 = pred_points_px[end_idx]
                    cv2.line(vis_frame, pt1, pt2, PRED_COLOR_SKEL, LINE_THICKNESS)

        # 绘制 BBox (可选)
        if draw_bboxes and pred.get('bbox'):
             xmin, ymin, xmax, ymax = map(int, pred['bbox'])
             cv2.rectangle(vis_frame, (xmin, ymin), (xmax, ymax), BBOX_COLOR_PRED, LINE_THICKNESS)
             cv2.putText(vis_frame, f"Pred_{i}", (xmin, ymax + 15), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, BBOX_COLOR_PRED, FONT_THICKNESS)


    return vis_frame

# --- 主逻辑 ---
def main(pred_xml_path, gt_xml_path, video_path, output_dir, frame_ids):
    """主函数：加载数据，读取视频帧，绘制对比图并保存。"""
    logging.info(f"--- 开始可视化对比流程 ---")
    logging.info(f"预测 XML: {pred_xml_path}")
    logging.info(f"真值 XML: {gt_xml_path}")
    logging.info(f"视频文件: {video_path}")
    logging.info(f"输出目录: {output_dir}")
    logging.info(f"要可视化的帧 (0-based): {frame_ids}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载标注数据
    pred_data = parse_cvat_pose_xml(pred_xml_path)
    gt_data = parse_cvat_pose_xml(gt_xml_path)

    if not pred_data and not gt_data:
        logging.error("预测和真值数据均无法加载，无法继续。")
        return

    # 2. 打开视频文件
    if not video_path.is_file():
        logging.error(f"视频文件未找到: {video_path}")
        return
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.error(f"无法打开视频文件: {video_path}")
        return

    # 3. 处理指定的帧
    frames_processed = 0
    for frame_id in frame_ids:
        logging.info(f"--- 处理帧 {frame_id} ---")

        # 定位到指定帧 (0-based)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()

        if not ret:
            logging.warning(f"无法读取帧 {frame_id}，可能视频已结束或跳转失败。")
            continue

        # 获取该帧的标注
        pred_annos = pred_data.get(frame_id, [])
        gt_annos = gt_data.get(frame_id, [])

        if not pred_annos and not gt_annos:
            logging.warning(f"帧 {frame_id}: 预测和真值均无标注数据，跳过绘制。")
            continue
        elif not pred_annos:
             logging.warning(f"帧 {frame_id}: 无预测标注数据。")
        elif not gt_annos:
             logging.warning(f"帧 {frame_id}: 无真值标注数据。")


        # 绘制对比图
        try:
            comparison_frame = draw_comparison(frame, pred_annos, gt_annos,
                                               draw_skeletons=True, # 可以设为 False 关闭骨架
                                               draw_points=True,
                                               draw_indices=True, # 可以设为 False 关闭索引号
                                               draw_bboxes=False) # 可以设为 True 显示 BBox

            # 保存图像
            output_filename = output_dir / f"frame_{frame_id:06d}_comparison.jpg"
            cv2.imwrite(str(output_filename), comparison_frame)
            logging.info(f"对比图像已保存: {output_filename}")
            frames_processed += 1

        except Exception as e:
            logging.error(f"处理或绘制帧 {frame_id} 时出错: {e}", exc_info=True)

    # 4. 清理
    cap.release()
    logging.info(f"--- 可视化流程结束 ---")
    logging.info(f"成功处理并保存了 {frames_processed} 帧的对比图像。")


# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description="可视化对比预测和真值的姿态标注")
    # parser.add_argument("pred_xml", type=str, help="模型预测结果的 CVAT XML 文件路径 (基于 <image> 格式)")
    # parser.add_argument("gt_xml", type=str, help="人工标注的 Ground Truth CVAT XML 文件路径 (基于 <image> 格式)")
    # parser.add_argument("video", type=str, help="原始视频文件路径")
    # parser.add_argument("output_dir", type=str, help="保存对比图像的输出目录")
    # parser.add_argument("-f", "--frames", type=int, nargs='+', required=True,
    #                     help="要可视化的帧号列表 (0-based)，例如: -f 0 10 50 100")
    # parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    #                     help="设置日志记录级别。默认: INFO")

    # args = parser.parse_args()

    pred_xml = r'/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/review/annotations——1.xml'
    gt_xml = r'/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/review/annotations.xml'
    video = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/13.2.mp4"
    output_dir = "./data"
    # 更新日志级别
    logging.getLogger().setLevel("DEBUG")

    pred_path = Path(pred_xml)
    gt_path = Path(gt_xml)
    video_path = Path(video)
    output_path = Path(output_dir)

    # 检查输入文件是否存在
    if not pred_path.is_file(): logging.error(f"预测 XML 不存在: {pred_path}"); exit(1)
    if not gt_path.is_file(): logging.error(f"真值 XML 不存在: {gt_path}"); exit(1)
    if not video_path.is_file(): logging.error(f"视频文件不存在: {video_path}"); exit(1)

    main(pred_path, gt_path, video_path, output_path, [0,10,50,100]) # 去重并排序帧号