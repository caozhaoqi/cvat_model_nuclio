# -*- coding: utf-8 -*-
"""
Time:     2025/4/15 16:47
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     validation_review_annotation.py
date:     2025/4/15.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/04/15 (Adapted for Pose Estimation Validation)
Author:   AI Assistant (Based on user's scripts and requirements)
Version:  V 2.0 (中文) (姿态估计标注数据验收脚本 - 使用 OKS)
File:     validation_pose_oks.py
Describe: 用于验收姿态估计标注数据 (CVAT XML格式) 的准确率。
          比较预测XML和真值XML，使用 OKS (Object Keypoint Similarity) 作为评估指标。
          支持抽样，并根据预设的精确率目标判断是否达标。
"""
import xml.etree.ElementTree as ET
import numpy as np
# import shapely # 不再需要 Shapely
import random
import argparse
import logging
from pathlib import Path
from collections import defaultdict
import time
from datetime import timedelta
import math # 需要 math.exp 用于 OKS

# --- 配置日志 ---
# 可以通过命令行参数调整日志级别，例如添加 --log-level DEBUG
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- COCO Keypoint Sigmas (用于 OKS 计算) ---
# 这些值控制不同关键点对 OKS 分数的贡献权重。
# 可以根据需要调整或使用特定数据集的标准值。
# 顺序通常对应 COCO 的 17 个关键点。
COCO_SIGMAS = np.array([
    .26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89
]) / 10.0

# --- XML 解析函数 ---
def parse_cvat_pose_xml(xml_path):
    """
    解析 CVAT 姿态估计格式 (基于 <image>) 的 XML 文件。
    提取关键点、标签和边界框。
    返回: 字典 {frame_id: [{'label': str,
                           'keypoints': {kpt_idx: {'coords':(x,y), 'occluded': '0'|'1'}},
                           'bbox': [xmin, ymin, xmax, ymax] | None,
                           'matched_gt': False}, ...]}
           其中 frame_id 是基于 0 的整数。
           'keypoints' 字典的键是 1-based 的关键点索引。
           'matched_gt' 用于匹配算法。
    """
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
                frame_id = int(image_tag.get('id'))
                logging.debug(f"处理帧 ID: {frame_id}")

                frame_annotations = []
                # 查找 label="person" 的 skeleton 标签
                skeleton_tags = image_tag.findall('./skeleton[@label="person"]')
                logging.debug(f"帧 {frame_id}: 找到 {len(skeleton_tags)} 个 <skeleton> 标签。")

                for skel_tag in skeleton_tags:
                    points_data = {} # {kpt_idx: {'coords':(x,y), 'occluded':occluded_flag}}
                    point_tags = skel_tag.findall('./points')
                    logging.debug(f"帧 {frame_id}, Skeleton: 找到 {len(point_tags)} 个 <points> 标签。")

                    for pt_tag in point_tags:
                        try:
                            pt_label_str = pt_tag.get('label') # 关键点索引 (1-17)
                            pt_coords_str = pt_tag.get('points') # "x,y"
                            # 假设 'occluded' 属性总是存在，如果不存在则默认为'1'(遮挡)
                            pt_occluded = pt_tag.get('occluded', '1')

                            if pt_label_str and pt_coords_str:
                                pt_label = int(pt_label_str)
                                if 1 <= pt_label <= 17: # 验证关键点索引范围
                                    coords = tuple(map(float, pt_coords_str.split(',')))
                                    points_data[pt_label] = {'coords': coords, 'occluded': pt_occluded}
                                else:
                                    logging.warning(f"帧 {frame_id}: 跳过无效的关键点标签 '{pt_label_str}'。")
                            else:
                                logging.warning(f"帧 {frame_id}: 跳过缺少标签或坐标的点: label='{pt_label_str}', points='{pt_coords_str}'")
                        except ValueError as e:
                            logging.warning(f"帧 {frame_id}: 解析点坐标失败 '{pt_coords_str}': {e}")
                        except Exception as e_pt:
                            logging.warning(f"帧 {frame_id}: 处理点标签时出错: {e_pt}")

                    if points_data: # 只有当提取到关键点时才添加
                        # 计算该实例的边界框
                        bbox = calculate_bbox_from_keypoints(points_data)
                        frame_annotations.append({
                            'label': 'person',
                            'keypoints': points_data,
                            'bbox': bbox,
                            'matched_gt': False
                        })
                        logging.debug(f"帧 {frame_id}: 添加了一个 'person' 实例，包含 {len(points_data)} 个关键点，BBox: {bbox}")
                    else:
                         logging.warning(f"帧 {frame_id}: Skeleton 标签下未提取到有效关键点。")

                if frame_annotations:
                   data[frame_id] = frame_annotations
                   processed_frames_count += 1
                   logging.debug(f"帧 {frame_id}: 添加了 {len(frame_annotations)} 个标注实例。")

            except (ValueError, TypeError) as e_id:
                 logging.warning(f"无法解析图像 ID '{image_tag.get('id')}': {e_id}")
            except Exception as e_img:
                 logging.warning(f"处理图像标签 ID {image_tag.get('id')} 时出错: {e_img}")

    except ET.ParseError as e:
        logging.error(f"解析 XML 文件失败: {xml_path}. 错误: {e}")
        return defaultdict(list)
    except Exception as e_gen:
        logging.error(f"处理 XML时发生未知错误: {xml_path}. 错误: {e_gen}")
        return defaultdict(list)

    logging.info(f"完成解析 {xml_path}. 共为 {processed_frames_count} 帧加载了数据 (总帧数: {len(data)})。")
    return data

# --- 边界框计算函数 ---
def calculate_bbox_from_keypoints(keypoints_dict):
    """
    根据可见关键点计算边界框 [xmin, ymin, xmax, ymax]。
    Args:
        keypoints_dict: {kpt_idx: {'coords': (x,y), 'occluded': '0' or '1'}, ...}
    Returns:
        list[float] or None: 边界框坐标或如果无可见点则返回 None。
    """
    visible_points = []
    for kpt_idx, data in keypoints_dict.items():
        # occluded='0' 表示可见
        if data.get('occluded', '1') == '0' and 'coords' in data:
            visible_points.append(data['coords'])

    if not visible_points:
        logging.debug("无法计算 BBox：实例中没有可见的关键点。")
        return None

    try:
        points_arr = np.array(visible_points)
        xmin = float(np.min(points_arr[:, 0]))
        ymin = float(np.min(points_arr[:, 1]))
        xmax = float(np.max(points_arr[:, 0]))
        ymax = float(np.max(points_arr[:, 1]))
        return [xmin, ymin, xmax, ymax]
    except Exception as e:
        logging.error(f"从关键点计算 BBox 时出错: {e}")
        return None

# --- OKS 计算函数 ---
def calculate_oks(pred_kpts, gt_kpts, gt_bbox, sigmas=COCO_SIGMAS):
    """
    计算单个预测实例和单个真值实例之间的 OKS。
    Args:
        pred_kpts: 预测关键点字典 {kpt_idx: {'coords': (x,y)}, ...} (假设置信度已过滤)
        gt_kpts: 真值关键点字典 {kpt_idx: {'coords': (x,y), 'occluded': '0' or '1'}, ...}
        gt_bbox: 真值实例的边界框 [xmin, ymin, xmax, ymax]，用于计算尺度因子 area。
        sigmas: 每个关键点的标准差，用于 OKS 计算。
    Returns:
        float: OKS 值。
    """
    if not pred_kpts or not gt_kpts or gt_bbox is None:
        logging.debug("输入无效 (kpts为空或bbox为None)，无法计算 OKS。")
        return 0.0

    try:
        # 计算尺度因子 (基于 GT 边界框面积)
        xmin, ymin, xmax, ymax = gt_bbox
        # 添加检查确保 xmax > xmin, ymax > ymin
        if xmax <= xmin or ymax <= ymin:
            logging.debug(f"GT Bbox 尺寸无效 (w={xmax-xmin}, h={ymax-ymin})。无法计算 OKS。")
            return 0.0
        area = (xmax - xmin) * (ymax - ymin)


        oks_sum = 0.0
        valid_kpt_count = 0 # 分母：可见的 GT 关键点数量

        # COCO 17 个关键点, 索引从 1 开始
        for kpt_idx in range(1, 18):
            # 检查 GT 中是否存在该点且可见 (occluded == '0')
            if kpt_idx in gt_kpts and gt_kpts[kpt_idx].get('occluded', '1') == '0':
                valid_kpt_count += 1
                gt_pt_data = gt_kpts[kpt_idx]
                gt_pt = gt_pt_data.get('coords')

                if gt_pt is None: # GT 点坐标缺失
                    logging.warning(f"GT kpt {kpt_idx} 可见但缺少坐标。")
                    continue

                # 检查预测中是否存在该点
                if kpt_idx in pred_kpts:
                    pred_pt_data = pred_kpts[kpt_idx]
                    pred_pt = pred_pt_data.get('coords')

                    if pred_pt is None: # Pred 点坐标缺失
                        logging.warning(f"Pred kpt {kpt_idx} 存在但缺少坐标。")
                        continue # GT 可见但 Pred 坐标缺失，此点 OKS 贡献为 0

                    # 计算欧氏距离的平方
                    try:
                        dx = pred_pt[0] - gt_pt[0]
                        dy = pred_pt[1] - gt_pt[1]
                        dist_sq = dx**2 + dy**2
                    except (TypeError, IndexError) as coord_err:
                         logging.warning(f"计算 kpt {kpt_idx} 距离时坐标错误: Pred={pred_pt}, GT={gt_pt}. Error: {coord_err}")
                         continue # 跳过此点

                    # 获取对应 sigma (sigmas 是 0-based 数组)
                    if 0 <= kpt_idx - 1 < len(sigmas):
                        sigma = sigmas[kpt_idx - 1]
                    else:
                        logging.warning(f"无效的 kpt_idx {kpt_idx} 用于索引 sigmas (长度 {len(sigmas)})。")
                        continue # 跳过此点

                    # k_sq = 1.0 # 控制衰减的常量，通常为 1
                    # 计算单个关键点的相似度
                    # OKS = exp(-d^2 / (2 * area * sigma^2 * k^2))
                    # 使用 k=1.0, k^2=1.0
                    variance = (sigma**2) * 2.0 # 分母中的 sigma^2 * k^2 * 2
                    if variance <= 1e-9: # 避免除以非常小的值
                        logging.warning(f"Sigma^2 非常小 ({variance}) 对于 kpt {kpt_idx}。")
                        # 如果距离也很小，可以认为是匹配，否则不匹配
                        oks_val = 1.0 if dist_sq < 1e-9 else 0.0
                    else:
                        oks_val = math.exp(-dist_sq / (area * variance)) # 使用 math.exp

                    oks_sum += oks_val
                    logging.debug(f"  kpt={kpt_idx}, dist_sq={dist_sq:.2f}, area={area:.2f}, sigma={sigma:.2f}, variance={variance:.4f}, exp_val={oks_val:.4f}")

                # else: GT 可见但 Pred 中没有，此点 OKS 贡献为 0
            # else: GT 不可见或不存在，不计入 valid_kpt_count

        if valid_kpt_count == 0:
            logging.debug("帧中没有可见的 GT 关键点用于计算 OKS。")
            return 0.0 # 没有可见的 GT 点，无法计算 OKS

        oks = oks_sum / valid_kpt_count
        logging.debug(f"计算 OKS: sum={oks_sum:.4f}, visible_gt_count={valid_kpt_count}, OKS={oks:.4f}")
        return oks

    except Exception as e:
        logging.error(f"计算 OKS 时发生意外错误: {e}", exc_info=True)
        return 0.0

# --- 匹配函数 ---
def match_frame_annotations_pose(pred_annos, gt_annos, oks_threshold):
    """
    使用 OKS 匹配单帧的姿态预测和真值 (贪心策略)。
    Args:
        pred_annos: 预测姿态列表 (每个元素包含 'label', 'keypoints', 'bbox')
        gt_annos: 真值姿态列表 (包含 'label', 'keypoints', 'bbox', 'matched_gt')
        oks_threshold: 判断匹配的 OKS 阈值
    Returns:
        tp (int), fp (int), fn (int)
    """
    tp = 0
    fp = 0

    # 确保 pred_annos 和 gt_annos 是列表
    pred_annos = pred_annos if pred_annos is not None else []
    gt_annos = gt_annos if gt_annos is not None else []


    # 重置 GT 匹配标志
    for gt in gt_annos:
        gt['matched_gt'] = False

    num_preds = len(pred_annos)
    num_gts = len(gt_annos)
    gt_indices = list(range(num_gts)) # 可用于跟踪未匹配的 GT

    logging.debug(f"开始匹配: {num_preds} 个预测 vs {num_gts} 个真值。 OKS 阈值: {oks_threshold}")

    # 贪心匹配：遍历每个预测，为其寻找最佳的未匹配 GT
    for i, pred in enumerate(pred_annos):
        best_match_gt_idx_in_list = -1 # 在原始 gt_annos 列表中的索引
        best_oks = -1.0
        pred_kpts = pred.get('keypoints')
        pred_label = pred.get('label')

        # 检查预测是否有效
        if pred_kpts is None or pred_label != 'person':
            logging.debug(f"  预测 {i}: 无效 (无关键点或标签非 'person')，计为 FP。")
            fp += 1
            continue

        logging.debug(f"  处理预测 {i} (Label: {pred_label})")

        # 遍历所有当前未匹配的 GT
        current_best_gt_idx_local = -1 # 当前循环找到的最佳GT的原始索引
        current_best_oks = -1.0

        for gt_idx in gt_indices: # 只检查尚未匹配的 GT 的索引
            gt = gt_annos[gt_idx]
            gt_kpts = gt.get('keypoints')
            gt_label = gt.get('label')
            gt_bbox_for_scale = gt.get('bbox')

            # 检查 GT 是否有效且标签匹配
            if gt_kpts and gt_label == 'person' and gt_bbox_for_scale:
                oks = calculate_oks(pred_kpts, gt_kpts, gt_bbox_for_scale)
                logging.debug(f"    与 GT {gt_idx} 计算 OKS: {oks:.4f}")
                if oks > current_best_oks:
                    current_best_oks = oks
                    current_best_gt_idx_local = gt_idx # 记录这个 GT 的原始索引

        # 检查本次预测的最佳匹配结果
        if current_best_oks >= oks_threshold and current_best_gt_idx_local != -1:
             # 确保这个 GT 确实还没被其他 pred 匹配过 (双重检查)
             if not gt_annos[current_best_gt_idx_local]['matched_gt']:
                logging.debug(f"  预测 {i}: 找到最佳匹配 GT {current_best_gt_idx_local} (OKS = {current_best_oks:.4f} >= {oks_threshold}) -> TP")
                tp += 1
                gt_annos[current_best_gt_idx_local]['matched_gt'] = True
                # 从可用索引中移除，避免重复匹配 (如果 gt_indices 在循环外定义)
                # gt_indices.remove(current_best_gt_idx_local) # 注意：如果循环内修改，用迭代器或拷贝
             else:
                 # 这个最佳匹配已经被之前的 pred 抢走了，当前 pred 算 FP
                 logging.debug(f"  预测 {i}: 最佳匹配 GT {current_best_gt_idx_local} 已被匹配，计为 FP。")
                 fp += 1
        else:
            # 此预测没有找到满足 OKS 阈值的未匹配 GT
            logging.debug(f"  预测 {i}: 未找到满足 OKS 阈值的匹配 (Best OKS = {current_best_oks:.4f}) -> FP")
            fp += 1

    # 3. 计算 FN
    fn = sum(1 for gt in gt_annos if not gt['matched_gt'])
    logging.debug(f"匹配结束: TP={tp}, FP={fp}, FN={fn}")

    return tp, fp, fn


# --- 主执行逻辑 ---
def main(pred_xml_path, gt_xml_path, sample_size, oks_threshold, target_accuracy):
    """主验收函数"""
    logging.info(f"--- 开始验收流程 (姿态估计 OKS) ---")
    logging.info(f"预测 XML: {pred_xml_path}")
    logging.info(f"真值 XML: {gt_xml_path}")
    logging.info(f"抽样数量/比例: {sample_size}")
    logging.info(f"OKS 阈值: {oks_threshold}")
    logging.info(f"目标准确率 (Precision): {target_accuracy * 100:.2f}%")

    start_time = time.time()

    # 1. 加载数据
    pred_data = parse_cvat_pose_xml(pred_xml_path)
    gt_data = parse_cvat_pose_xml(gt_xml_path)

    if not pred_data and not gt_data:
         logging.error("预测和真值数据均无法加载，验收中止。")
         return
    if not pred_data:
        logging.error("无法加载预测数据，验收中止。")
        return
    if not gt_data:
        logging.error("无法加载真值数据，验收中止。")
        return


    # 2. 识别共同帧 ID
    common_frame_ids = sorted(list(set(pred_data.keys()) & set(gt_data.keys())))
    logging.info(f"在预测和真值中找到 {len(common_frame_ids)} 个共同的帧 ID。")

    # (可选) 识别只在预测或真值中存在的帧
    pred_only_frames = set(pred_data.keys()) - set(gt_data.keys())
    gt_only_frames = set(gt_data.keys()) - set(pred_data.keys())
    if pred_only_frames: logging.warning(f"发现 {len(pred_only_frames)} 帧仅存在于预测文件中。")
    if gt_only_frames: logging.warning(f"发现 {len(gt_only_frames)} 帧仅存在于真值文件中。")


    if not common_frame_ids:
        logging.error("预测和真值之间没有共同的帧 ID，无法进行比较。")
        return

    # 3. 抽样帧
    if isinstance(sample_size, float) and 0 < sample_size <= 1:
        num_samples = int(len(common_frame_ids) * sample_size)
        num_samples = max(1, num_samples) # 至少抽样 1 帧
    elif isinstance(sample_size, int) and sample_size >= 0: # 允许抽样 0 帧 (即全部)
        if sample_size == 0:
             num_samples = len(common_frame_ids)
        else:
            num_samples = min(sample_size, len(common_frame_ids)) # 不能超过总帧数
    else:
        logging.warning(f"无效的抽样大小 '{sample_size}'。将使用所有共同帧。")
        num_samples = len(common_frame_ids)

    if num_samples > len(common_frame_ids):
         logging.warning(f"请求的抽样数量 ({num_samples}) 大于可用共同帧数 ({len(common_frame_ids)})。将使用所有共同帧。")
         num_samples = len(common_frame_ids)
    elif num_samples == 0 and len(common_frame_ids) > 0 : # 处理 sample_size=0 的情况
        logging.info("抽样数量为 0，将使用所有共同帧进行验收。")
        num_samples = len(common_frame_ids)
    elif num_samples == 0 and len(common_frame_ids) == 0:
         logging.warning("没有共同帧可以抽样。")
         # 可能需要提前退出或处理
         return


    if num_samples < len(common_frame_ids):
        sampled_frame_ids = sorted(random.sample(common_frame_ids, num_samples))
        logging.info(f"将从 {len(common_frame_ids)} 个共同帧中随机抽取 {len(sampled_frame_ids)} 帧进行验收。")
    else:
        sampled_frame_ids = common_frame_ids # 使用所有共同帧
        logging.info(f"将使用所有 {len(sampled_frame_ids)} 个共同帧进行验收。")


    # 4. 逐帧比较与统计
    total_tp = 0
    total_fp = 0
    total_fn = 0
    processed_frames_count = 0

    for frame_id in sampled_frame_ids:
        # 获取数据，如果某帧不存在数据则返回空列表
        pred_annos = pred_data.get(frame_id, [])
        gt_annos = gt_data.get(frame_id, [])

        logging.info(f"--- 比较帧 {frame_id} (预测: {len(pred_annos)}, 真值: {len(gt_annos)}) ---")

        tp, fp, fn = match_frame_annotations_pose(pred_annos, gt_annos, oks_threshold)

        logging.info(f"帧 {frame_id} 结果: TP={tp}, FP={fp}, FN={fn}")

        total_tp += tp
        total_fp += fp
        total_fn += fn
        processed_frames_count += 1

    # 5. 计算最终准确率 (Precision)
    # Precision = TP / (TP + FP)
    denominator = total_tp + total_fp
    precision = (total_tp / denominator) if denominator > 0 else 0.0

    # Recall = TP / (TP + FN)
    recall_denominator = total_tp + total_fn
    recall = (total_tp / recall_denominator) if recall_denominator > 0 else 0.0

    # F1 Score = 2 * (Precision * Recall) / (Precision + Recall)
    f1_denominator = precision + recall
    f1_score = (2 * precision * recall / f1_denominator) if f1_denominator > 0 else 0.0


    logging.info(f"--- 验收结果 (基于 {processed_frames_count} 个抽样帧) ---")
    logging.info(f"总计 True Positives (TP): {total_tp}")
    logging.info(f"总计 False Positives (FP): {total_fp}")
    logging.info(f"总计 False Negatives (FN): {total_fn}")
    logging.info(f"---")
    logging.info(f"计算出的精确率 (Precision = TP / (TP + FP)): {precision:.4f} ({precision * 100:.2f}%)")
    logging.info(f"计算出的召回率 (Recall = TP / (TP + FN)): {recall:.4f} ({recall * 100:.2f}%)")
    logging.info(f"计算出的 F1 Score: {f1_score:.4f}")
    logging.info(f"---")

    # 6. 判断是否达标
    met_target = precision >= target_accuracy
    logging.info(f"目标准确率 (Precision): {target_accuracy * 100:.2f}%")
    if met_target:
        logging.info(f"验收通过！计算出的精确率 ({precision * 100:.2f}%) 达到或超过目标。")
    else:
        logging.error(f"验收未通过！计算出的精确率 ({precision * 100:.2f}%) 低于目标。")

    end_time = time.time()
    logging.info(f"验收总耗时: {end_time - start_time:.2f} 秒。")
    logging.info(f"--- 验收流程结束 ---")





if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description="CVAT 实例分割标注数据验收脚本")
    # parser.add_argument("pred_xml", type=str, help="模型预测结果的 CVAT XML 文件路径")
    # parser.add_argument("gt_xml", type=str, help="人工标注的 Ground Truth CVAT XML 文件路径")
    # parser.add_argument("-s", "--sample-size", type=str, default="0.2",
    #                     help="抽样大小: 可以是 0 到 1 之间的小数 (比例) 或正整数 (绝对数量)。默认: '0.2' (20%)")
    # parser.add_argument("-iou", "--iou-threshold", type=float, default=0.5,
    #                     help="判定匹配的 IoU 阈值。默认: 0.5")
    # parser.add_argument("-t", "--target-accuracy", type=float, default=0.97,
    #                     help="目标准确率 (Precision) 要求 (0 到 1)。默认: 0.97")
    #
    # args = parser.parse_args()

    pred_xml = r'/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/review/annotations——1.xml'
    gt_xml = r'/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/review/annotations.xml'

    # 解析抽样大小
    sample_input = '0.2'
    try:
        if '.' in sample_input:
            sample_value = float(sample_input)
            if not (0 < sample_value <= 1):
                raise ValueError("比例必须在 (0, 1] 之间")
        else:
            sample_value = int(sample_input)
            if sample_value <= 0:
                raise ValueError("数量必须是正整数")
    except ValueError as e:
        logging.error(f"无效的 sample_size 参数 '{sample_input}': {e}")
        exit(1)

    pred_path = Path(pred_xml)
    gt_path = Path(gt_xml)

    if not pred_path.is_file():
         logging.error(f"预测 XML 文件不存在: {pred_path}")
         exit(1)
    if not gt_path.is_file():
        logging.error(f"Ground Truth XML 文件不存在: {gt_path}")
        exit(1)


    main(pred_path, gt_path, sample_value, 0.5, 0.97)