"""
Time:     2025/4/11 10:46
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     dataset_split_pose.py
date:     2025/4/11.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/10 15:12
# @Author  : CUI liuliu
# @File    : dataset_split0.2.py
import os
import random
import shutil
from pathlib import Path
import yaml

# --- 配置 ---
# 包含多个YOLO数据集的根目录（每个子目录是一个完整的YOLO数据集）
multi_dataset_root = Path(r'/Users/zg/Downloads/ykk_keypoint').resolve()

# 输出目录
output_root = Path(r'/Users/zg/Downloads/ykk_keypoint_result').resolve()

train_ratio = 0.8
random_seed = 42
# ------------

# 设置随机种子
if random_seed is not None:
    random.seed(random_seed)


def collect_datasets(root_dir):
    """收集所有有效的YOLO数据集目录"""
    datasets = []
    for subdir in root_dir.iterdir():
        if subdir.is_dir():
            obj_train_data = subdir / 'obj_train_data'
            names_file = subdir / 'obj.names'

            if obj_train_data.exists() and names_file.exists():
                datasets.append({
                    'path': subdir,
                    'obj_train_data': obj_train_data,
                    'names_file': names_file
                })
    return datasets


def merge_classes(datasets):
    """合并所有数据集的类别并生成全局映射"""
    all_classes = []
    class_maps = []

    # 第一次遍历：收集所有唯一类别
    for ds in datasets:
        try:
            # 明确指定使用UTF-8编码
            with open(ds['names_file'], 'r', encoding='utf-8') as f:
                ds_classes = [line.strip() for line in f if line.strip()]
        except UnicodeDecodeError:
            # 如果UTF-8失败，尝试使用其他编码
            try:
                with open(ds['names_file'], 'r', encoding='gbk') as f:
                    ds_classes = [line.strip() for line in f if line.strip()]
            except Exception as e:
                print(f"无法读取文件 {ds['names_file']}: {str(e)}")
                continue

        ds_map = {}
        for cls in ds_classes:
            if cls not in all_classes:
                all_classes.append(cls)
            ds_map[cls] = all_classes.index(cls)

        class_maps.append({
            'original': ds_classes,
            'mapping': ds_map
        })

    return all_classes, class_maps


def process_dataset(dataset, class_map, all_image_paths, all_label_data):
    """处理单个数据集，收集图像和转换后的标签"""
    # 收集图像文件
    image_patterns = ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']
    image_paths = []
    for pattern in image_patterns:
        image_paths.extend(list(dataset['obj_train_data'].rglob(pattern)))

    # 遍历所有图像
    for img_path in image_paths:
        # 生成对应标签路径
        lbl_path = img_path.with_suffix('.txt')

        if not lbl_path.exists():
            continue

        # 生成唯一文件名（防止不同数据集同名冲突）
        unique_prefix = f"{dataset['path'].name}_"
        new_img_name = unique_prefix + img_path.name
        new_lbl_name = unique_prefix + lbl_path.name

        # 读取并转换标签
        with open(lbl_path, 'r') as f:
            lines = []
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                # 转换类别ID
                original_id = int(parts[0])
                original_cls = dataset['original_classes'][original_id]
                new_id = class_map['mapping'][original_cls]

                parts[0] = str(new_id)
                lines.append(' '.join(parts))

        # 存储数据
        all_image_paths.append({
            'src': img_path,
            'dst_name': new_img_name
        })
        all_label_data.append({
            'name': new_lbl_name,
            'content': '\n'.join(lines)
        })


def save_files(items, img_dir, lbl_dir):
    """保存文件并跳过已存在的文件"""
    processed = 0
    skipped = 0

    for img_info, lbl_info in zip(items[0], items[1]):
        target_img = img_dir / img_info['dst_name']
        target_lbl = lbl_dir / lbl_info['name']

        # 如果任意文件已存在则跳过
        if target_img.exists() or target_lbl.exists():
            skipped += 1
            continue

        try:
            # 复制图像
            shutil.copy2(
                str(img_info['src']),
                str(target_img)
            )
            # 写入标签
            with open(target_lbl, 'w', encoding='utf-8') as f:  # 添加编码
                f.write(lbl_info['content'])
            processed += 1
        except Exception as e:
            print(f"处理文件 {img_info['dst_name']} 失败: {str(e)}")
            skipped += 1

    return processed, skipped

def main():
    # 收集所有有效数据集
    datasets = collect_datasets(multi_dataset_root)
    if not datasets:
        print("未找到有效数据集！")
        return

    # 合并类别并生成映射
    all_classes, class_maps = merge_classes(datasets)
    print(f"合并后总类别数: {len(all_classes)}")
    print("类别列表:", all_classes)

    # 为每个数据集添加原始类别列表
    for i, ds in enumerate(datasets):
        with open(ds['names_file'], 'r', encoding='utf-8') as f:
            ds['original_classes'] = [line.strip() for line in f if line.strip()]
        ds['class_map'] = class_maps[i]

    # 收集所有图像和标签数据
    all_image_paths = []  # 存储图像路径和转换后的文件名
    all_label_data = []  # 存储标签内容和文件名

    for ds in datasets:
        process_dataset(ds, ds['class_map'], all_image_paths, all_label_data)

    # 打乱数据顺序
    combined = list(zip(all_image_paths, all_label_data))
    random.shuffle(combined)
    all_image_paths, all_label_data = zip(*combined)

    # 划分训练集和验证集
    split_idx = int(len(all_image_paths) * train_ratio)
    train_images = all_image_paths[:split_idx]
    valid_images = all_image_paths[split_idx:]
    train_labels = all_label_data[:split_idx]
    valid_labels = all_label_data[split_idx:]

    # 创建输出目录
    (output_root / 'train' / 'images').mkdir(parents=True, exist_ok=True)
    (output_root / 'train' / 'labels').mkdir(parents=True, exist_ok=True)
    (output_root / 'valid' / 'images').mkdir(parents=True, exist_ok=True)
    (output_root / 'valid' / 'labels').mkdir(parents=True, exist_ok=True)

    # 保存文件函数
    # def save_files(items, img_dir, lbl_dir):
    #     for img_info, lbl_info in zip(items[0], items[1]):
    #         # 保存图像
    #         shutil.copy2(
    #             str(img_info['src']),
    #             str(img_dir / img_info['dst_name'])
    #         )
    #         # 保存标签
    #         with open(lbl_dir / lbl_info['name'], 'w') as f:
    #             f.write(lbl_info['content'])

    # 保存训练集并获取统计
    train_processed, train_skipped = save_files(
        (train_images, train_labels),
        output_root / 'train' / 'images',
        output_root / 'train' / 'labels'
    )

    # 保存验证集并获取统计
    valid_processed, valid_skipped = save_files(
        (valid_images, valid_labels),
        output_root / 'valid' / 'images',
        output_root / 'valid' / 'labels'
    )

    # 添加统计输出
    total_processed = train_processed + valid_processed
    total_skipped = train_skipped + valid_skipped

    print(f"\n数据集合并完成！输出目录：{output_root}")
    print(f"新增文件: {total_processed} 个")
    print(f"跳过已存在文件: {total_skipped} 个")

    # 如果全部跳过则显示提示
    if total_processed == 0 and total_skipped > 0:
        print("\n提示：输出目录已包含所有文件，没有新增数据。"
              "如需重新生成，请先清空输出目录！")

    # 生成data.yaml
    yaml_data = {
        'path': str(output_root.resolve()),
        'train': 'train/images',
        'val': 'valid/images',
        'nc': len(all_classes),
        'names': all_classes
    }

    with open(output_root / 'data.yaml', 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False)

    print(f"\n数据集合并完成！输出目录：{output_root}")


if __name__ == '__main__':
    main()

