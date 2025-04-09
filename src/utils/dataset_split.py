# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 11:41
Author:   ZhaoQi Cao(czq)
Version:  V 1.2 (修复 train.txt 路径问题)
File:     dataset_split.py
date:     2025/4/10
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import os
import random
import shutil
from pathlib import Path
import yaml  # 需要安装 PyYAML: pip install pyyaml

# --- 配置 ---
# ！！修改这里为你解压后的 CVAT 导出数据集的根目录！！
# 使用 Path 对象处理路径
dataset_root = Path(r'/Users/zg/Downloads/task_13').resolve() # <<--- 修改这里，并确保是绝对路径

# ！！指定你想要创建的新数据集根目录（如果想分开存放）！！
# 如果设为 None，则在原 dataset_root 下创建 train/valid 目录
# 使用 Path 对象处理路径
output_root = dataset_root # <<--- 可以修改为新的路径，例如 Path('./yolov8_dataset').resolve()

# 使用 Path 对象定义源路径
source_data_dir = dataset_root / 'obj_train_data' # 包含图像和标签的源文件夹
obj_names_file = dataset_root / 'obj.names'       # 类别名称文件
train_txt_file = dataset_root / 'train.txt'       # 原始图像列表文件

train_ratio = 0.8  # 训练集比例 (例如 0.8 表示 80%)
random_seed = 42   # 设置随机种子以保证每次划分结果一致 (可选)
# ------------

# 设置随机种子
if random_seed:
    random.seed(random_seed)

# --- 检查输入文件/目录是否存在 ---
if not dataset_root.is_dir():
    print(f"错误：数据集根目录不存在: {dataset_root}")
    exit()
if not source_data_dir.is_dir():
    print(f"错误：源数据目录不存在: {source_data_dir}")
    exit()
if not obj_names_file.is_file():
    print(f"错误：类别文件不存在: {obj_names_file}")
    exit()

image_paths_from_txt = None
if not train_txt_file.is_file():
    print(f"警告：原始 train.txt 文件不存在: {train_txt_file}")
    print("将尝试直接扫描源数据目录中的图像文件...")
else:
    # --- 从 train.txt 读取图像路径 ---
    try:
        print(f"正在从 {train_txt_file} 读取图像路径...")
        with open(train_txt_file, 'r') as f:
            # 读取原始路径行
            raw_paths = [line.strip() for line in f if line.strip()]

        image_paths_from_txt = []
        print("正在验证 train.txt 中的图像路径...")
        processed_raw_paths_count = 0 # 计数器
        for raw_path in raw_paths:
            processed_raw_paths_count += 1
            # --- 修复逻辑开始 ---
            # 1. 提取文件名 (例如 'frame_000000.png')
            filename = Path(raw_path).name
            # 2. 构建预期应该存在的路径 (在已知的 source_data_dir 下)
            #    使用 resolve() 确保是绝对路径
            expected_path = (source_data_dir / filename).resolve()
            # --- 修复逻辑结束 ---

            # 3. 验证这个构建出的预期路径是否存在
            if expected_path.is_file():
                image_paths_from_txt.append(expected_path) # 添加 *正确且存在的* 路径
            else:
                # 打印更具体的警告，显示原始行和尝试查找的位置
                print(f"警告：在 {source_data_dir} 中找不到 train.txt 行 '{raw_path}' 对应的文件 '{filename}' (预期路径: {expected_path})，将跳过。")

        print(f"从 {train_txt_file} 原始读取 {len(raw_paths)} 行。")
        if not image_paths_from_txt:
             # 如果修正后仍然没有有效路径，则触发后备扫描
             raise ValueError("train.txt 文件中没有找到任何有效且存在的图像文件。")
        print(f"验证后，有效图像路径数量: {len(image_paths_from_txt)}")

    except Exception as e:
        print(f"处理 train.txt 时出错: {e}")
        print("将尝试直接扫描源数据目录中的图像文件...")
        image_paths_from_txt = None

# --- 如果无法从 train.txt 读取或验证失败，则扫描目录 ---
if image_paths_from_txt is None:
    print(f"正在扫描目录 {source_data_dir} 中的图像文件...")
    # 直接使用 source_data_dir (已经是 Path 对象)
    image_paths_from_dir = list(source_data_dir.glob('*.jpg')) + \
                           list(source_data_dir.glob('*.png')) + \
                           list(source_data_dir.glob('*.jpeg'))
    if not image_paths_from_dir:
        print(f"错误：在 {source_data_dir} 中未找到任何图像文件。")
        exit()
    # 确保路径是绝对路径
    image_paths = [p.resolve() for p in image_paths_from_dir]
    print(f"在目录中找到 {len(image_paths)} 个图像文件。")
else:
    # 如果从 train.txt 成功读取并验证了路径，则使用这个列表
    image_paths = image_paths_from_txt

# 在继续之前，最终检查 image_paths 是否为空
if not image_paths:
    print("错误：未能收集到任何有效的图像路径来继续处理。")
    exit()

# --- 读取类别名称 ---
try:
    with open(obj_names_file, 'r') as f:
        class_names = [line.strip() for line in f if line.strip()]
    num_classes = len(class_names)
    if num_classes == 0:
        print(f"错误：类别文件 {obj_names_file} 为空。")
        exit()
    print(f"读取到 {num_classes} 个类别: {class_names}")
except Exception as e:
    print(f"读取类别文件 {obj_names_file} 时出错: {e}")
    exit()

# --- 创建输出目录 ---
# 确保 output_root 是 Path 对象
if not isinstance(output_root, Path):
    output_root = Path(output_root).resolve()

# 使用 Path 对象定义目标目录
train_img_dir = output_root / 'train' / 'images'
train_lbl_dir = output_root / 'train' / 'labels'
valid_img_dir = output_root / 'valid' / 'images'
valid_lbl_dir = output_root / 'valid' / 'labels'

# exist_ok=True 避免目录已存在时报错
train_img_dir.mkdir(parents=True, exist_ok=True)
train_lbl_dir.mkdir(parents=True, exist_ok=True)
valid_img_dir.mkdir(parents=True, exist_ok=True)
valid_lbl_dir.mkdir(parents=True, exist_ok=True)

# --- 划分数据集 ---
# 打乱图像路径列表 (Path 对象列表)
random.shuffle(image_paths)

# 计算训练集和验证集的分割点
split_index = int(len(image_paths) * train_ratio)
train_image_paths = image_paths[:split_index]
valid_image_paths = image_paths[split_index:]

print("-" * 30)
print(f"总有效图像数: {len(image_paths)}")
print(f"划分后训练集图像数: {len(train_image_paths)}")
print(f"划分后验证集图像数: {len(valid_image_paths)}")
print("-" * 30)

# --- 复制或移动文件函数 ---
# copy_mode=True 复制文件, copy_mode=False 移动文件
copy_mode = True # 建议使用复制以保留原始数据

def process_files(source_img_paths, target_img_dir, target_lbl_dir, copy=True):
    """将源图像和对应的标签文件复制或移动到目标目录"""
    processed_count = 0
    for img_path in source_img_paths: # img_path 是 Path 对象
        # 构建对应的标签文件路径 (.txt)，标签文件在源目录 source_data_dir 下
        # 使用 img_path.stem 获取不带扩展名的文件名
        lbl_path = source_data_dir / (img_path.stem + '.txt')

        # 检查图像和标签文件是否存在
        # 图像路径 img_path 已经验证过存在
        if lbl_path.is_file():
            # 目标路径
            target_img_path = target_img_dir / img_path.name
            target_lbl_path = target_lbl_dir / lbl_path.name
            try:
                if copy:
                    shutil.copy2(str(img_path), str(target_img_path)) # copy2 接收字符串路径
                    shutil.copy2(str(lbl_path), str(target_lbl_path))
                else:
                    shutil.move(str(img_path), str(target_img_path)) # move 接收字符串路径
                    shutil.move(str(lbl_path), str(target_lbl_path))
                processed_count += 1
            except Exception as e:
                print(f"处理文件 {img_path.name} 时出错: {e}")
        else:
            # 图像文件应该存在，因为我们是从验证过的列表处理的
            # if not img_path.is_file():
            #      print(f"警告：找不到图像文件 {img_path}，跳过。")
            print(f"警告：找不到对应的标签文件 {lbl_path}，跳过图像 {img_path.name}。")
    return processed_count

# --- 执行文件处理 ---
print(f"正在{'复制' if copy_mode else '移动'}训练集文件...")
train_processed = process_files(train_image_paths, train_img_dir, train_lbl_dir, copy=copy_mode)
print(f"成功处理 {train_processed} 个训练集文件对。")

print(f"正在{'复制' if copy_mode else '移动'}验证集文件...")
valid_processed = process_files(valid_image_paths, valid_img_dir, valid_lbl_dir, copy=copy_mode)
print(f"成功处理 {valid_processed} 个验证集文件对。")

# --- 生成 data.yaml 文件 ---
yaml_path = output_root / 'data.yaml'

# 使用相对于 output_root 的路径
yaml_data = {
    # 使用 resolve() 获取绝对路径字符串
    'path': str(output_root.resolve()),
    # 相对路径指向新创建的目录
    'train': 'train/images',
    'val': 'valid/images',
    # 'test': 'test/images', # 如果有测试集
    'nc': num_classes,
    'names': class_names
}

try:
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False, default_flow_style=False) # default_flow_style=False 更好看
    print("-" * 30)
    print(f"data.yaml 文件已生成: {yaml_path}")
    print("内容:")
    print(yaml.dump(yaml_data, sort_keys=False, default_flow_style=False))
    print("-" * 30)
    print("数据集划分完成！")
except Exception as e:
    print(f"生成 data.yaml 文件时出错: {e}")