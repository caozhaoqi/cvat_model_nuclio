# -*- coding: utf-8 -*-
"""
Time:     2025/4/16 17:40
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     data_split_seg.py
date:     2025/4/16.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Time:     2025/4/16 (Adapted for Segmentation)
Author:   AI Assistant & User Input
Version:  V 1.0 (分割数据集划分)
File:     create_yolo_split_dataset_segmentation.py # <-- 文件名修改
@Desc    : Reads multiple source YOLO segmentation datasets located in subfolders.
          Each subfolder should contain 'images/train' and 'labels/train'.
          Finds the first 'data.yaml' to determine class names.
          Combines all data, shuffles, splits into train/val sets,
          and saves in the final YOLOv8 training format with prefixed filenames.
"""
import argparse
import shutil
from pathlib import Path
import yaml
import sys
import random
import traceback

# Define common image and label extensions
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
LABEL_EXTENSION = '.txt'

def read_and_process_yaml(yaml_path: Path):
    """Reads the YAML file, extracts class names (handling list/dict), and returns them."""
    class_names = None
    print(f"尝试从 YAML 读取类别名称: {yaml_path}")
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)
            names_value = data_config.get('names')
            nc_value = data_config.get('nc')

            if isinstance(names_value, list):
                print("  找到 'names' 为标准列表。")
                class_names = names_value
                if nc_value is not None and nc_value != len(class_names):
                    print(f"  警告: 源 YAML 中的 'nc' 值 ({nc_value}) 与 'names' 列表长度 ({len(class_names)}) 不匹配。将使用 'names' 的长度。")
            elif isinstance(names_value, dict):
                print("  找到 'names' 为字典。正在转换...")
                # (字典转列表的逻辑保持不变)
                extracted_names = {}
                for key, value in names_value.items():
                    try:
                        index = int(key)
                        if index < 0: continue
                        if not isinstance(value, str): continue
                        if index in extracted_names: continue
                        extracted_names[index] = value
                    except (ValueError, TypeError):
                        continue
                if not extracted_names:
                    print("  错误: 'names' 字典为空或不含有效的索引-名称对。")
                    return None
                sorted_indices = sorted(extracted_names.keys())
                expected_indices = list(range(len(sorted_indices)))
                if sorted_indices != expected_indices:
                    print(f"  警告: 'names' 字典中的类别索引 ({sorted_indices}) 未从0开始连续。")
                class_names = [extracted_names[i] for i in sorted_indices]
                print(f"  成功将字典转换为列表: {class_names}")
                if nc_value is not None and nc_value != len(class_names):
                    print(f"  警告: 源 YAML 中的 'nc' 值 ({nc_value}) 与转换后的 'names' 列表长度 ({len(class_names)}) 不匹配。将使用列表长度。")
            else:
                print(f"  错误: 在 {yaml_path} 中未找到 'names' 键，或其不是列表或字典。")
                return None

            if not class_names:
                print(f"  错误: 未能从 {yaml_path} 提取任何有效的类别名称。")
                return None

            print(f"  成功处理了 {len(class_names)} 个类别从 {yaml_path}。")
            return class_names

    except FileNotFoundError:
        print(f"  信息: YAML 文件未找到于 {yaml_path}。")
        return None
    except Exception as e:
        print(f"  错误：读取或处理 YAML {yaml_path} 时出错: {e}")
        traceback.print_exc()
        return None

def collect_image_label_pairs(source_images_dir: Path, source_labels_dir: Path, subfolder_name: str):
    """
    扫描特定子文件夹中的源目录，并收集有效的图像/标签对。
    使用子文件夹名称作为目标文件名的前缀。
    """
    print(f"正在扫描子文件夹 '{subfolder_name}':")
    print(f"  图像目录: {source_images_dir}")
    print(f"  标签目录: {source_labels_dir}")
    subfolder_items = []
    found_images = 0
    missing_labels = 0

    for img_path in source_images_dir.rglob('*'):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            found_images += 1
            relative_img_path = img_path.relative_to(source_images_dir)
            lbl_path = source_labels_dir / relative_img_path.with_suffix(LABEL_EXTENSION)

            if lbl_path.is_file():
                dst_base_name = f"{subfolder_name}_{img_path.name}" # 添加前缀避免冲突
                subfolder_items.append({
                    'src_img': img_path,
                    'src_lbl': lbl_path,
                    'dst_base_name': dst_base_name
                })
            else:
                print(f"    警告: 图像 {img_path.name} 缺少标签 (应位于 {lbl_path})")
                missing_labels += 1

    print(f"  '{subfolder_name}' 扫描完成: 找到 {found_images} 个图像。")
    print(f"  此子文件夹中的有效配对数: {len(subfolder_items)}")
    if missing_labels > 0:
        print(f"  因此子文件夹缺少标签而跳过的图像数: {missing_labels}")
    if not subfolder_items and found_images > 0:
         print(f"  警告: 在 '{subfolder_name}' 中找到图像但没有对应的标签。")

    return subfolder_items

def save_split_files(items, img_dir, lbl_dir):
    """将图像和标签文件保存到目标训练/验证目录。"""
    processed_count = 0
    error_count = 0
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        target_img_path = img_dir / item['dst_base_name']
        target_lbl_path = lbl_dir / Path(item['dst_base_name']).with_suffix(LABEL_EXTENSION)

        try:
            if target_img_path.exists() or target_lbl_path.exists():
                 print(f"  警告: 覆盖目标 {img_dir.parent.name} 中已存在的基名文件 {item['dst_base_name']}")
                 # 如果不想覆盖，取消下面两行的注释
                 # print(f"  跳过已存在的基名文件 {item['dst_base_name']}")
                 # continue

            shutil.copy2(str(item['src_img']), str(target_img_path))
            shutil.copy2(str(item['src_lbl']), str(target_lbl_path))
            processed_count += 1
        except Exception as e:
            print(f"  错误：保存文件对 {item['dst_base_name']} 时出错 (源文件: {item['src_img']}): {e}")
            error_count += 1
            if target_img_path.exists(): target_img_path.unlink(missing_ok=True)
            if target_lbl_path.exists(): target_lbl_path.unlink(missing_ok=True)

    print(f"  已保存 {processed_count} 个文件对到 {img_dir.parent.name} 目录。")
    if error_count > 0:
        print(f"  保存失败的文件对数量: {error_count}")
    return processed_count, error_count


def main():
    # parser = argparse.ArgumentParser(
    #     description="读取多个源 YOLO 分割数据集子文件夹，合并、分割并保存为 YOLOv8 格式。"
    # )
    # parser.add_argument(
    #     "source_directory",
    #     type=str,
    #     help="包含数据集子文件夹（如 'dataset1', 'dataset2'）的主目录路径，"
    #          "每个子文件夹应包含 'images/train' 和 'labels/train'。"
    # )
    # parser.add_argument(
    #     "output_directory",
    #     type=str,
    #     help="最终合并和分割后的数据集 (包含 train/, valid/, data.yaml) 的输出目录路径。"
    # )
    # parser.add_argument(
    #     "--train-ratio",
    #     type=float,
    #     default=0.8,
    #     help="合并数据中用于训练集的比例 (默认: 0.8)。"
    # )
    # parser.add_argument(
    #     "--seed",
    #     type=int,
    #     default=42,
    #     help="用于可复现的训练/验证集划分的随机种子 (默认: 42)。"
    # )
    # parser.add_argument(
    #     "--force-yaml",
    #     type=str,
    #     default=None,
    #     help="可选：指定一个特定的 data.yaml 文件路径用于获取类别名称，覆盖自动检测。"
    # )
    # args = parser.parse_args()
    source_directory = r'D:\train_model_pose\物体分割标注结果'
    output_directory =r'D:\train_model_pose\物体分割标注结果_1'

    source_dir = Path(source_directory)
    output_dir = Path(output_directory)
    train_ratio = 0.8
    random_seed = 42
    forced_yaml_path = None


    print("=" * 50)
    print("  YOLO 多分割数据集合并与划分脚本  ")
    print("=" * 50)
    print(f"主源目录: {source_dir}")
    print(f"输出目录:      {output_dir}")
    print(f"训练集比例:           {train_ratio}")
    print(f"随机种子:           {random_seed}")
    if forced_yaml_path:
        print(f"强制使用类别来源 YAML: {forced_yaml_path}")
    print("-" * 50)

    # --- 1. 验证源目录 ---
    if not source_dir.is_dir():
        print(f"错误: 源目录 '{source_dir}' 未找到或不是一个目录。")
        sys.exit(1)

    # --- 2. 初始化收集 ---
    all_items = []
    class_names = None
    found_yaml_source = None

    # --- 3. 处理强制指定的 YAML (如果提供) ---
    if forced_yaml_path:
        if not forced_yaml_path.is_file():
            print(f"错误: 强制指定的 YAML 文件 '{forced_yaml_path}' 未找到。")
            sys.exit(1)
        class_names = read_and_process_yaml(forced_yaml_path)
        if class_names is None:
            print(f"错误: 无法读取或处理强制指定的 YAML '{forced_yaml_path}'。退出。")
            sys.exit(1)
        found_yaml_source = forced_yaml_path
        print(f"成功从强制指定的 YAML 加载类别名称: {found_yaml_source}")

    # --- 4. 遍历子目录并收集数据 ---
    print("\n正在扫描源目录查找子文件夹...")
    potential_subdirs = [d for d in source_dir.iterdir() if d.is_dir()]
    if not potential_subdirs:
        print(f"错误: 在 '{source_dir}' 下未找到子目录。")
        sys.exit(1)

    processed_subdirs = 0
    for sub_dir in potential_subdirs:
        sub_dir_name = sub_dir.name
        sub_images_dir = sub_dir / 'images' / 'train'
        sub_labels_dir = sub_dir / 'labels' / 'train'
        sub_yaml_path = sub_dir / 'data.yaml'

        if sub_images_dir.is_dir() and sub_labels_dir.is_dir():
            processed_subdirs += 1
            print(f"\n处理有效子文件夹: {sub_dir_name}")

            # --- 4a. 查找类别名称 (如果尚未找到/强制指定) ---
            if class_names is None:
                if sub_yaml_path.is_file():
                    print(f"  找到潜在的 data.yaml: {sub_yaml_path}")
                    current_sub_classes = read_and_process_yaml(sub_yaml_path)
                    if current_sub_classes:
                        class_names = current_sub_classes
                        found_yaml_source = sub_yaml_path
                        print(f"  将使用 '{found_yaml_source}' 中的类别名称作为合并后数据集的类别。")
                    else:
                         print(f"  警告: 无法从 {sub_yaml_path} 读取有效的类别名称。将检查下一个子文件夹。")
                else:
                     print(f"  信息: 在此子文件夹 ({sub_dir_name}) 未找到 'data.yaml'。")

            # --- 4b. 收集图像/标签对 ---
            subfolder_items = collect_image_label_pairs(sub_images_dir, sub_labels_dir, sub_dir_name)
            if subfolder_items:
                all_items.extend(subfolder_items)

        else:
            print(f"\n跳过 '{sub_dir_name}': 缺少必需的 'images/train' 或 'labels/train' 目录。")

    print("-" * 50)
    print(f"完成子文件夹扫描。处理了 {processed_subdirs} 个有效的子目录。")

    # --- 5. 最终检查 ---
    if class_names is None:
        print("\n错误: 无法确定类别名称。")
        if not forced_yaml_path:
            print("  在任何已处理的子文件夹中均未找到包含有效 'names' 的 'data.yaml'。")
            print("  请考虑在其中一个子文件夹中放置有效的 'data.yaml' 或使用 --force-yaml 参数。")
        else:
             print(f"  无法从指定的 --force-yaml 文件加载类别名称: {forced_yaml_path}")
        sys.exit(1)

    if not all_items:
        print("\n错误: 未从任何子文件夹收集到有效的图像/标签对。无法创建数据集。")
        sys.exit(1)

    print(f"\n从所有子文件夹共收集到 {len(all_items)} 个图像/标签对。")
    print(f"使用由以下文件定义的 {len(class_names)} 个类别名称: {found_yaml_source}")

    # --- 6. 打乱并分割数据 ---
    print(f"\n使用种子 {random_seed} 打乱 {len(all_items)} 个项目...")
    random.seed(random_seed)
    random.shuffle(all_items)

    split_idx = int(len(all_items) * train_ratio)
    train_items = all_items[:split_idx]
    valid_items = all_items[split_idx:]

    print(f"分割合并后的数据:")
    print(f"  训练集大小: {len(train_items)}")
    print(f"  验证集大小: {len(valid_items)}")

    # --- 7. 创建输出目录 ---
    train_img_dir = output_dir / 'train' / 'images'
    train_lbl_dir = output_dir / 'train' / 'labels'
    valid_img_dir = output_dir / 'valid' / 'images'
    valid_lbl_dir = output_dir / 'valid' / 'labels'

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n确保输出目录存在: {output_dir}")
    except OSError as e:
        print(f"错误: 无法创建输出目录 '{output_dir}': {e}")
        sys.exit(1)

    # --- 8. 保存分割文件 ---
    print("\n正在保存训练文件...")
    train_processed, train_errors = save_split_files(train_items, train_img_dir, train_lbl_dir)

    print("\n正在保存验证文件...")
    valid_processed, valid_errors = save_split_files(valid_items, valid_img_dir, valid_lbl_dir)

    total_processed = train_processed + valid_processed
    total_errors = train_errors + valid_errors

    if total_processed == 0 and total_errors == 0 and len(all_items) > 0:
        print("\n警告: 未保存任何文件。请检查写入权限或潜在的覆盖问题。")
    elif total_errors > 0:
        print(f"\n警告: 文件保存过程中发生 {total_errors} 个错误。")

    # --- 9. 生成最终 data.yaml ---
    print("\n正在生成最终的 data.yaml...")

    final_yaml_data = {
        'path': str(output_dir.resolve()),
        'train': str(Path('train') / 'images'), # 推荐使用相对路径
        'val': str(Path('valid') / 'images'),   # 推荐使用相对路径
        'nc': len(class_names),
        'names': class_names,
        # *** 移除了 kpt_shape ***
    }

    final_yaml_path = output_dir / 'data.yaml'
    try:
        with open(final_yaml_path, 'w', encoding='utf-8') as f:
            # 使用 sort_keys=False 保持 train/val 在 nc/names 之前
            yaml.dump(final_yaml_data, f, default_flow_style=None, sort_keys=False, allow_unicode=True)
        print(f"  成功生成 {final_yaml_path}")
    except Exception as e:
        print(f"  生成 {final_yaml_path} 时出错: {e}")

    # --- 10. 最终总结 ---
    print("\n" + "=" * 50)
    print("   多分割数据集处理完成!   ")
    print("=" * 50)
    print(f"输出目录: {output_dir}")
    print(f"收集到的文件对总数: {len(all_items)}")
    print(f"保存的文件对总数: {total_processed} (训练: {train_processed}, 验证: {valid_processed})")
    if total_errors > 0: print(f"保存失败的文件对数: {total_errors}")
    print(f"类别名称来源: {found_yaml_source}")
    print(f"最终类别 ({final_yaml_data['nc']}): {final_yaml_data['names']}")
    # *** 移除了 kpt_shape 的打印 ***
    print(f"请检查 '{final_yaml_path.name}' 文件以获取最终数据集配置。")
    print("=" * 50)

if __name__ == "__main__":
    main()

