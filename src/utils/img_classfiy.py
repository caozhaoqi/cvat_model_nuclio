# -*- coding: utf-8 -*-
"""
Time:     2025/4/17 15:43
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     img_classfiy.py
date:     2025/4/17.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import os
import shutil
from ultralytics import YOLO
import io
from PIL import Image

def classify_and_organize_images(input_dir, output_root_dir, model_path='yolov8n-cls.pt'):
    """
    使用 YOLOv8-cls 模型预测指定目录中所有图片的类别，
    并将图片复制到以类别命名的子目录中，并记录分类结果。

    Args:
        input_dir (str):  输入图片所在的目录路径。
        output_root_dir (str): 输出类别目录的根目录路径。
        model_path (str, optional): YOLOv8-cls 模型文件路径 (.pt).
                                    默认为 'yolov8n-cls.pt' (YOLOv8 Nano 分类模型).
    """

    # 1. 加载 YOLOv8-cls 分类模型
    try:
        model = YOLO(model_path)
        print(f"成功加载 YOLOv8-cls 模型: {model_path}")
    except Exception as e:
        print(f"加载模型失败: {model_path}")
        print(f"错误信息: {e}")
        return

    # 2. 遍历输入目录中的所有文件
    image_files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]

    if not image_files:
        print(f"在目录 '{input_dir}' 中未找到任何图片文件。")
        return

    print(f"开始处理目录 '{input_dir}' 中的 {len(image_files)} 张图片...")

    # 记录分类结果
    log_records = []

    for image_file in image_files:
        image_path = os.path.join(input_dir, image_file)

        try:
            # 3. 使用 YOLOv8-cls 模型进行预测
            results = model.predict(image_path)

            # 获取预测结果 (分类模型通常只有一个 result 对象)
            result = results[0]
            probs = result.probs  # 获取 Probs 对象

            # 使用 'top1' 和 'top1conf' 属性来获取 Top-1 预测
            class_index = probs.top1  # 获取 Top-1 类别索引 (直接使用 .top1, 不需要 .item())
            # confidence = probs.top1conf.item()  # 获取 Top-1 类别的置信度 (仍然需要 .item() to convert tensor to float)
            predicted_class_name = model.names[class_index]  # 获取类别名称

            # 4. 构建输出目录路径 (以类别名称命名)
            output_class_dir = os.path.join(output_root_dir, predicted_class_name)

            # 5. 创建类别目录 (如果不存在)
            os.makedirs(output_class_dir, exist_ok=True)

            # 6. 构建目标文件路径
            output_image_path = os.path.join(output_class_dir, image_file)

            # 7. 复制图片到相应的类别目录
            shutil.copy2(image_path, output_image_path) # 使用 copy2 保留元数据

            # 8. 记录分类结果
            log_record = f"图片: {image_file},  预测类别: {predicted_class_name}"
            log_records.append(log_record)
            print(log_record)

        except Exception as e:
            error_record = f"处理图片 {image_file} 时发生错误: {e}"
            log_records.append(error_record)
            print(error_record)

    # 9. 输出完成信息和记录
    print(f"\n所有图片处理完成。")
    print(f"分类结果记录:")
    for record in log_records:
        print(record)
    print(f"\n图片已复制到目录: '{output_root_dir}' 下的相应类别子目录中。")


if __name__ == "__main__":
    input_directory = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/utils/data"  #  <---  替换为你的输入图片目录
    output_directory_root = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/utils/data——1" #  <--- 替换为你希望的输出根目录
    yolov8_cls_model = '/Users/zg/Downloads/yolo11x-cls.pt' # <---  替换为你希望使用的 YOLOv8-cls 模型 (n/s/m/l/x-cls.pt)

    # 确保输入目录存在
    if not os.path.exists(input_directory):
        print(f"错误: 输入目录 '{input_directory}' 不存在，请创建该目录并将图片放入其中。")
        os.makedirs(input_directory, exist_ok=True) # 为了方便，如果不存在则创建
    else:
        classify_and_organize_images(input_directory, output_directory_root, yolov8_cls_model)

    print("\n程序执行完毕。")