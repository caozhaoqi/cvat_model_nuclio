# -*- coding: utf-8 -*-
"""
Time:     2025/4/16 (Adapted for Segmentation)
Author:   ZhaoQi Cao(czq) & AI Assistant
Version:  V 1.0 (分割训练脚本)
File:     train_yolov8_segmentation.py # <-- 文件名修改
Describe: Training script for YOLOv8 Instance Segmentation models (e.g., yolov8x-seg.pt)
          Automatically selects GPU if available, otherwise uses CPU.
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）

Installation:
-------------
# 1. Install Ultralytics YOLOv8 (if not already done)
pip install ultralytics

# 2. Install PyTorch with CUDA support (as before, ensure compatibility)
#    Verify PyTorch installation: python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
-------------
"""
import torch
from ultralytics import YOLO
import os
import traceback # For detailed error printing

# ==============================================
#           CONFIGURATION PARAMETERS
# ==============================================

# --- Dataset Configuration ---
# !! IMPORTANT: Replace with the ABSOLUTE or correct RELATIVE path to your SEGMENTATION data.yaml file !!
#    This YAML file should point to your segmentation labels (polygon coordinates).
DATA_YAML_PATH = r'/path/to/your/segmentation_dataset/data.yaml' # <-- !!! 修改为你的分割数据集 YAML 路径 !!!

# --- Model Configuration ---
# *** 修改点: 加载分割模型 ***
MODEL_TO_LOAD = 'yolov8x-seg.pt' # Load a segmentation pre-trained model (n, s, m, l, x)

# --- Training Hyperparameters ---
NUM_EPOCHS = 100            # 训练轮数
BATCH_SIZE_GPU = 8          # *** 注意: 分割模型通常需要更多显存，可能需要减小 Batch Size ***
                            # (根据你的 VRAM 调整: 2, 4, 8, 16...)
BATCH_SIZE_CPU = 2          # CPU 的 Batch Size (保持较小)
IMAGE_SIZE = 640            # 输入图像尺寸 (e.g., 640, 1280)
NUM_WORKERS_GPU = 4         # GPU 数据加载进程数 (根据 CPU 核数调整)
NUM_WORKERS_CPU = 1         # CPU 数据加载进程数
LEARNING_RATE = 0.01        # 初始学习率 (YOLO 默认通常不错)
OPTIMIZER = 'AdamW'         # 优化器 ('SGD', 'Adam', 'AdamW' 等)
USE_AMP = True              # 使用自动混合精度 (在兼容 GPU 上加速训练，减少 VRAM 占用) - 如果遇到问题设为 False
PATIENCE = 20               # 早停: 无改进时等待的轮数

# --- Output Configuration ---
# *** 修改点: 项目/运行名称 ***
PROJECT_NAME = 'runs/train_segmentation' # 保存结果的基础目录
RUN_NAME = 'exp_seg_yolov8x'             # 本次训练运行的特定名称
CACHE_DATA = False          # 是否缓存数据到 RAM/磁盘 (True = 如果 RAM/磁盘足够快则更快, False = 更安全)

# ==============================================
#              MAIN TRAINING SCRIPT
# ==============================================
if __name__ == '__main__':

    print("=" * 50)
    print("     YOLOv8 Instance Segmentation Training Script") # <-- 标题修改
    print("=" * 50)

    # --- 1. 验证 CUDA 可用性 & 设置设备 ---
    if torch.cuda.is_available():
        try:
            device_index = 0
            print(f"找到 CUDA! 使用 GPU: {torch.cuda.get_device_name(device_index)}")
            device_to_use = device_index
            batch_size = BATCH_SIZE_GPU
            num_workers = NUM_WORKERS_GPU
            amp_enabled = USE_AMP
            print(f"  - 使用 Batch Size: {batch_size}")
            print(f"  - 使用 Workers: {num_workers}")
            print(f"  - 自动混合精度 (AMP): {'启用' if amp_enabled else '禁用'}")
        except Exception as e:
            print(f"警告: 检测到 CUDA, 但无法访问 GPU 属性: {e}")
            print("将回退到 CPU。请检查驱动/CUDA 工具包安装。")
            device_to_use = 'cpu'
            batch_size = BATCH_SIZE_CPU
            num_workers = NUM_WORKERS_CPU
            amp_enabled = False
            print(f"  - 使用 Batch Size: {batch_size}")
            print(f"  - 使用 Workers: {num_workers}")
            print("  - 自动混合精度 (AMP): 禁用 (CPU)")
    else:
        print("未找到 CUDA。将在 CPU 上进行训练。")
        print("注意: CPU 训练比 GPU 慢得多。")
        device_to_use = 'cpu'
        batch_size = BATCH_SIZE_CPU
        num_workers = NUM_WORKERS_CPU
        amp_enabled = False
        print(f"  - 使用 Batch Size: {batch_size}")
        print(f"  - 使用 Workers: {num_workers}")
        print("  - 自动混合精度 (AMP): 禁用 (CPU)")

    # --- 2. 验证数据 YAML 路径 ---
    if not os.path.exists(DATA_YAML_PATH):
        print("-" * 50)
        print(f"严重错误: data.yaml 文件未在以下路径找到: {DATA_YAML_PATH}")
        print("请更新脚本中的 'DATA_YAML_PATH' 变量。")
        print("-" * 50)
        exit()

    # --- 3. 加载模型 ---
    print("-" * 50)
    print(f"加载基础模型: {MODEL_TO_LOAD}")
    try:
        # *** 修改点: 确保加载的是分割模型 ***
        model = YOLO(MODEL_TO_LOAD) # 会自动下载（如果本地没有）
        print("模型加载成功。")
    except Exception as e:
        print(f"错误: 加载模型 '{MODEL_TO_LOAD}' 失败: {e}")
        print("请检查模型名称是否正确，以及是否有网络连接用于下载。")
        print("-" * 50)
        exit()

    # --- 4. 开始训练 ---
    print("-" * 50)
    print("开始训练...")
    print(f"  - 数据集配置: {DATA_YAML_PATH}")
    print(f"  - 训练轮数: {NUM_EPOCHS}")
    print(f"  - 图像尺寸: {IMAGE_SIZE}")
    print(f"  - 设备: {device_to_use}")
    print(f"  - 项目输出: {PROJECT_NAME}")
    print(f"  - 运行名称: {RUN_NAME}")
    print(f"  - 缓存数据: {CACHE_DATA}")
    print(f"  - 早停耐心值: {PATIENCE}")
    print("-" * 50)

    try:
        # *** 修改点: model.train() 参数可能无需改变，YOLOv8 会根据模型类型自动处理 ***
        #     但要确保 data.yaml 指向的是分割数据集
        results = model.train(
            data=DATA_YAML_PATH,    # 必须是分割数据集的 YAML
            epochs=NUM_EPOCHS,
            batch=batch_size,
            imgsz=IMAGE_SIZE,
            device=device_to_use,
            workers=num_workers,
            project=PROJECT_NAME,   # 使用新的项目名
            name=RUN_NAME,          # 使用新的运行名
            exist_ok=False,
            patience=PATIENCE,
            optimizer=OPTIMIZER,
            lr0=LEARNING_RATE,
            amp=amp_enabled,
            cache=CACHE_DATA,
            # 可以根据需要添加其他超参数
        )
        print("-" * 50)
        print("训练成功结束!")
        output_dir = os.path.join(PROJECT_NAME, RUN_NAME)
        print(f"结果、日志和训练好的权重保存在: {output_dir}")
        print("-" * 50)

    except torch.cuda.OutOfMemoryError:
        print("-" * 50)
        print("错误: CUDA 显存不足!")
        print(f"你的 GPU 在 batch size 为 {batch_size} 时显存耗尽。")
        print("建议:")
        print(f"  1. 在脚本中减小 'BATCH_SIZE_GPU' (例如, 尝试 {batch_size // 2})。")
        print(f"  2. 减小 'IMAGE_SIZE' (例如, 尝试 {IMAGE_SIZE // 2})。")
        print("  3. 尝试更小的模型变体 (例如, yolov8m-seg, yolov8s-seg)。")
        print("  4. 如果之前没启用，设置 USE_AMP = True (有时有帮助)。")
        print("  5. 关闭其他占用 GPU 显存的应用程序。")
        print("-" * 50)

    except FileNotFoundError as e:
        print("-" * 50)
        print(f"错误: 训练过程中文件未找到: {e}")
        print("常见原因:")
        print("  1. 你的 data.yaml 文件中指定的路径 ('path', 'train', 'val') 不正确。")
        print("     YAML 中的路径应该是相对于 YAML 文件位置的相对路径，或者是绝对路径。")
        print(f"  2. 数据集目录结构与 data.yaml 中的描述不符。")
        print(f"  3. 文件权限问题。")
        print(f"请确保 YAML 文件 ({DATA_YAML_PATH}) 中的路径正确且可访问。")
        print("-" * 50)
        traceback.print_exc()

    except Exception as e:
        print("-" * 50)
        print(f"训练过程中发生意外错误: {e}")
        print("错误详情:")
        traceback.print_exc()
        print("-" * 50)

    print("脚本执行完毕。")