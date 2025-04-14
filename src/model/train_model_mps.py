# -*- coding: utf-8 -*-
"""
Time:     2025/4/14 15:21
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     train_model_mps.py
date:     2025/4/14.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
File:     train_model_mps_attempt.py
Describe: Attempting YOLOv8-Pose training on Apple Silicon (M-Series) using MPS.
"""
import torch
import platform
from ultralytics import YOLO
import os
import traceback

# ==============================================
#           CONFIGURATION PARAMETERS
# ==============================================
# --- Dataset ---
DATA_YAML_PATH = r'/Users/mac5/Desktop/model_train/ykk_keypoint_1/data.yaml' # 你的 YAML 路径

# --- Model ---
# 使用你报告的 X 模型，但如果遇到问题，可以尝试换成 S 模型测试
MODEL_TO_LOAD = 'yolov8x-pose.pt'

# --- Training Hyperparameters ---
# ！！！在 MPS 上开始时使用保守的设置 ！！！
NUM_EPOCHS = 50
BATCH_SIZE_MPS = 8          # <--- 尝试从较小的值开始 (例如 4 或 8)
BATCH_SIZE_CPU = 4
IMAGE_SIZE = 640
NUM_WORKERS_MPS = 0         # <--- 尝试从 0 或 1 开始，避免多进程问题
NUM_WORKERS_CPU = 1
LEARNING_RATE = 0.01
OPTIMIZER = 'AdamW'
USE_AMP = False             # <--- 在 MPS 上先尝试禁用 AMP，如果能跑通再尝试开启
PATIENCE = 10

# --- Output ---
PROJECT_NAME = 'runs/train_mps_attempt'
RUN_NAME = f'exp_{MODEL_TO_LOAD.split(".")[0]}'

# ==============================================
#              MAIN TRAINING SCRIPT
# ==============================================
if __name__ == '__main__':

    print("=" * 50)
    print(" YOLOv8 Pose Training Script for Apple Silicon (MPS Attempt)")
    print("=" * 50)

    # --- 1. Determine Device ---
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print(f"Apple Silicon MPS backend found! Attempting to use device: 'mps'")
        device_to_use = 'mps'
        batch_size = BATCH_SIZE_MPS
        num_workers = NUM_WORKERS_MPS
        amp_enabled = USE_AMP
        print(f"  - Using Batch Size: {batch_size}")
        print(f"  - Using Workers: {num_workers}")
        print(f"  - Automatic Mixed Precision (AMP): {'Enabled' if amp_enabled else 'Disabled'}")
        print("\nWARNING: Using MPS for Pose models is known to have potential bugs/instability.")
        print("See: https://github.com/ultralytics/ultralytics/issues/4031")
        print("If training fails or results are poor, consider switching to 'device=cpu'.\n")
    else:
        print("Apple Silicon MPS backend *not* available. Using CPU.")
        device_to_use = 'cpu'
        batch_size = BATCH_SIZE_CPU
        num_workers = NUM_WORKERS_CPU
        amp_enabled = False
        print(f"  - Using Batch Size: {batch_size}")
        print(f"  - Using Workers: {num_workers}")

    # --- 2. Verify Data YAML Path ---
    if not os.path.exists(DATA_YAML_PATH):
        print(f"CRITICAL ERROR: data.yaml not found at: {DATA_YAML_PATH}")
        exit()

    # --- 3. Load Model ---
    print("-" * 50)
    print(f"Loading base model: {MODEL_TO_LOAD}")
    try:
        model = YOLO(MODEL_TO_LOAD)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"ERROR loading model '{MODEL_TO_LOAD}': {e}")
        exit()

    # --- 4. Start Training ---
    print("-" * 50)
    print("Starting Training...")
    # ... (打印其他配置信息) ...
    print(f"  - Device: '{device_to_use}'")
    print("-" * 50)

    try:
        results = model.train(
            data=DATA_YAML_PATH,
            epochs=NUM_EPOCHS,
            batch=batch_size,
            imgsz=IMAGE_SIZE,
            device=device_to_use, # 设置为 'mps'
            workers=num_workers,
            project=PROJECT_NAME,
            name=RUN_NAME,
            exist_ok=False,
            patience=PATIENCE,
            optimizer=OPTIMIZER,
            lr0=LEARNING_RATE,
            amp=amp_enabled,
            # cache=False, # 在 MPS 上先禁用缓存可能更稳定
        )
        print("-" * 50)
        print("Training finished!")
        output_dir = os.path.join(PROJECT_NAME, RUN_NAME)
        print(f"Results saved in: {output_dir}")
        print("-" * 50)

    except RuntimeError as e: # 捕获通用的 RuntimeError
        # 检查是否为 MPS 内存不足的常见提示
        if "MPS backend out of memory" in str(e) or "Failed to allocate" in str(e) or "Could not allocate buffer" in str(e):
            print("-" * 50)
            print("ERROR: MPS Out Of Memory (RuntimeError)!")
            print(f"Ran out of memory with batch size {batch_size}, image size {IMAGE_SIZE}, workers {num_workers}.")
            print("Suggestions:")
            print(f"  1. Reduce 'BATCH_SIZE_MPS' (current: {batch_size}). Try {batch_size // 2}.")
            print(f"  2. Reduce 'IMAGE_SIZE' (current: {IMAGE_SIZE}).")
            print(f"  3. Set 'NUM_WORKERS_MPS' to 0 (current: {num_workers}).")
            print(f"  4. Ensure 'USE_AMP' is False (current: {amp_enabled}).")
            print(f"  5. Try a smaller model (e.g., yolov8s-pose).")
            print(f"  6. Close other apps, monitor Activity Monitor.")
            print("-" * 50)
        else:
            # 其他类型的 RuntimeError
            print("-" * 50)
            print(f"An unexpected RuntimeError occurred during training: {e}")
            print("Error Details:")
            traceback.print_exc() # 打印详细错误堆栈
            print("-" * 50)
            print("Consider the known MPS issues for Pose models, potentially try device='cpu'.")

    except FileNotFoundError as e:
        print("-" * 50)
        print(f"ERROR: File Not Found during training: {e}")
        print("Check paths in your data.yaml ('path', 'train', 'val').")
        print("-" * 50)
        traceback.print_exc()

    except Exception as e: # 捕获其他所有异常
        print("-" * 50)
        print(f"An unexpected error occurred during training: {e}")
        print("Error Details:")
        traceback.print_exc()
        print("-" * 50)
        print("Consider the known MPS issues for Pose models, potentially try device='cpu'.")


    print("Script execution finished.")