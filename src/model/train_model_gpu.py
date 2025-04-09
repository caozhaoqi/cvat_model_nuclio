# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 14:09
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     train_model_gpu.py
date:     2025/4/9.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)

pip install ultralytics

pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126


"""
# -*- coding: utf-8 -*-
import torch # Import torch to check CUDA availability first
from ultralytics import YOLO
import os # Import os for path joining if needed

if __name__ == '__main__':
    # --- Verify CUDA Availability ---
    if torch.cuda.is_available():
        device_to_use = 0 # Use the first available GPU (index 0)
        # device_to_use = 'cuda' # Alternative way to specify default GPU
        print(f"CUDA is available! Training on GPU device: {torch.cuda.get_device_name(device_to_use)}")
    else:
        print("错误：未检测到兼容的 NVIDIA GPU 或 CUDA 配置不正确。")
        print("请检查驱动、CUDA Toolkit、cuDNN 和 GPU 版本的 PyTorch 是否已正确安装。")
        print("将尝试在 CPU 上运行，但这会非常慢...")
        device_to_use = 'cpu'

    # --- Configuration ---
    # ！！确保 data.yaml 路径正确！！ (使用 os.path.join 或 pathlib 更佳)
    data_yaml_path = r'C:\Users\DELL\Desktop\test_data\test_data\data.yaml'
    model_to_load = 'yolov8x.pt' # Using the extra-large model
    num_epochs = 50            # Number of training epochs
    batch_size = 16            # !! Batch size for GPU (Adjust based on VRAM: 8, 16, 32, etc.)
    image_size = 640           # Input image size
    num_workers = 4            # Data loading workers (Adjust based on CPU cores)
    project_name = 'runs/train_gpu' # Directory to save results
    run_name = 'exp_gpu_yolov8x'    # Specific name for this run

    # --- Load Model ---
    # Model file will be downloaded automatically if not present locally
    print(f"Loading model: {model_to_load}")
    model = YOLO(model_to_load)

    # --- Start Training ---
    print("-" * 30)
    print("开始训练...")
    print(f"  Data YAML: {data_yaml_path}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {image_size}")
    print(f"  Device: {device_to_use}")
    print(f"  Workers: {num_workers}")
    print("-" * 30)

    try:
        results = model.train(
            data=data_yaml_path,
            epochs=num_epochs,
            batch=batch_size,
            imgsz=image_size,
            device=device_to_use,   # !! Use the determined device (e.g., 0 or 'cpu')
            workers=num_workers,
            project=project_name,   # Specify project directory
            name=run_name,          # Specify run name
            # Other potentially useful optional parameters for GPU:
            # cache=True,           # Cache images in RAM/disk for faster loading (if RAM/disk allows)
            # patience=20,          # Early stopping patience
            # lr0=0.01,             # Initial learning rate
            # optimizer='AdamW',    # Optimizer (e.g., 'AdamW', 'SGD')
            # amp=True,             # Use Automatic Mixed Precision (can speed up training, reduce memory, requires compatible GPU)
        )
        print("-" * 30)
        print("训练完成！")
        # Note: The 'results' object itself might not directly contain the save path in all versions/contexts.
        # The results are reliably saved in the project/name directory.
        print(f"训练结果和模型权重保存在: {os.path.join(project_name, run_name)}")
        print("-" * 30)

    except torch.cuda.OutOfMemoryError:
        print("-" * 30)
        print("错误：GPU 显存不足 (Out of Memory)！")
        print(f"尝试减小批处理大小 (batch={batch_size})。例如，尝试 batch=8 或 batch=4。")
        print("如果显存仍然不足，可以考虑减小图像尺寸 (imgsz) 或使用更小的模型 (如 yolov8l.pt, yolov8m.pt)。")
        print("-" * 30)
    except FileNotFoundError as e:
        print("-" * 30)
        print(f"错误：找不到文件或目录: {e}")
        print("请仔细检查 data.yaml 文件中的路径配置是否正确，特别是 'path', 'train', 'val' 字段。")
        print(f"确保 data.yaml 文件本身位于: {data_yaml_path}")
        print("-" * 30)
    except Exception as e:
        print("-" * 30)
        print(f"训练过程中发生意外错误: {e}")
        import traceback
        traceback.print_exc() # Print detailed traceback for debugging
        print("-" * 30)