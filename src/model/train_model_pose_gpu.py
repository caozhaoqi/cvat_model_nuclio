# -*- coding: utf-8 -*-
"""
Time:     2025/4/11 10:14
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     train_model_pose_gpu.py
date:     2025/4/11.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 14:09  (Adjusted to current date if needed)
Author:   ZhaoQi Cao(czq) & AI Assistant
Version:  V 1.1 (Added Pose Model and improved structure)
File:     train_yolov8_pose.py
Describe: Training script for YOLOv8 Pose models (e.g., yolov8s-pose.pt)
          Automatically selects GPU if available, otherwise uses CPU.
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）

Installation:
-------------
# 1. Install Ultralytics YOLOv8
pip install ultralytics

# 2. Install PyTorch with CUDA support (choose the command matching your CUDA version)
#    Find your CUDA version: run `nvidia-smi` in your terminal
#    Example for CUDA 12.1:
#    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
#    Example for CUDA 11.8:
#    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
#    CPU-only version (if no compatible GPU):
#    pip3 install torch torchvision torchaudio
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
# !! IMPORTANT: Replace with the ABSOLUTE or correct RELATIVE path to your data.yaml file !!
#    Using os.path.join is recommended for cross-platform compatibility.
#    Example: data_yaml_path = os.path.join('datasets', 'your_pose_dataset', 'data.yaml')
DATA_YAML_PATH = r'C:\Users\DELL\Desktop\test_data\test_data\data.yaml' # <-- !!! UPDATE THIS PATH !!!

# --- Model Configuration ---
MODEL_TO_LOAD = 'yolov8s-pose.pt' # Model variant (n, s, m, l, x) + task (-pose)

# --- Training Hyperparameters ---
NUM_EPOCHS = 100            # Number of training epochs
BATCH_SIZE_GPU = 16         # Batch size for GPU (Adjust based on VRAM: 4, 8, 16, 32...)
BATCH_SIZE_CPU = 4          # Batch size for CPU (Keep this small)
IMAGE_SIZE = 640            # Input image size (e.g., 640, 1280)
NUM_WORKERS_GPU = 4         # Data loading workers for GPU (Adjust based on CPU cores, e.g., 4, 8)
NUM_WORKERS_CPU = 1         # Data loading workers for CPU (Keep low)
LEARNING_RATE = 0.01        # Initial learning rate (optional, YOLO default is often good)
OPTIMIZER = 'AdamW'         # Optimizer ('SGD', 'Adam', 'AdamW', etc. - optional)
USE_AMP = True              # Use Automatic Mixed Precision (Faster training, less VRAM on compatible GPUs) - Set to False if issues occur
PATIENCE = 20               # Early stopping patience (epochs with no improvement before stopping)

# --- Output Configuration ---
PROJECT_NAME = 'runs/train_pose'   # Base directory to save results
RUN_NAME = 'exp_pose_yolov8s'      # Specific name for this training run (experiment)
CACHE_DATA = False          # Cache dataset images to RAM/disk (True = faster if enough RAM/fast disk, False = safer)

# ==============================================
#              MAIN TRAINING SCRIPT
# ==============================================
if __name__ == '__main__':

    print("=" * 50)
    print("          YOLOv8 Pose Training Script")
    print("=" * 50)

    # --- 1. Verify CUDA Availability & Set Device ---
    if torch.cuda.is_available():
        try:
            # Attempt to get device properties to ensure CUDA is fully functional
            device_index = 0 # Use the first available GPU
            print(f"CUDA Found! Using GPU: {torch.cuda.get_device_name(device_index)}")
            device_to_use = device_index
            batch_size = BATCH_SIZE_GPU
            num_workers = NUM_WORKERS_GPU
            amp_enabled = USE_AMP
            print(f"  - Using Batch Size: {batch_size}")
            print(f"  - Using Workers: {num_workers}")
            print(f"  - Automatic Mixed Precision (AMP): {'Enabled' if amp_enabled else 'Disabled'}")
        except Exception as e:
            print(f"Warning: CUDA detected, but couldn't access GPU properties: {e}")
            print("Falling back to CPU. Check drivers/CUDA toolkit installation.")
            device_to_use = 'cpu'
            batch_size = BATCH_SIZE_CPU
            num_workers = NUM_WORKERS_CPU
            amp_enabled = False # AMP requires CUDA
            print(f"  - Using Batch Size: {batch_size}")
            print(f"  - Using Workers: {num_workers}")
            print("  - Automatic Mixed Precision (AMP): Disabled (CPU)")
    else:
        print("CUDA Not Found. Training will run on CPU.")
        print("Note: Training on CPU is significantly slower than on GPU.")
        device_to_use = 'cpu'
        batch_size = BATCH_SIZE_CPU
        num_workers = NUM_WORKERS_CPU
        amp_enabled = False # AMP requires CUDA
        print(f"  - Using Batch Size: {batch_size}")
        print(f"  - Using Workers: {num_workers}")
        print("  - Automatic Mixed Precision (AMP): Disabled (CPU)")

    # --- 2. Verify Data YAML Path ---
    if not os.path.exists(DATA_YAML_PATH):
        print("-" * 50)
        print(f"CRITICAL ERROR: data.yaml file not found at: {DATA_YAML_PATH}")
        print("Please update the 'DATA_YAML_PATH' variable in the script.")
        print("-" * 50)
        exit() # Stop execution if data config is missing

    # --- 3. Load Model ---
    # The model file (.pt) will be downloaded automatically if not present locally
    print("-" * 50)
    print(f"Loading base model: {MODEL_TO_LOAD}")
    try:
        model = YOLO(MODEL_TO_LOAD)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"ERROR: Failed to load model '{MODEL_TO_LOAD}': {e}")
        print("Check if the model name is correct and if you have internet access for download.")
        print("-" * 50)
        exit()

    # --- 4. Start Training ---
    print("-" * 50)
    print("Starting Training...")
    print(f"  - Dataset Config: {DATA_YAML_PATH}")
    print(f"  - Epochs: {NUM_EPOCHS}")
    print(f"  - Image Size: {IMAGE_SIZE}")
    print(f"  - Device: {device_to_use}")
    print(f"  - Project Output: {PROJECT_NAME}")
    print(f"  - Run Name: {RUN_NAME}")
    print(f"  - Cache Data: {CACHE_DATA}")
    print(f"  - Early Stopping Patience: {PATIENCE}")
    print("-" * 50)

    try:
        results = model.train(
            data=DATA_YAML_PATH,
            epochs=NUM_EPOCHS,
            batch=batch_size,       # Use the determined batch size
            imgsz=IMAGE_SIZE,
            device=device_to_use,   # Use the determined device ('cpu' or 0, 1, etc.)
            workers=num_workers,    # Use the determined number of workers
            project=PROJECT_NAME,
            name=RUN_NAME,
            exist_ok=False,         # Don't overwrite existing run, create new (e.g., exp2, exp3)
            patience=PATIENCE,      # Enable early stopping
            optimizer=OPTIMIZER,
            lr0=LEARNING_RATE,      # Initial learning rate
            amp=amp_enabled,        # Enable/disable AMP based on device/config
            cache=CACHE_DATA,
            # Add other hyperparameters if needed
            # val=True,             # Evaluate on validation set every epoch (default: True)
            # save_period=10,       # Save checkpoint every N epochs (-1 to disable intermediate saves)
        )
        print("-" * 50)
        print("Training finished successfully!")
        # Construct the expected output path
        output_dir = os.path.join(PROJECT_NAME, RUN_NAME)
        print(f"Results, logs, and trained weights saved in: {output_dir}")
        print("-" * 50)

    except torch.cuda.OutOfMemoryError:
        print("-" * 50)
        print("ERROR: CUDA Out Of Memory!")
        print(f"Your GPU ran out of memory with batch size {batch_size}.")
        print("Suggestions:")
        print(f"  1. Reduce 'BATCH_SIZE_GPU' in the script (e.g., try {batch_size // 2}).")
        print(f"  2. Reduce 'IMAGE_SIZE' (e.g., try {IMAGE_SIZE // 2}x{IMAGE_SIZE // 2}).")
        print("  3. Try a smaller model variant (e.g., yolov8m-pose, yolov8s-pose).")
        print("  4. Set USE_AMP = True if it wasn't already (can sometimes help).")
        print("  5. Close other applications using GPU memory.")
        print("-" * 50)

    except FileNotFoundError as e:
        print("-" * 50)
        print(f"ERROR: File Not Found during training: {e}")
        print("Common Causes:")
        print("  1. Incorrect paths specified *inside* your data.yaml file (check 'path', 'train', 'val' fields).")
        print("     Paths in data.yaml should be relative to the yaml file's location OR absolute.")
        print(f"  2. The dataset directory structure doesn't match data.yaml.")
        print(f"  3. Issues with file permissions.")
        print(f"Ensure dataset path in YAML ({DATA_YAML_PATH}) is correct and accessible.")
        print("-" * 50)
        traceback.print_exc() # Print detailed traceback

    except Exception as e:
        print("-" * 50)
        print(f"An unexpected error occurred during training: {e}")
        print("Error Details:")
        traceback.print_exc() # Print detailed traceback for debugging
        print("-" * 50)

    print("Script execution finished.")