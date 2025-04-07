# -*- coding: utf-8 -*-
"""
Time:     2025/4/7 18:06
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     train_model.py
date:     2025/4/7.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""

"""
获取模型文件:
训练过程会在 runs/detect/YOUR_RUN_NAME/ 目录下生成结果，包括训练日志、图表以及权重文件。
最重要的文件是 runs/detect/YOUR_RUN_NAME/weights/best.pt，这是在验证集上表现最好的模型权重文件，也是我们部署时需要的文件。
# 替换 your-project-name 为你的 Nuclio 项目名
nuctl deploy --project-name your-project-name --path . --file function.yaml --verbose

"""
from ultralytics import YOLO

# 加载一个预训练模型
model = YOLO('yolov8s.pt') # 或者 YOLO('yolov8s.yaml') 从头训练

# 训练模型
results = model.train(
    data='/path/to/your/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='my_custom_detection_sdk'
)

# 训练完成后，最佳权重保存在 runs/detect/my_custom_detection_sdk/weights/best.pt
print(f"Training complete. Best model saved at: {results.save_dir}/weights/best.pt")