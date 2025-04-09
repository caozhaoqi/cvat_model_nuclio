# -*- coding: utf-8 -*-
"""
Time:     2025/4/9 11:05
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     model_use_yolo.py
date:     2025/4/9.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
from ultralytics import YOLO

# 加载你训练好的模型
model = YOLO('runs/train/exp<N>/weights/best.pt')

# 进行预测
results = model.predict(source='/path/to/image.jpg', device='cpu')

# 处理结果 (例如，绘制边界框)
for r in results:
    boxes = r.boxes  # Boxes object for bounding box outputs
    masks = r.masks  # Masks object for segmentation masks outputs
    keypoints = r.keypoints  # Keypoints object for pose outputs
    probs = r.probs  # Probs object for classification outputs
    # r.show()  # display to screen
    r.save(filename='result.jpg') # save to disk