# 从预训练权重开始微调 (推荐，收敛更快，效果通常更好)
# model: 指定基础模型；data: 指定数据集配置文件；epochs: 训练轮数；imgsz: 输入图片尺寸；batch: 批大小；name: 运行名称
yolo train model=yolov8s.pt data=/path/to/your/data.yaml epochs=100 imgsz=640 batch=16 name=my_custom_detection

# 从头开始训练 (如果你的数据和 COCO 差别很大，或者想完全自己训练)
# yolo train model=yolov8s.yaml data=/path/to/your/data.yaml epochs=100 imgsz=640 batch=16 name=my_custom_detection_scratch

# 使用 venv (Python 内置)
python -m venv yolo_cpu_env
source yolo_cpu_env/bin/activate  # Linux/macOS
# yolo_cpu_env\Scripts\activate  # Windows

# 或者使用 Conda
# conda create -n yolo_cpu_env python=3.9
# conda activate yolo_cpu_env

pip install ultralytics
# 模型验证
yolo val model=runs/train/exp<N>/weights/best.pt data=/path/to/your/data.yaml device=cpu
# 模型使用
yolo predict model=runs/train/exp<N>/weights/best.pt source=/path/to/image.jpg device=cpu
# 或者对视频进行推理 (CPU上会很慢)
# yolo predict model=runs/train/exp<N>/weights/best.pt source=/path/to/video.mp4 device=cpu