# Compute Vision Annotation Tool nuclio model lib

> use nuclio struct

## introduce


## 拷贝模型文件到容器中

```shell

```


- lib

> other see: ./requirements.txt

```shell
tqdm
ultralytics
```

## lib install

```shell
pip install -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

## use

- model: coco17 yolov8s

```shell
nose
left_eye
right_eye
left_ear
right_ear
left_shoulder
right_shoulder
left_elbow
right_elbow
left_wrist
right_wrist
left_hip
right_hip
left_knee
right_knee
left_ankle
right_ankle
```
## nas connection url

```shell
//192.168.10.96/shared
```


## train model

-  虚拟环境搭建
- 
```shell
# 使用 venv (Python 内置)
python -m venv yolo_cpu_env
source yolo_cpu_env/bin/activate  # Linux/macOS
# yolo_cpu_env\Scripts\activate  # Windows

# 或者使用 Conda
# conda create -n yolo_cpu_env python=3.9
# conda activate yolo_cpu_env

pip install ultralytics

```
## 模型验证与使用

```shell
# 模型验证
yolo val model=runs/train/exp<N>/weights/best.pt data=/path/to/your/data.yaml device=cpu
# 模型使用
yolo predict model=runs/train/exp<N>/weights/best.pt source=/path/to/image.jpg device=cpu
# 或者对视频进行推理 (CPU上会很慢)
# yolo predict model=runs/train/exp<N>/weights/best.pt source=/path/to/video.mp4 device=cpu
```

## See

- 1. CHANGELOG.md