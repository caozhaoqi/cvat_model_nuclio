# Compute Vision Annotation Tool nuclio model lib

> use nuclio struct

## introduce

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

- model: yolov8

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

## 数据集划分

> 使用脚本实现

```py
import os
import random
import shutil
from pathlib import Path

# --- 配置 ---
dataset_root = Path('/home/user/my_dataset') # 数据集根目录
source_images_dir = dataset_root / 'images' # 原始图像文件夹
source_labels_dir = dataset_root / 'labels' # 原始标签文件夹
train_ratio = 0.8 # 训练集比例
# ---------------

# 创建目标目录
train_img_dir = dataset_root / 'train' / 'images'
train_lbl_dir = dataset_root / 'train' / 'labels'
valid_img_dir = dataset_root / 'valid' / 'images'
valid_lbl_dir = dataset_root / 'valid' / 'labels'

train_img_dir.mkdir(parents=True, exist_ok=True)
train_lbl_dir.mkdir(parents=True, exist_ok=True)
valid_img_dir.mkdir(parents=True, exist_ok=True)
valid_lbl_dir.mkdir(parents=True, exist_ok=True)

# 获取所有图像文件名 (不含扩展名)
image_files = [f for f in os.listdir(source_images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
filenames_no_ext = [Path(f).stem for f in image_files]

# 打乱文件名列表
random.shuffle(filenames_no_ext)

# 计算划分点
num_train = int(len(filenames_no_ext) * train_ratio)
train_files = filenames_no_ext[:num_train]
valid_files = filenames_no_ext[num_train:]

print(f"Total images: {len(filenames_no_ext)}")
print(f"Training images: {len(train_files)}")
print(f"Validation images: {len(valid_files)}")

# 移动文件函数
def move_files(filenames, target_img_dir, target_lbl_dir):
    for name in filenames:
        # 寻找对应的图像和标签文件 (可能需要调整扩展名逻辑)
        img_found = None
        for ext in ['.jpg', '.png', '.jpeg']:
             src_img_path = source_images_dir / (name + ext)
             if src_img_path.exists():
                  img_found = src_img_path
                  break
        src_lbl_path = source_labels_dir / (name + '.txt')

        if img_found and src_lbl_path.exists():
            try:
                shutil.move(str(img_found), str(target_img_dir / img_found.name))
                shutil.move(str(src_lbl_path), str(target_lbl_dir / src_lbl_path.name))
            except Exception as e:
                 print(f"Error moving {name}: {e}")
        else:
            print(f"Warning: Skipping {name}. Image or Label file not found ({img_found}, {src_lbl_path.exists()})")

# 执行移动
print("\nMoving training files...")
move_files(train_files, train_img_dir, train_lbl_dir)
print("\nMoving validation files...")
move_files(valid_files, valid_img_dir, valid_lbl_dir)

print("\nSplitting complete.")
```
- 结果

```shell
python train_model.py 
PyTorch device: cpu
Ultralytics 8.3.105 🚀 Python-3.12.3 torch-2.6.0+cu124 CPU (Intel Xeon E5-2690 v3 2.60GHz)
engine/trainer: task=detect, mode=train, model=yolov8n.pt, data=/home/czq2/test_data/data.yaml, epochs=50, time=None, patience=100, batch=4, imgsz=640, save=True, save_period=-1, cache=False, device=cpu, workers=4, project=None, name=train2, exist_ok=False, pretrained=True, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False, rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, conf=None, iou=0.7, max_det=300, half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript, keras=False, optimize=False, int8=False, dynamic=False, simplify=True, opset=None, workspace=None, nms=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, bgr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, copy_paste_mode=flip, auto_augment=randaugment, erasing=0.4, crop_fraction=1.0, cfg=None, tracker=botsort.yaml, save_dir=runs/detect/train2
Downloading https://ultralytics.com/assets/Arial.Unicode.ttf to '/home/czq2/.config/Ultralytics/Arial.Unicode.ttf'...
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 22.2M/22.2M [00:01<00:00, 21.2MB/s]
Overriding model.yaml nc=80 with nc=4

                   from  n    params  module                                       arguments                     
  0                  -1  1       464  ultralytics.nn.modules.conv.Conv             [3, 16, 3, 2]                 
  1                  -1  1      4672  ultralytics.nn.modules.conv.Conv             [16, 32, 3, 2]                
  2                  -1  1      7360  ultralytics.nn.modules.block.C2f             [32, 32, 1, True]             
  3                  -1  1     18560  ultralytics.nn.modules.conv.Conv             [32, 64, 3, 2]                
  4                  -1  2     49664  ultralytics.nn.modules.block.C2f             [64, 64, 2, True]             
  5                  -1  1     73984  ultralytics.nn.modules.conv.Conv             [64, 128, 3, 2]               
  6                  -1  2    197632  ultralytics.nn.modules.block.C2f             [128, 128, 2, True]           
  7                  -1  1    295424  ultralytics.nn.modules.conv.Conv             [128, 256, 3, 2]              
  8                  -1  1    460288  ultralytics.nn.modules.block.C2f             [256, 256, 1, True]           
  9                  -1  1    164608  ultralytics.nn.modules.block.SPPF            [256, 256, 5]                 
 10                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
 11             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 12                  -1  1    148224  ultralytics.nn.modules.block.C2f             [384, 128, 1]                 
 13                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
 14             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 15                  -1  1     37248  ultralytics.nn.modules.block.C2f             [192, 64, 1]                  
 16                  -1  1     36992  ultralytics.nn.modules.conv.Conv             [64, 64, 3, 2]                
 17            [-1, 12]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 18                  -1  1    123648  ultralytics.nn.modules.block.C2f             [192, 128, 1]                 
 19                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
 20             [-1, 9]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 21                  -1  1    493056  ultralytics.nn.modules.block.C2f             [384, 256, 1]                 
 22        [15, 18, 21]  1    752092  ultralytics.nn.modules.head.Detect           [4, [64, 128, 256]]           
Model summary: 129 layers, 3,011,628 parameters, 3,011,612 gradients, 8.2 GFLOPs

Transferred 319/355 items from pretrained weights
Freezing layer 'model.22.dfl.conv.weight'
train: Scanning /home/czq2/test_data/train/labels... 495 images, 201 backgrounds, 0 corrupt: 100%|██████████| 495/495 [00:14<00:00, 34.44it/s]
train: New cache created: /home/czq2/test_data/train/labels.cache
val: Scanning /home/czq2/test_data/valid/labels... 124 images, 47 backgrounds, 0 corrupt: 100%|██████████| 124/124 [00:03<00:00, 37.91it/s]
val: New cache created: /home/czq2/test_data/valid/labels.cache
Plotting labels to runs/detect/train2/labels.jpg... 
/home/czq2/yolo_cpu_env/lib/python3.12/site-packages/ultralytics/utils/plotting.py:587: UserWarning: Glyph 35270 (\N{CJK UNIFIED IDEOGRAPH-89C6}) missing from font(s) DejaVu Sans.
  plt.savefig(fname, dpi=200)
/home/czq2/yolo_cpu_env/lib/python3.12/site-packages/ultralytics/utils/plotting.py:587: UserWarning: Glyph 39057 (\N{CJK UNIFIED IDEOGRAPH-9891}) missing from font(s) DejaVu Sans.
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937' and determining best 'optimizer', 'lr0' and 'momentum' automatically... 
optimizer: AdamW(lr=0.00125, momentum=0.9) with parameter groups 57 weight(decay=0.0), 64 weight(decay=0.0005), 63 bias(decay=0.0)
Image sizes 640 train, 640 val
Using 0 dataloader workers
Logging results to runs/detect/train2
Starting training for 50 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       1/50         0G     0.6873      4.307      1.265          5        640:   2%|▏         | 2/124 [00:02<02:20,  1.15s/it]Downloading https://ultralytics.com/assets/Arial.ttf to '/home/czq2/.config/Ultralytics/Arial.ttf'...
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 755k/755k [00:00<00:00, 2.17MB/s]
       1/50         0G      1.137      2.561      1.378          7        640: 100%|██████████| 124/124 [02:08<00:00,  1.03s/it]                   | 512k/755k [00:00<00:00, 1.86MB/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 16/16 [00:19<00:00,  1.24s/it]
                   all        124         77        0.7      0.948      0.802      0.538

```

- 参数定义

- 我们来详细解释一下 YOLOv8 训练过程中这一行输出的含义：

```
     Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     12/50         0G     0.8517     0.8027      1.157          4        640: 100%|██████████| 124/124 [02:08<00:00,  1.04s/it]
```

和

```
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 16/16 [00:19<00:00,  1.23s/it]
                   all        124         77          1      0.999      0.995      0.853
```

**第一部分：训练进度和损失 (Training Progress and Loss)**

```
     Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
     12/50         0G     0.8517     0.8027      1.157          4        640: 100%|██████████| 124/124 [02:08<00:00,  1.04s/it]
```

*   **`Epoch`**: `12/50`
    *   表示当前训练正在进行第 **12** 轮 (epoch)，总共计划训练 **50** 轮。一个 epoch 指的是模型完整地看过一遍所有的训练数据。
*   **`GPU_mem`**: `0G`
    *   显示当前 **GPU 显存 (VRAM) 的使用量**。这里显示 `0G` **非常奇怪**，尤其是如果你指定了使用 GPU 进行训练。
        *   **可能的原因 1 (最可能):** 训练实际上是在 **CPU** 上运行的，即使你可能指定了 `device=0` 或 `device='cuda'`。这通常发生在 PyTorch 无法正确检测或使用你的 GPU 时（驱动、CUDA、cuDNN 或 PyTorch 版本问题）。**你需要回过头去验证你的 GPU 环境是否配置正确，以及 PyTorch 是否能真正使用 GPU (`torch.cuda.is_available()` 必须为 `True`)。**
        *   **可能的原因 2 (不太可能):** 你的模型和批次大小非常小，以至于显存占用可以忽略不计（对于 YOLOv8 尤其是 `x` 模型和 `batch=4` 来说几乎不可能）。
        *   **可能的原因 3 (极少):** 监控显存的工具或接口暂时失效。
    *   **正常的 GPU 训练** 应该会显示一个非零的显存使用值，例如 `5.8G`, `10.2G` 等，具体取决于模型大小、批大小和图像尺寸。
*   **`box_loss`**: `0.8517`
    *   **边界框损失 (Bounding Box Loss)**。这个值衡量的是模型预测的边界框位置/大小与真实边界框之间的差异。值越低越好。
*   **`cls_loss`**: `0.8027`
    *   **分类损失 (Classification Loss)**。这个值衡量的是模型预测的物体类别与真实类别之间的差异。值越低越好。
*   **`dfl_loss`**: `1.157`
    *   **分布焦点损失 (Distribution Focal Loss)**。这是 YOLOv8（尤其是 v8 及更新版本）引入的一种用于边界框回归的损失，它将边界框的连续坐标回归问题转化为离散的概率分布预测问题，有助于提高定位精度。值越低越好。
*   **`Instances`**: `4`
    *   当前正在处理的这个批次 (batch) 中包含的**目标实例 (objects) 的数量**。这里是 4 个。注意这不是批大小（batch size，即图像数量）。
*   **`Size`**: `640`
    *   训练时输入模型的**图像尺寸** (通常是 height 和 width 都设为这个值，即 640x640)。
*   **`100%|██████████| 124/124 [02:08<00:00, 1.04s/it]`**:
    *   这是一个**进度条**，显示当前 epoch 内训练数据的处理进度。
    *   `100%`: 表示当前 epoch 的训练数据已全部处理完毕。
    *   `124/124`: 表示当前 epoch 共处理了 124 个批次 (batches)，现在已经完成了第 124 个批次。 (总批次数 = 总训练图像数 / batch_size)
    *   `[02:08<00:00`]: 当前 epoch 已用时 2 分 8 秒，预计剩余时间 0 秒。
    *   `1.04s/it]`: 处理一个批次 (iteration) 平均需要 1.04 秒。这个速度**对于 GPU 来说相当慢**，进一步印证了可能是在 CPU 上运行。GPU 训练通常是 `ms/it` (毫秒每迭代)。

**第二部分：验证结果评估 (Validation Results Evaluation)**

这部分通常在每个 epoch 的训练结束后（或者根据设置的频率）运行，使用验证集 (Validation Set) 来评估当前模型的性能。

```
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 16/16 [00:19<00:00,  1.23s/it]
                   all        124         77          1      0.999      0.995      0.853
```

*   **`Class`**: `all`
    *   表示这一行显示的是**所有类别**的平均性能指标。如果你的数据集有多个类别，通常还会在这里或下面几行列出每个单独类别的指标。
*   **`Images`**: `124`
    *   你的**验证集**中包含 **124** 张图像。
*   **`Instances`**: `77`
    *   你的**验证集**中所有图像总共包含 **77** 个已标注的目标实例。
*   **`Box(P R mAP50 mAP50-95)`**: 这是目标检测任务最核心的评估指标：
    *   **`P` (Precision / 精确率):** `1`
        *   指模型预测为正例（检测到物体）的样本中，**真正是正例**的比例。计算公式：`TP / (TP + FP)` (真阳性 / (真阳性 + 假阳性))。
        *   值为 `1` 意味着所有模型检测到的物体都是正确的（没有误报）。这个值通常在 IoU (Intersection over Union) 阈值为 0.5 时计算，并且可能是针对某个最优置信度阈值得出的。
    *   **`R` (Recall / 召回率):** `0.999`
        *   指所有**真实的**正例（所有实际存在的物体）中，被模型**成功预测出来**的比例。计算公式：`TP / (TP + FN)` (真阳性 / (真阳性 + 假阴性))。
        *   值 `0.999` 意味着模型找回了验证集中几乎所有（99.9%）的真实物体（漏报非常少）。这个值通常也是在 IoU 阈值为 0.5 时计算，并且可能是针对某个最优置信度阈值得出的。
    *   **`mAP50` (mean Average Precision @ IoU=0.5):** `0.995`
        *   IoU (交并比) 阈值设置为 0.5 时，计算所有类别的平均精度 (Average Precision, AP)，然后对所有类别求平均值 (mean AP)。AP 是综合了精确率和召回率的指标，它衡量的是 PR 曲线下的面积。
        *   `0.995` 是一个非常高的值，表示在 IoU=0.5 的标准下，模型性能非常好。
    *   **`mAP50-95` (mean Average Precision @ IoU=0.5:0.95):** `0.853`
        *   这是更严格、也是 COCO 数据集竞赛等场景中更常用的标准。它计算了 IoU 阈值从 0.5 到 0.95、步长为 0.05 的一系列 IoU 值下的 mAP，然后对这些 mAP 求平均。
        *   这个指标对检测框的定位精度要求更高。`0.853` (即 85.3%) 是一个相当不错的性能，表明模型不仅能检测到物体，而且定位也比较准确。
*   **`100%|██████████| 16/16 [00:19<00:00, 1.23s/it]`**:
    *   这是**验证过程**的进度条。
    *   `16/16`: 表示验证集被分成了 16 个批次进行处理，现在已经处理完了。 (验证批次数 = 总验证图像数 / 验证批大小，验证批大小可能与训练批大小不同)。
    *   `[00:19<00:00`]: 整个验证过程用时 19 秒。
    *   `1.23s/it]`: 处理一个验证批次平均需要 1.23 秒。这个速度同样说明很可能是在 CPU 上运行。

##  ubuntu 磁盘挂载

```shell
czq2@czq2:~$ sudo apt update
sudo apt install cifs-utils
Hit:1 https://dl.google.com/linux/chrome/deb stable InRelease
Hit:2 https://download.docker.com/linux/ubuntu noble InRelease                                        
Hit:3 http://cn.archive.ubuntu.com/ubuntu noble InRelease           
Hit:4 http://security.ubuntu.com/ubuntu noble-security InRelease        
Hit:5 http://cn.archive.ubuntu.com/ubuntu noble-updates InRelease
Hit:6 http://cn.archive.ubuntu.com/ubuntu noble-backports InRelease
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
163 packages can be upgraded. Run 'apt list --upgradable' to see them.
Reading package lists... Done
Building dependency tree... Done
Reading state information... Done
The following additional packages will be installed:
  libtalloc2 libwbclient0
Suggested packages:
  smbclient winbind
The following NEW packages will be installed:
  cifs-utils libtalloc2 libwbclient0
0 upgraded, 3 newly installed, 0 to remove and 163 not upgraded.
Need to get 193 kB of archives.
After this operation, 571 kB of additional disk space will be used.
Do you want to continue? [Y/n] y
Get:1 http://cn.archive.ubuntu.com/ubuntu noble/main amd64 libtalloc2 amd64 2.4.2-1build2 [27.3 kB]
Get:2 http://cn.archive.ubuntu.com/ubuntu noble/main amd64 libwbclient0 amd64 2:4.19.5+dfsg-4ubuntu9 [70.6 kB]
Get:3 http://cn.archive.ubuntu.com/ubuntu noble/main amd64 cifs-utils amd64 2:7.0-2build1 [95.4 kB]
Fetched 193 kB in 1s (134 kB/s)  
Selecting previously unselected package libtalloc2:amd64.
(Reading database ... 143749 files and directories currently installed.)
Preparing to unpack .../libtalloc2_2.4.2-1build2_amd64.deb ...
Unpacking libtalloc2:amd64 (2.4.2-1build2) ...
Selecting previously unselected package libwbclient0:amd64.
Preparing to unpack .../libwbclient0_2%3a4.19.5+dfsg-4ubuntu9_amd64.deb ...
Unpacking libwbclient0:amd64 (2:4.19.5+dfsg-4ubuntu9) ...
Selecting previously unselected package cifs-utils.
Preparing to unpack .../cifs-utils_2%3a7.0-2build1_amd64.deb ...
Unpacking cifs-utils (2:7.0-2build1) ...
Setting up libwbclient0:amd64 (2:4.19.5+dfsg-4ubuntu9) ...
Setting up libtalloc2:amd64 (2.4.2-1build2) ...
Setting up cifs-utils (2:7.0-2build1) ...
update-alternatives: using /usr/lib/x86_64-linux-gnu/cifs-utils/idmapwb.so to provide /etc/cifs-utils/idmap-plugin (idmap-plugin) in auto mode
Processing triggers for libc-bin (2.39-0ubuntu8.4) ...
Processing triggers for man-db (2.12.0-4build2) ...
Scanning processes...                                                                                                                                                
Scanning processor microcode...                                                                                                                                      
Scanning linux images...                                                                                                                                             

Running kernel seems to be up-to-date.

The processor microcode seems to be up-to-date.

No services need to be restarted.

No containers need to be restarted.

No user sessions are running outdated binaries.

No VM guests are running outdated hypervisor (qemu) binaries on this host.
czq2@czq2:~$ sudo nano /etc/cifs-credentials
czq2@czq2:~$ # sudo mount -t cifs //<NAS_IP_或主机名>/<共享名> /mnt/cvat_nas_data -o credentials=/etc/cifs-credentials,uid=$(id -u),gid=$(id -g),dir_mode=0775,file_mode=0664
# 例如:
sudo mount -t cifs //192.168.10.96/shared /mnt/cvat_nas_data -o credentials=/etc/cifs-credentials,uid=$(id -u),gid=$(id -g),dir_mode=0775,file_mode=0664
czq2@czq2:~$ ls -l /mnt/cvat_nas_data/
```

## hugging face dataset multiple file download

##  3d ply point cloud data convert

```shell
python ply_convert.py -s input_dir -o output_dir
```

## benchmark

- default

```shell
yolo benchmark model=best.pt imgsz=640 half=False device=0
```

- self

```shell
yolo val task=pose model=best.pt data=/Users/mac5/Desktop/model_train/ykk_keypoint_1/data.yaml device=cpu imgsz=640
```

### export model

```shell
# 如果虚拟环境没激活，先激活
# source .venv/bin/activate

# 安装需要的库
pip install onnx onnxruntime openvino-dev coremltools tensorflow

# 然后再重新运行 benchmark 或者使用 export 命令单独导出
yolo export model=best.pt format=onnx imgsz=640 half=False device=cpu # 例如导出为 ONNX
```

## See

- 1. CHANGELOG.md