"""

pip install ultralytics


"""


from ultralytics import YOLO
import torch # 导入 torch 以便检查

if __name__ == '__main__':
    # 检查 PyTorch 是否确实在使用 CPU
    print(f"PyTorch device: {torch.cuda.is_available() and torch.device('cuda') or torch.device('cpu')}")

    # 加载一个预训练模型 (例如 yolov8n.pt)
    # 模型文件如果本地没有，首次运行时会自动下载
    model = YOLO('yolov8n.pt')

    # 开始训练
    try:
        results = model.train(
            data='/home/czq2/test_data/data.yaml',  # ！！替换为你的 data.yaml 路径
            epochs=50,                      # 训练轮数
            batch=4,                        # 批大小 (根据CPU和内存调整)
            imgsz=640,                      # 图像尺寸
            device='cpu',                   # ！！指定使用 CPU
            workers=4,                      # 数据加载进程数 (根据CPU核心数调整)
            # 其他可选参数:
            # project='runs/train_cpu',     # 自定义保存结果的项目名
            # name='exp_cpu_run1',          # 自定义本次运行的名称
            # patience=20,                  # 早停轮数 (如果验证集指标在20轮内没有提升则停止)
            # lr0=0.01,                     # 初始学习率 (通常用默认值)
        )
        print("训练完成！")
        print(f"结果保存在: {results.save_dir}") # results 对象在 v8 中不直接包含 save_dir，需要从 model 或 trainer 获取，或者直接查找 runs/train 目录

    except Exception as e:
        print(f"训练过程中发生错误: {e}")