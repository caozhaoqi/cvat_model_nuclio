# -*- coding: utf-8 -*-
"""
Time:     2025/4/10 10:13
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     hugging_face_dataset.py
date:     2025/4/10.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
from huggingface_hub import snapshot_download
import os

dataset_id = "manycore-research/SpatialLM-Testset" # 替换为数据集 ID
local_dir = "./downloaded_" + dataset_id.split('/')[-1] # 指定本地保存目录
cache_dir = "./hf_cache" # 指定缓存目录 (可选)

try:
    # snapshot_download 会下载仓库的所有文件（最新版本）
    # 它会先检查缓存，如果文件已在缓存中则创建链接或复制
    snapshot_download(
        repo_id=dataset_id,
        repo_type="dataset", # 明确指定是数据集仓库
        local_dir=local_dir,
        local_dir_use_symlinks=False, # Windows 上通常设为 False，Linux/macOS 可设为 'auto' 或 True 以节省空间
        cache_dir=cache_dir,
        # token=YOUR_HF_TOKEN # 如果是私有仓库，需要提供 token
    )
    print(f"数据集文件已下载到: {os.path.abspath(local_dir)}")

except Exception as e:
    print(f"下载数据集仓库时出错: {e}")
    print("请检查 dataset_id 是否正确，以及网络连接和访问权限。")