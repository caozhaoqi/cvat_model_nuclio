# -*- coding: utf-8 -*-
"""
Time:     2025/4/10 10:59
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     ply_convert.py
date:     2025/4/10.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# -*- coding: utf-8 -*-
"""
Time:     2025/4/10
Author:   ZhaoQi Cao(czq) - Adapted for batch PLY conversion
Version:  V 1.0 (批量转换PLY为ASCII格式)
File:     convert_ply_to_ascii.py
Describe: 递归查找指定目录下的所有PLY文件，将其从二进制转换为ASCII格式，
          并保存到输出目录（保持目录结构），同时显示进度和记录日志。
"""
import open3d as o3d
import os
import argparse
import logging
from pathlib import Path
from tqdm import tqdm # 用于显示进度条

# --- 配置区 ---
DEFAULT_SOURCE_DIR = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/utils/downloaded_SpatialLM-Testset/pcd"   # 默认的包含二进制PLY文件的源目录
DEFAULT_OUTPUT_DIR = "./ascii_ply_output"  # 默认的保存ASCII PLY文件的输出目录
LOG_FILE = "./logs/ply_conversion.log"     # 日志文件名

# --- 设置日志记录 ---
# 创建日志目录
os.makedirs('./logs/', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s', # 添加函数名到格式
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler() # 同时输出到控制台
    ]
)
logger = logging.getLogger(__name__)

# --- 核心转换函数 ---
def convert_ply_binary_to_ascii(source_dir_path: Path, output_dir_path: Path):
    """
    递归查找源目录中的PLY文件，将二进制格式转换为ASCII格式，并保存到输出目录。

    Args:
        source_dir_path (Path): 包含二进制PLY文件的源目录路径。
        output_dir_path (Path): 保存转换后ASCII PLY文件的目标目录路径。
    """
    logger.info(f"开始转换过程...")
    logger.info(f"源目录: {source_dir_path}")
    logger.info(f"输出目录: {output_dir_path}")

    # 1. 检查源目录是否存在
    if not source_dir_path.is_dir():
        logger.error(f"源目录不存在: {source_dir_path}")
        return

    # 2. 递归查找所有 .ply 文件
    logger.info("正在递归查找源目录中的 .ply 文件...")
    # 使用 rglob 查找，并转换为列表以获取总数
    ply_files = list(source_dir_path.rglob('*.ply'))
    total_files = len(ply_files)
    logger.info(f"共找到 {total_files} 个 .ply 文件。")

    if total_files == 0:
        logger.warning("未在源目录中找到任何 .ply 文件，转换结束。")
        return

    # 3. 确保输出根目录存在
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # 4. 遍历并转换文件，使用 tqdm 显示进度
    success_count = 0
    failure_count = 0
    skipped_ascii = 0

    for ply_file in tqdm(ply_files, desc="转换PLY文件", unit="file"):
        try:
            # a. 构建输出文件的相对路径和完整路径
            relative_path = ply_file.relative_to(source_dir_path)
            output_file_path = output_dir_path / relative_path
            # logger.debug(f"处理: {ply_file} -> {output_file_path}") # 调试日志

            # b. 确保输出文件的父目录存在
            output_file_path.parent.mkdir(parents=True, exist_ok=True)

            # c. 尝试读取文件头判断是否已经是ASCII (可选优化)
            is_binary = False
            try:
                with open(ply_file, 'r', errors='ignore') as f_check:
                     header = ""
                     for _ in range(10): # 读取前10行检查
                         line = f_check.readline().lower()
                         if not line: break
                         header += line
                         if "format ascii" in line:
                             logger.debug(f"文件 {ply_file.name} 已经是ASCII格式，跳过。")
                             skipped_ascii += 1
                             # 可选：如果想复制已是ASCII的文件到输出目录，取消下一行注释
                             # shutil.copy2(ply_file, output_file_path)
                             break # 跳出内层 try
                         if "format binary" in line:
                             is_binary = True
                             # 不再需要读取，跳出检查循环
                             break
                     else: # 如果循环正常结束（没找到 format ascii/binary）或文件太短
                          if "ply" not in header: # 基本检查
                               raise ValueError("不是有效的PLY文件头")
                          # 如果没明确找到 binary，也按 binary 尝试（或可跳过并警告）
                          is_binary = True
                          logger.debug(f"未在文件头明确找到格式，按二进制处理: {ply_file.name}")

                if not is_binary and skipped_ascii > 0: # 如果跳过了ASCII检查
                    continue # 继续下一个文件的循环

            except Exception as head_e:
                logger.warning(f"无法读取或解析文件头 {ply_file}: {head_e}，将尝试按点云读取。")
                # 即使头解析失败，也尝试读取点云

            # d. 使用 Open3D 读取点云 (它通常能自动处理二进制)
            # logger.debug(f"正在读取: {ply_file}")
            try:
                # 使用通用读取器，因为它可能包含网格信息
                # pcd = o3d.io.read_point_cloud(str(ply_file))
                # 尝试读取几何体，可能是点云或网格
                geometry = o3d.io.read_triangle_mesh(str(ply_file)) # 尝试读取为网格
                if not geometry.has_vertices(): # 如果不是有效网格，尝试读取为点云
                    geometry = o3d.io.read_point_cloud(str(ply_file))
                    if not geometry.has_points():
                         raise ValueError("文件既不是有效网格也不是有效点云。")
                is_point_cloud = isinstance(geometry, o3d.geometry.PointCloud)

            except Exception as read_e:
                 logger.error(f"使用Open3D读取文件失败 {ply_file}: {read_e}")
                 failure_count += 1
                 continue # 处理下一个文件

            # e. 使用 Open3D 以 ASCII 格式写入
            # logger.debug(f"正在写入ASCII到: {output_file_path}")
            try:
                if is_point_cloud:
                    success = o3d.io.write_point_cloud(str(output_file_path), geometry, write_ascii=True)
                else: # 是网格
                     success = o3d.io.write_triangle_mesh(str(output_file_path), geometry, write_ascii=True)

                if success:
                    success_count += 1
                    # logger.info(f"成功转换: {ply_file.name}") # 成功信息太多，用debug级别
                    logger.debug(f"成功转换并保存: {output_file_path}")
                else:
                    logger.error(f"Open3D写入ASCII文件失败: {output_file_path}")
                    failure_count += 1
            except Exception as write_e:
                 logger.error(f"写入ASCII文件时出错 {output_file_path}: {write_e}")
                 failure_count += 1

        except Exception as e:
            logger.error(f"处理文件 {ply_file} 时发生未知错误: {e}", exc_info=True)
            failure_count += 1

    # 5. 报告总结
    logger.info("-" * 30)
    logger.info("转换过程完成。")
    logger.info(f"总文件数: {total_files}")
    logger.info(f"成功转换: {success_count}")
    logger.info(f"已是ASCII格式跳过: {skipped_ascii}")
    logger.info(f"转换失败: {failure_count}")
    logger.info(f"转换后的文件保存在: {output_dir_path.resolve()}")
    logger.info("-" * 30)

# --- 命令行参数解析和入口 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将指定目录（及其子目录）下的二进制PLY文件批量转换为ASCII PLY格式。")
    parser.add_argument(
        "-s", "--source",
        type=str,
        default=DEFAULT_SOURCE_DIR,
        help=f"包含二进制PLY文件的源目录路径 (默认: {DEFAULT_SOURCE_DIR})"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"保存转换后ASCII PLY文件的输出目录路径 (默认: {DEFAULT_OUTPUT_DIR})"
    )

    args = parser.parse_args()

    # 将输入路径转换为 Path 对象
    source_directory = Path(args.source).resolve() # 获取绝对路径
    output_directory = Path(args.output).resolve() # 获取绝对路径

    # 执行转换
    convert_ply_binary_to_ascii(source_directory, output_directory)