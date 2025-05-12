# -*- coding: utf-8 -*-
"""
Time:     2025/5/12 13:10
Author:   ZhaoQi Cao(Clara)
Version:  V 1.0
File:     tran_eng_lan_json.py
date:     2025/5/12.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import json
import re
import os
import logging
import sys
from tqdm import tqdm  # 用于进度条

# --- Logging Setup ---
LOG_DIR = "./logs"
LOG_FILE_NAME = "translation_all_values_v3.log"  # 使用新日志名以便区分

os.makedirs(LOG_DIR, exist_ok=True)
log_file_path = os.path.join(LOG_DIR, LOG_FILE_NAME)

# 配置根logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# 清除已存在的 handlers，避免重复添加
if logger.hasHandlers():
    logger.handlers.clear()

# 文件处理器
file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# 控制台处理器
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setLevel(logging.INFO)
stream_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler.setFormatter(stream_formatter)
logger.addHandler(stream_handler)

# 获取此模块的logger实例
module_logger = logging.getLogger(__name__)


def load_json_file(json_filepath):
    """加载 JSON 文件内容"""
    module_logger.info(f"正在加载 JSON 文件: {json_filepath}")
    try:
        with open(json_filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        module_logger.info(f"JSON 文件加载成功: {json_filepath}")
        return data
    except FileNotFoundError:
        module_logger.error(f"JSON 文件未找到 - {json_filepath}")
        return None
    except json.JSONDecodeError as e:
        module_logger.error(f"JSON 文件格式无效 - {json_filepath}: {e}")
        return None
    except Exception as e:
        module_logger.error(f"加载 JSON 文件时发生未知错误 ({json_filepath}): {e}", exc_info=True)
        return None


def save_json_file(data, json_filepath):
    """保存数据到 JSON 文件"""
    module_logger.info(f"准备保存更新后的 JSON 到: {json_filepath}")
    try:
        output_dir = os.path.dirname(json_filepath)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            module_logger.info(f"已创建输出目录: {output_dir}")

        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        module_logger.info(f"已成功保存更新后的 JSON 到: {json_filepath}")
        return True
    except Exception as e:
        module_logger.error(f"保存 JSON 文件时发生错误 ({json_filepath}): {e}", exc_info=True)
        return False


def parse_mapping_file(txt_filepath):
    """
    解析 TXT 映射文件。
    会尝试匹配 'english_term (chinese_translation)' 或 'english_term （chinese_translation）'
    返回一个字典: {'english_action': '中文解释'}
    """
    module_logger.info(f"开始解析映射 TXT 文件: {txt_filepath}")
    mapping_dict = {}
    lines_processed_count = 0
    lines_skipped_count = 0
    valid_mappings_found = 0
    try:
        with open(txt_filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        with tqdm(total=len(lines), desc="解析映射文件", unit="行", leave=True) as pbar:
            for line_num, line in enumerate(lines, 1):
                pbar.update(1)
                line = line.strip()
                lines_processed_count += 1
                if not line or line.startswith('#'):
                    lines_skipped_count += 1
                    continue

                # 更严格的英文键匹配 (只允许字母、数字、下划线、连字符、空格)
                # 同时兼容中英文括号
                match = re.fullmatch(r'([a-zA-Z0-9_ -]+?)\s*[（\(](.+?)[\)）]\s*$', line)

                if match:
                    english_action = match.group(1).strip()
                    chinese_translation = match.group(2).strip()

                    if not english_action:  # 避免空键
                        module_logger.warning(f"映射文件行 {line_num}: 解析后英文键为空，已跳过: '{line}'")
                        lines_skipped_count += 1
                        continue

                    if english_action in mapping_dict:
                        module_logger.warning(
                            f"映射文件行 {line_num}: 英文动作 '{english_action}' 重复定义。将使用后出现的定义。旧值: '{mapping_dict[english_action]}', 新值: '{chinese_translation}'")
                    mapping_dict[english_action] = chinese_translation
                    valid_mappings_found += 1
                else:
                    module_logger.debug(f"映射文件行 {line_num} 格式不匹配，已跳过: '{line}'")
                    lines_skipped_count += 1

        module_logger.info(
            f"映射文件解析完成。总行数: {lines_processed_count}, 有效映射: {valid_mappings_found}, 跳过行数: {lines_skipped_count}")
        return mapping_dict
    except FileNotFoundError:
        module_logger.error(f"映射 TXT 文件未找到 - {txt_filepath}")
        return None
    except Exception as e:
        module_logger.error(f"解析映射 TXT 文件时发生未知错误 ({txt_filepath}): {e}", exc_info=True)
        return None


def translate_all_matching_values_recursive(json_data, mapping_dict, pbar=None):
    """
    递归遍历 JSON 数据，如果字典中的字符串值在 mapping_dict 中作为键存在，则替换它。
    pbar: tqdm进度条实例，用于更新。
    返回实际翻译的条目数。
    """
    translated_count_in_this_call = 0

    if isinstance(json_data, dict):
        for key in list(json_data.keys()):
            value = json_data[key]
            if isinstance(value, str):
                if value in mapping_dict:
                    original_value = value
                    json_data[key] = mapping_dict[value]
                    module_logger.debug(f"  翻译键'{key}': 值'{original_value}' -> '{json_data[key]}'")
                    if pbar:
                        pbar.update(1)
                    translated_count_in_this_call += 1
            elif isinstance(value, (dict, list)):
                translated_count_in_this_call += translate_all_matching_values_recursive(value, mapping_dict, pbar)
        return translated_count_in_this_call  # 返回字典层级的翻译总数

    elif isinstance(json_data, list):
        temp_list_translation_count = 0
        for item in json_data:
            temp_list_translation_count += translate_all_matching_values_recursive(item, mapping_dict, pbar)
        return temp_list_translation_count  # 返回列表层级的翻译总数

    return 0  # 对于非容器类型或未发生翻译的叶节点，返回0


def count_all_translatable_string_values(json_data, mapping_dict):
    """递归计算JSON数据中所有可以被翻译的字符串值的数量（即值在映射字典的键中）"""
    count = 0
    if isinstance(json_data, dict):
        for key, value in json_data.items():
            if isinstance(value, str):
                if value in mapping_dict:
                    count += 1
            elif isinstance(value, (dict, list)):
                count += count_all_translatable_string_values(value, mapping_dict)
    elif isinstance(json_data, list):
        for item in json_data:
            count += count_all_translatable_string_values(item, mapping_dict)
    return count


if __name__ == "__main__":
    module_logger.info("=" * 30 + " 全局值翻译脚本开始执行 " + "=" * 30)

    # --- 文件路径配置 ---
    json_input_filepath = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/可视化/json_annotations/人物_annotations.json"
    mapping_txt_filepath = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/可视化/动作标签标注-0508.txt"
    json_output_dir = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/可视化/json_annotations_translated/"

    base_input_filename = os.path.basename(json_input_filepath)
    name_part, ext_part = os.path.splitext(base_input_filename)
    json_output_filename = f"{name_part}_all_translated{ext_part}"
    json_output_filepath = os.path.join(json_output_dir, json_output_filename)

    module_logger.info(f"输入 JSON 文件: {json_input_filepath}")
    module_logger.info(f"映射 TXT 文件: {mapping_txt_filepath}")
    module_logger.info(f"输出 JSON 文件: {json_output_filepath}")

    json_content = load_json_file(json_input_filepath)
    if json_content is None:
        module_logger.critical("无法加载 JSON 文件，程序终止。")
        sys.exit(1)

    translation_map = parse_mapping_file(mapping_txt_filepath)
    if translation_map is None:
        module_logger.critical("无法加载或解析映射文件，程序终止。")
        sys.exit(1)

    if not translation_map:
        module_logger.warning("映射文件为空或未能解析出任何有效映射关系。JSON 文件将不会被修改。")
    else:
        module_logger.info(f"成功加载的映射关系 ({len(translation_map)} 条):")
        preview_count = 0
        for eng, chn in translation_map.items():
            if preview_count < 5 or len(translation_map) <= 10:
                module_logger.info(f"  '{eng}' -> '{chn}'")
            elif preview_count == 5:
                module_logger.info("  ... (更多映射关系未在日志中完全显示)")
            preview_count += 1

    module_logger.info(f"开始全局翻译 JSON 内容中所有可匹配的字符串值...")

    total_items_to_translate = count_all_translatable_string_values(json_content, translation_map)
    module_logger.info(f"预计将被翻译的字符串值数量: {total_items_to_translate}")

    actual_translated_count = 0  # 初始化实际翻译计数
    if total_items_to_translate > 0 and translation_map:
        with tqdm(total=total_items_to_translate, desc="全局翻译JSON", unit="值", leave=True) as pbar:
            actual_translated_count = translate_all_matching_values_recursive(json_content, translation_map, pbar)
            # 确保进度条在循环结束后达到100% (如果计数与实际翻译数匹配)
            if pbar.n < pbar.total and actual_translated_count == pbar.total:
                pbar.update(pbar.total - pbar.n)
            elif pbar.total > 0 and actual_translated_count < pbar.total:  # 预估数大于实际翻译数
                pbar.n = actual_translated_count  # 将进度条当前值设为实际翻译数
                pbar.total = actual_translated_count  # 也可将总数设为实际翻译数使之100%
                pbar.refresh()  # 刷新进度条显示
                module_logger.info(f"进度条总数已根据实际翻译数调整为: {actual_translated_count}")

        module_logger.info(f"实际翻译的条目数: {actual_translated_count}")
    elif not translation_map:
        module_logger.info("映射表为空，不执行翻译。")
    else:  # total_items_to_translate is 0
        module_logger.info(f"JSON 内容中未找到可被翻译的字符串值。")

    module_logger.info("全局翻译处理完成。")

    if save_json_file(json_content, json_output_filepath):
        module_logger.info("所有操作成功完成！")
    else:
        module_logger.error("JSON 文件保存失败。")

    module_logger.info("=" * 30 + " 全局值翻译脚本执行结束 " + "=" * 30 + "\n")
#
# if __name__ == "__main__":
#     main()