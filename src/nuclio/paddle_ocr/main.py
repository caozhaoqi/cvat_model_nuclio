# -*- coding: utf-8 -*-
"""
Time:     2025/4/17 10:01
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     main.py
date:     2025/4/17.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# main.py (修复 paddleocr.lang 属性错误)
import os
import json
import base64
import io
import logging
import time
import numpy as np
import cv2
import nuclio_sdk

try:
    from paddleocr import PaddleOCR
except ImportError:
    print("Error: paddleocr library not found.")
    raise

ocr_engine = None
# --- 新增: 全局变量存储初始化时的配置 ---
initialized_lang = None
initialized_use_angle_cls = None

def init_context(context):
    global ocr_engine, initialized_lang, initialized_use_angle_cls # 修改全局变量列表
    context.logger.info("--- 开始初始化 PaddleOCR 上下文 (CPU) ---")

    lang = os.getenv("OCR_LANGUAGE", "ch")
    use_angle_cls_str = os.getenv("USE_ANGLE_CLS", "true").lower()
    use_angle_cls = use_angle_cls_str == "true"
    use_gpu = False

    context.logger.info(f"语言: {lang}")
    context.logger.info(f"使用方向分类: {use_angle_cls}")
    context.logger.info(f"使用 GPU: {use_gpu}")

    try:
        start_time = time.time()
        context.logger.info("正在初始化 PaddleOCR 引擎...")
        temp_ocr_engine = PaddleOCR(use_angle_cls=use_angle_cls, lang=lang, use_gpu=use_gpu, show_log=False)
        load_time = time.time() - start_time
        context.logger.info(f"PaddleOCR 引擎初始化成功，耗时 {load_time:.2f} 秒。")

        # 将引擎和初始化时使用的配置存储在 context 中
        context.user_data.ocr_engine = temp_ocr_engine
        context.user_data.initialized_lang = lang # <-- 存储语言
        context.user_data.initialized_use_angle_cls = use_angle_cls # <-- 存储角度分类设置

        # 更新全局变量 (可选，但保持一致性)
        ocr_engine = temp_ocr_engine
        initialized_lang = lang
        initialized_use_angle_cls = use_angle_cls

    except Exception as e:
        context.logger.error(f"初始化 PaddleOCR 引擎失败: {e}")
        raise RuntimeError(f"初始化 PaddleOCR 失败: {e}")

    context.logger.info("--- 初始化上下文结束 ---")


def handler(context, event):
    context.logger.info("收到 PaddleOCR 推理请求。")

    # 检查引擎是否已加载
    if not hasattr(context.user_data, 'ocr_engine') or context.user_data.ocr_engine is None:
        context.logger.error("PaddleOCR 引擎未加载。无法处理请求。")
        return context.Response(body="内部服务器错误：OCR 引擎未初始化",
                                content_type='text/plain',
                                status_code=500)
    if not hasattr(context.user_data, 'initialized_lang') or not hasattr(context.user_data, 'initialized_use_angle_cls'):
         context.logger.error("引擎配置信息未在 context 中找到。")
         # 可以选择继续使用默认值或报错
         # return context.Response(body="内部服务器错误：引擎配置丢失", status_code=500)
         # 或者使用全局变量作为后备
         if initialized_lang is None or initialized_use_angle_cls is None:
              return context.Response(body="内部服务器错误：引擎配置丢失", status_code=500)


    ocr_engine_local = context.user_data.ocr_engine
    # --- 从 context 获取初始化时的配置 ---
    engine_lang = context.user_data.initialized_lang
    engine_use_angle_cls = context.user_data.initialized_use_angle_cls

    try:
        # --- 1. 解析输入 ---
        context.logger.debug("解析输入...")
        # ... (解析 data, image_b64 的代码保持不变) ...
        if isinstance(event.body, dict):
            data = event.body
        elif isinstance(event.body, bytes):
             try: data = json.loads(event.body.decode('utf-8'))
             except Exception as e: raise ValueError(f"无法解析 JSON body: {e}")
        else: raise ValueError(f"不支持的 body 类型: {type(event.body)}")

        if data is None or 'image' not in data:
            raise ValueError("请求 JSON body 中缺少 'image' 键")

        image_b64 = data['image']
        if not isinstance(image_b64, str):
             raise ValueError("'image' 键的值必须是 Base64 编码的字符串")

        # (可选) 获取请求参数
        lang_req = data.get('language', engine_lang) # 默认使用引擎初始化的语言
        use_angle_cls_req_str = data.get('use_angle_cls', str(engine_use_angle_cls)).lower()
        use_angle_cls_req = use_angle_cls_req_str == "true"

        # *** 修改点: 移除直接访问 ocr_engine_local.lang 和 .use_angle_cls ***
        # 使用从 context (或全局变量) 获取的引擎配置进行比较
        if engine_lang != lang_req or engine_use_angle_cls != use_angle_cls_req:
             context.logger.info(f"请求参数与当前引擎配置不符 (Lang: {lang_req} vs {engine_lang}, Cls: {use_angle_cls_req} vs {engine_use_angle_cls}). "
                                   f"将使用引擎的当前配置 (Lang={engine_lang}, Cls={engine_use_angle_cls}) 进行推理。")
        # 决定最终用于推理的参数 (强制使用引擎初始化时的配置)
        lang_to_use = engine_lang
        use_angle_cls_to_use = engine_use_angle_cls


        # --- 2. 解码图像 ---
        context.logger.debug("解码 Base64 图像...")
        # ... (解码图像的代码保持不变) ...
        image_bytes = base64.b64decode(image_b64)
        img_arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if img_bgr is None: raise ValueError("无法解码图像数据")
        context.logger.info(f"收到图像，尺寸: {img_bgr.shape[:2]}")


        # --- 3. 执行 PaddleOCR 推理 ---
        start_ocr_time = time.time()
        context.logger.info(f"开始 PaddleOCR 推理 (使用配置 Lang={lang_to_use}, Cls={use_angle_cls_to_use})...")
        # 使用引擎配置进行推理
        result = ocr_engine_local.ocr(img_bgr, cls=use_angle_cls_to_use)
        ocr_time = time.time() - start_ocr_time
        context.logger.info(f"OCR 推理完成，耗时 {ocr_time:.2f} 秒。")

        # --- 4. 格式化结果为 JSON ---
        # ... (格式化 JSON 的代码保持不变) ...
        output_data = []
        ocr_lines = result[0] if result and result[0] is not None else []
        for line in ocr_lines:
            try:
                box_points = line[0]
                text, score = line[1]
                box_int = [[int(p[0]), int(p[1])] for p in box_points]
                output_data.append({"box": box_int, "text": text, "confidence": float(score)})
            except (IndexError, TypeError, ValueError) as format_err:
                context.logger.info(f"跳过格式错误的 OCR 结果行: {line}. Error: {format_err}")
        context.logger.info(f"准备了 {len(output_data)} 个检测结果用于 JSON 响应。")


        # --- 5. 返回 JSON 结果 ---
        response_body = json.dumps(output_data, ensure_ascii=False)
        return context.Response(body=response_body,
                                content_type='application/json',
                                status_code=200)

    # --- 统一的错误处理 (保持不变) ---
    except (base64.binascii.Error, ValueError, json.JSONDecodeError) as req_err:
        context.logger.error(f"处理请求时出错: {req_err}")
        return context.Response(body=f"Bad Request or Value Error: {req_err}",
                                content_type='text/plain', status_code=400)
    except Exception as e:
        context.logger.error(f"处理请求时发生意外错误: {e}")
        return context.Response(body=f"Internal server error: {e}",
                                content_type='text/plain', status_code=500)

