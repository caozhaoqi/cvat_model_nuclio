# -*- coding: utf-8 -*-
"""
Time:     2025/4/16 11:42
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     main.py
date:     2025/4/16.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
# main.py (适配 Chat-UniVi, CPU 推理, 模型来自镜像内固定路径)
import os
import json
import base64
import io
import time
import tempfile # 用于保存临时视频文件
import numpy as np
import torch
from PIL import Image
import nuclio_sdk
import logging

# --- Chat-UniVi Specific Imports ---
# 假设 ChatUniVi 库代码与 main.py 一起被打包或在 PYTHONPATH 中
# 你需要将 ChatUniVi 项目的 Python 代码（包含 constants, conversation, model, utils, mm_utils 等）
# 放在与 main.py 和 function.yaml 同级的目录下，或者确保它们在 Python 路径中。
try:
    from ChatUniVi.constants import (
        IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN,
        DEFAULT_IM_END_TOKEN, DEFAULT_IMAGE_TOKEN, MAX_IMAGE_LENGTH
    )
    from ChatUniVi.conversation import conv_templates, SeparatorStyle
    from ChatUniVi.model.builder import load_pretrained_model
    from ChatUniVi.utils import disable_torch_init
    from ChatUniVi.mm_utils import (
        tokenizer_image_token, KeywordsStoppingCriteria
        # get_model_name_from_path # 这个可能不需要，因为我们在env中指定路径
    )
    # 需要 decord 库来解码视频
    from decord import VideoReader, cpu as decord_cpu # 重命名避免与 torch cpu 冲突
except ImportError as e:
    # 在 init_context 外面处理导入错误可能更好，或者在 init_context 中捕捉
    print(f"Error importing ChatUniVi modules: {e}")
    print("Ensure the ChatUniVi library code is in the correct location relative to main.py or in PYTHONPATH.")
    # 可能需要在这里引发一个错误或设置一个标志，防止服务启动
    # raise e # 取消注释以强制失败

# --- 全局变量 ---
model = None
tokenizer = None
image_processor = None
device = torch.device("cpu") # 固定为 CPU

# --- Chat-UniVi 推理参数 (可考虑通过环境变量或请求体传入) ---
MAX_FRAMES = 100       # 最大处理帧数
VIDEO_FRAMERATE = 1    # 每秒采样帧数
CONV_MODE = "simple"   # 对话模板
TEMPERATURE = 0.2
TOP_P = None
NUM_BEAMS = 1
MAX_NEW_TOKENS = 1024

# --- 辅助函数: 视频解码 (来自参考代码，稍作修改) ---
def _get_rawvideo_dec(video_path, image_processor_func, context: nuclio_sdk.Context,
                      max_frames=MAX_FRAMES, video_framerate=VIDEO_FRAMERATE, s=None, e=None):
    """
    使用 decord 解码视频文件，提取帧，并进行预处理。
    Args:
        video_path (str): 临时视频文件的路径。
        image_processor_func: Chat-UniVi 的 image_processor 对象。
        context: Nuclio context 用于日志记录。
        max_frames (int): 最大采样帧数。
        video_framerate (int): 每秒采样帧率。
        s, e: 起始和结束时间（秒），当前未使用，保持接口一致性。
    Returns:
        tuple(torch.Tensor, int) or tuple(None, int): (预处理后的帧 Tensor, 帧数) 或 (None, 0) 如果出错。
    """
    context.logger.debug(f"Decoding video: {video_path}, Max Frames: {max_frames}, Framerate: {video_framerate}")
    # start_time, end_time 处理（当前未使用，代码保留）
    if s is None:
        start_time, end_time = None, None
    else:
        # ... (start/end time logic from reference code - not used currently) ...
        pass

    try:
        if os.path.exists(video_path):
            vreader = VideoReader(video_path, ctx=decord_cpu(0)) # 使用 decord 的 CPU 上下文
        else:
            context.logger.error(f"Temporary video file not found for decoding: {video_path}")
            return None, 0

        fps = vreader.get_avg_fps()
        f_start = 0 # 强制从头开始 (忽略 s, e)
        f_end = len(vreader) - 1
        num_frames = f_end - f_start + 1

        context.logger.debug(f"Video Info - FPS: {fps:.2f}, Total Frames: {len(vreader)}")

        if num_frames > 0:
            # T x H x W x C (as numpy arrays)
            sample_fps = int(video_framerate)
            t_stride = 1 if sample_fps <= 0 else int(round(float(fps) / sample_fps))
            t_stride = max(1, t_stride) # 确保步长至少为 1

            all_pos = list(range(f_start, f_end + 1, t_stride))
            if len(all_pos) > max_frames:
                # Uniform sampling if too many frames
                sample_pos = [all_pos[_] for _ in np.linspace(0, len(all_pos) - 1, num=max_frames, dtype=int)]
                context.logger.debug(f"Too many frames ({len(all_pos)} > {max_frames}), downsampling to {len(sample_pos)}.")
            else:
                sample_pos = all_pos
                context.logger.debug(f"Using {len(sample_pos)} frames based on framerate {video_framerate}.")

            if not sample_pos: # 如果采样后为空
                 context.logger.warn("No frames selected after sampling.")
                 return None, 0

            # 获取帧并转换为 PIL Image
            frame_data = vreader.get_batch(sample_pos).asnumpy()
            patch_images_pil = [Image.fromarray(f) for f in frame_data]

            # 使用 image_processor 进行预处理
            # (C, H, W) tensor per image
            context.logger.debug("Applying image preprocessing...")
            processed_patches = [image_processor_func.preprocess(img, return_tensors='pt')['pixel_values'][0]
                                 for img in patch_images_pil]
            if not processed_patches:
                 context.logger.warn("Preprocessing resulted in zero frames.")
                 return None, 0

            # 堆叠成 (T, C, H, W) tensor
            patch_images_tensor = torch.stack(processed_patches)
            slice_len = patch_images_tensor.shape[0]
            context.logger.debug(f"Decoding complete. Shape: {patch_images_tensor.shape}")

            return patch_images_tensor, slice_len
        else:
            context.logger.warn(f"Video has no frames or invalid range: {video_path}")
            return None, 0
    except Exception as dec_e:
        context.logger.error(f"Error during video decoding/processing: {dec_e}", exc_info=True)
        return None, 0

# --- 初始化上下文 ---
def init_context(context: nuclio_sdk.Context):
    """
    在 Worker 启动时运行一次：加载模型、分词器、图像处理器等。
    """
    global model, tokenizer, image_processor, device
    context.logger.info("--- Starting init_context for Chat-UniVi on CPU ---")

    # 1. 获取模型文件所在的基础路径 (由 function.yaml 的 COPY 和 env 设置)
    model_base_path = os.getenv("MODEL_BASE_PATH", "/opt/nuclio/model_files")
    context.logger.info(f"Model base path from environment or default: {model_base_path}")

    if not os.path.exists(model_base_path) or not os.path.isdir(model_base_path):
        context.logger.error(f"Model base directory not found or is not a directory: {model_base_path}")
        # 如果模型是内置的，找不到基础路径是致命错误
        raise FileNotFoundError(f"Required model base directory not found: {model_base_path}. Check COPY directive in function.yaml.")

    try:
        context.logger.info("Loading Chat-UniVi model components...")
        start_time = time.time()

        # 使用 Chat-UniVi 的加载函数
        model_name = "ChatUniVi" # 或根据你的模型调整
        disable_torch_init() # 可能有助于加速加载

        context.logger.info(f"Loading pretrained model '{model_name}' from path: {model_base_path}")
        # load_pretrained_model 应该能处理子文件夹结构
        # 明确指定使用 CPU
        tokenizer_loaded, model_loaded, image_processor_loaded, context_len = load_pretrained_model(
            model_base_path,
            None, # device_map - CPU only
            model_name,
            device=str(device) # 显式传递 'cpu'
        )

        # 检查加载结果
        if tokenizer_loaded is None or model_loaded is None or image_processor_loaded is None:
             raise ValueError("load_pretrained_model failed to return all components.")

        # 处理特殊 Tokens
        context.logger.info("Adding special tokens and resizing embeddings...")
        mm_use_im_start_end = getattr(model_loaded.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model_loaded.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer_loaded.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer_loaded.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model_loaded.resize_token_embeddings(len(tokenizer_loaded))
        context.logger.info("Token embeddings resized.")

        # 加载 Vision Tower (如果需要且 load_pretrained_model 没处理)
        context.logger.info("Loading vision tower...")
        vision_tower = model_loaded.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        # 确保 vision tower 也在 CPU 上 (通常 load_model 会处理好)
        vision_tower.to(device, dtype=torch.float32) # 使用 float32 for CPU
        context.logger.info("Vision tower loaded.")

        # 确保主模型也在 CPU 和 float32
        model_loaded.to(device, dtype=torch.float32)
        context.logger.info("Main model moved to CPU with float32.")

        # (参考代码中的 use_cluster bfloat16 部分已移除，因为我们强制 float32 for CPU)

        # 赋值给全局变量
        tokenizer = tokenizer_loaded
        model = model_loaded
        image_processor = image_processor_loaded # 这个是从 load_pretrained_model 返回的

        model.eval() # 设置为评估模式

        load_time = time.time() - start_time
        context.logger.info(f"Model components loaded successfully in {load_time:.2f} seconds.")

    except Exception as e:
        context.logger.error(f"Error during model initialization: {e}", exc_info=True)
        raise RuntimeError(f"Failed to initialize model: {e}")

    context.logger.info("--- init_context finished successfully ---")


# --- 推理处理函数 ---
def handler(context: nuclio_sdk.Context, event: nuclio_sdk.Event):
    """
    处理推理请求：接收 base64 视频和文本，返回生成的文本。
    """
    global model, tokenizer, image_processor, device

    if model is None or tokenizer is None or image_processor is None:
        context.logger.error("Model components not loaded in handler. Cannot handle request.")
        return nuclio_sdk.Response(body="Internal server error: Model not initialized",
                                   content_type="text/plain",
                                   status_code=500)

    temp_video_file = None # 用于确保临时文件被删除
    try:
        # 1. 解析输入
        context.logger.info("Received request. Parsing input...")
        if isinstance(event.body, bytes):
            body = json.loads(event.body.decode('utf-8'))
        else:
            body = event.body

        if 'video' not in body or 'prompt' not in body:
            return nuclio_sdk.Response(body="Bad request: 'video' (base64) and 'prompt' fields required",
                                       content_type="text/plain",
                                       status_code=400)

        video_b64 = body['video']
        qs = body['prompt'] # 用户输入的原始 prompt
        context.logger.info(f"Received prompt: '{qs[:100]}...'")

        # 2. 解码视频并保存为临时文件 (decord 需要文件路径)
        context.logger.info("Decoding base64 video...")
        video_bytes = base64.b64decode(video_b64)

        # 创建临时文件来保存视频数据
        # 使用 NamedTemporaryFile 可以自动获取路径并在结束后删除（如果需要）
        # suffix 可以帮助 decord 识别格式，如果原始格式已知
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
             tf.write(video_bytes)
             temp_video_file = tf.name # 获取临时文件路径
        context.logger.info(f"Video saved temporarily to: {temp_video_file}")

        # 3. 解码视频帧并预处理
        context.logger.info("Decoding video frames using decord...")
        start_dec = time.time()
        # 使用从 init_context 加载的 image_processor
        video_frames_tensor, slice_len = _get_rawvideo_dec(temp_video_file, image_processor, context)
        dec_time = time.time() - start_dec

        if video_frames_tensor is None or slice_len == 0:
             context.logger.error("Failed to decode video or no frames sampled.")
             # 删除临时文件
             if temp_video_file and os.path.exists(temp_video_file):
                 os.remove(temp_video_file)
             return nuclio_sdk.Response(body="Internal server error: Failed to process video",
                                       content_type="text/plain",
                                       status_code=500)
        context.logger.info(f"Video decoding finished in {dec_time:.2f} seconds. Got {slice_len} frames.")

        # 4. 构建 Prompt 和 Tokenize
        context.logger.info("Building conversation prompt and tokenizing...")
        cur_prompt = qs # 保存原始用户 prompt
        if model.config.mm_use_im_start_end:
            qs_with_tokens = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN * slice_len + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs_with_tokens = DEFAULT_IMAGE_TOKEN * slice_len + '\n' + qs

        # 使用对话模板
        conv = conv_templates[CONV_MODE].copy()
        conv.append_message(conv.roles[0], qs_with_tokens) # 添加包含图像 token 的 prompt
        conv.append_message(conv.roles[1], None) # 模型回答的位置
        prompt_final = conv.get_prompt()
        context.logger.debug(f"Final prompt with tokens: {prompt_final}")

        # Tokenize 输入
        # 注意：需要确保这里的 IMAGE_TOKEN_INDEX 是正确的
        input_ids = tokenizer_image_token(prompt_final, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0).to(device) # 添加 batch 维度并移动到 CPU

        # 准备 Stopping Criteria
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
        context.logger.info("Tokenization and prompt building complete.")

        # 5. 模型推理
        context.logger.info("Starting model inference on CPU (this may take a long time)...")
        start_inference = time.time()
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=video_frames_tensor.to(dtype=torch.float32).to(device), # 确保类型和设备正确
                do_sample=True if TEMPERATURE > 0 else False, # 根据温度决定是否采样
                temperature=TEMPERATURE,
                top_p=TOP_P,
                num_beams=NUM_BEAMS,
                # output_scores=True, # 可能增加内存消耗和时间
                # return_dict_in_generate=True, # 可能增加内存消耗和时间
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True, # 在 generate 内部使用 cache
                stopping_criteria=[stopping_criteria]
            )
        inference_time = time.time() - start_inference
        context.logger.info(f"Inference finished in {inference_time:.2f} seconds.")

        # 清理临时视频文件
        if temp_video_file and os.path.exists(temp_video_file):
             context.logger.debug(f"Removing temporary video file: {temp_video_file}")
             os.remove(temp_video_file)
             temp_video_file = None # 标记已删除

        # 6. 解码输出
        context.logger.info("Decoding output tokens...")
        # output_ids 可能仍然包含输入部分，需要去除
        input_token_len = input_ids.shape[1]
        # 获取生成的 token IDs (去除输入部分)
        # output_ids 在 generate 时可能不是字典，直接是 tensor，取决于 return_dict_in_generate
        # 假设 output_ids 是 [batch_size, sequence_length] 的 tensor
        generated_output_ids = output_ids[0, input_token_len:] # 取 batch 0，并去除输入 token

        # 解码
        outputs = tokenizer.decode(generated_output_ids, skip_special_tokens=True)
        outputs = outputs.strip()
        # 去除可能的停止符
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()

        context.logger.info(f"Generated response: {outputs[:150]}...") # Log 部分结果

        # 7. 返回结果
        return nuclio_sdk.Response(body=json.dumps({"response": outputs}),
                                   content_type="application/json",
                                   status_code=200)

    except json.JSONDecodeError:
         context.logger.warn("Failed to decode request JSON body", exc_info=True)
         if temp_video_file and os.path.exists(temp_video_file): os.remove(temp_video_file) # 清理
         return nuclio_sdk.Response(body="Bad request: Invalid JSON format",
                                   content_type="text/plain",
                                   status_code=400)
    except FileNotFoundError as fnf_e: # 捕捉 init_context 中可能的错误
        context.logger.error(f"File not found error during processing: {fnf_e}", exc_info=True)
        if temp_video_file and os.path.exists(temp_video_file): os.remove(temp_video_file) # 清理
        return nuclio_sdk.Response(body=f"Internal server error: Required file not found - {fnf_e}",
                                  content_type="text/plain",
                                  status_code=500)
    except ValueError as ve:
         context.logger.error(f"Value error during processing: {ve}", exc_info=True)
         if temp_video_file and os.path.exists(temp_video_file): os.remove(temp_video_file) # 清理
         return nuclio_sdk.Response(body=f"Internal server error: Configuration or processing error - {ve}",
                                   content_type="text/plain",
                                   status_code=500)
    except Exception as e:
        context.logger.error(f"An unexpected error occurred in handler: {e}", exc_info=True)
        if temp_video_file and os.path.exists(temp_video_file): os.remove(temp_video_file) # 确保清理
        return nuclio_sdk.Response(body=f"Internal server error: {e}",
                                   content_type="text/plain",
                                   status_code=500)
    finally:
        # 再次确保临时文件被删除，即使发生未捕获的错误
        if temp_video_file and os.path.exists(temp_video_file):
            try:
                context.logger.debug(f"Ensuring removal of temporary file in finally block: {temp_video_file}")
                os.remove(temp_video_file)
            except Exception as final_rm_err:
                context.logger.warn(f"Failed to remove temp file in finally block: {final_rm_err}")