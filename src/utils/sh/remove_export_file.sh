#!/bin/bash

# ------------------------------------
#  脚本配置
# ------------------------------------

# 要清理数据的 Docker 容器的 ID 或名称
CONTAINER_ID="a2949a7ee8c8"  # 请替换为你的 Docker 容器 ID 或名称

# 容器内要清理的目录的绝对路径
DIRECTORY_TO_CLEAN="./data/cache/export"  #  请替换为容器内你要清理的目录的绝对路径
                                           #  例如： /app/cache  或者 /home/user/temp_data

# ------------------------------------
#  脚本主体
# ------------------------------------

TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
echo "$TIMESTAMP - 开始清理容器 '$CONTAINER_ID' 中目录 '$DIRECTORY_TO_CLEAN' 的数据..."

# 检查目录是否存在于容器内，如果不存在则跳过清理
if ! docker exec $CONTAINER_ID test -d "$DIRECTORY_TO_CLEAN"; then
  TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
  echo "$TIMESTAMP - 目录 '$DIRECTORY_TO_CLEAN' 在容器 '$CONTAINER_ID' 中不存在，跳过清理。"
  exit 0  #  目录不存在不是错误，脚本正常退出
fi

# 执行删除目录及其内容的命令
TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
echo "$TIMESTAMP - 正在清理容器 '$CONTAINER_ID' 中的目录 '$DIRECTORY_TO_CLEAN'..."
docker exec $CONTAINER_ID rm -rf "$DIRECTORY_TO_CLEAN"

# 检查删除命令是否执行成功
if [ $? -ne 0 ]; then
  TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
  echo "$TIMESTAMP - 错误：清理容器 '$CONTAINER_ID' 中的目录 '$DIRECTORY_TO_CLEAN' 失败！"
  exit 1 #  删除失败，脚本以错误码退出
fi

TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")
echo "$TIMESTAMP - 成功清理容器 '$CONTAINER_ID' 中的目录 '$DIRECTORY_TO_CLEAN'。"

exit 0 # 脚本成功退出