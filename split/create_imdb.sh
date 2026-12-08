#!/bin/bash

# 设置错误退出
set -e

# 定义路径
IMAGE_DIR="/mnt/e/xyl/scene-graph-TF-release_vg/data_tools/VG/images"
METADATA_FILE="/mnt/e/xyl/scene-graph-TF-release_vg/data_tools/VG/image_data.json"
OUTPUT_H5="imdb_1024.h5"
IMAGE_SIZE=1024
NUM_WORKERS=4

# 检查输入文件和目录是否存在
if [ ! -d "$IMAGE_DIR" ]; then
    echo "错误：图片目录 $IMAGE_DIR 不存在"
    exit 1
fi
if [ ! -f "$METADATA_FILE" ]; then
    echo "错误：元数据文件 $METADATA_FILE 不存在"
    exit 1
fi

# 统计图片数量
IMAGE_COUNT=$(ls -1 "$IMAGE_DIR"/*.jpg 2>/dev/null | wc -l)
echo "找到 $IMAGE_COUNT 张图片"

# 检查元数据
python -c "import json; data = json.load(open('$METADATA_FILE')); print('元数据包含 %d 张图片' % len(data)); print('前2条记录:', data[:2])"

# 运行 vg_to_imdb.py
python vg_to_imdb.py \
    --image_dir "$IMAGE_DIR" \
    --metadata_input "$METADATA_FILE" \
    --imh5_dir "." \
    --image_size "$IMAGE_SIZE" \
    --num_workers "$NUM_WORKERS"

# 验证输出文件
if [ -f "$OUTPUT_H5" ]; then
    echo "成功生成 $OUTPUT_H5"
    python -c "import h5py; f = h5py.File('$OUTPUT_H5', 'r'); print('Keys:', list(f.keys())); print('Images shape:', f['images'].shape); print('Image IDs:', f['image_ids'][:]); f.close()"
else
    echo "错误：未能生成 $OUTPUT_H5"
    exit 1
fi