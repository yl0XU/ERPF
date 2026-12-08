#!/bin/bash
set -e

OUT_PATH=.
N_OBJ=0  # 禁用对象数量限制
N_REL=0  # 禁用谓词数量限制
H5=VG-SGG.h5
JSON=VG-SGG-dicts.json
FRAC=1
IMDB=imdb_1024.h5

# 检查输入文件
for file in "$IMDB" VG/objects.json VG/relationships.json VG/image_data.json; do
    if [ ! -f "$file" ]; then
        echo "错误：文件 $file 不存在"
        exit 1
    fi
done

# 检查输入文件内容
python - <<EOF
# coding=utf-8
import json
import os
for f in ['VG/objects.json', 'VG/relationships.json', 'VG/image_data.json']:
    f_path = os.path.abspath(f)
    if not os.path.exists(f_path):
        print('错误：文件 %s 不存在' % f_path)
        exit(1)
    print('打开文件: %s' % f_path)
    with open(f_path, 'r') as fp:
        data = json.load(fp)
    print('%s: %d records' % (f, len(data)))
EOF

python vg_to_roidb.py \
    --imdb "$IMDB" \
    --json_file "./$JSON" \
    --h5_file "./$H5" \
    --load_frac "$FRAC" \
    --num_objects "$N_OBJ" \
    --num_predicates "$N_REL" \
    --min_box_area_frac 0.00001 \
    --object_list "" \
    --pred_list "" \
    --use_input_split False

# 验证输出文件
if [ -f "$H5" ]; then
    echo "成功生成 $H5"
    python -c "import h5py; f = h5py.File('$H5', 'r'); print('Keys:', list(f.keys())); f.close()"
else
    echo "错误：未能生成 $H5"
    exit 1
fi
if [ -f "$JSON" ]; then
    echo "成功生成 $JSON"
else
    echo "错误：未能生成 $JSON"
    exit 1
fi