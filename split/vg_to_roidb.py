# coding=utf8
import argparse, json, string
from collections import Counter
import math
import h5py as h5
import numpy as np
import pprint

def preprocess_object_labels(data, alias_dict={}):
    for img in data:
        for obj in img['objects']:
            obj['ids'] = [obj['object_id']]
            names = []
            for name in obj['names']:
                label = sentence_preprocess(name)
                if label in alias_dict:
                    label = alias_dict[label]
                names.append(label)
            obj['names'] = names
            if not names:  # 调试：检查空名称
                print("警告：对象 %s 无有效名称: %s" % (obj['object_id'], obj))

def preprocess_predicates(data, alias_dict={}):
    for img in data:
        for relation in img['relationships']:
            predicate = sentence_preprocess(relation['predicate'])
            if predicate in alias_dict:
                predicate = alias_dict[predicate]
            relation['predicate'] = predicate
            if not predicate:  # 调试：检查空谓词
                print("警告：关系 %s 无有效谓词: %s" % (relation['relationship_id'], relation))

def extract_object_token(data, num_tokens, obj_list=[], verbose=True):
    token_counter = Counter()
    for img in data:
        for region in img['objects']:
            for name in region['names']:
                if not obj_list or name in obj_list:
                    token_counter.update([name])
    tokens = set()
    token_counter_return = {}
    for token, count in token_counter.most_common():
        tokens.add(token)
        token_counter_return[token] = count
        if num_tokens > 0 and len(tokens) == num_tokens:
            break
    if verbose:
        print('保留 %d / %d 个对象类别' % (len(tokens), len(token_counter)))
    return tokens, token_counter_return

def extract_predicate_token(data, num_tokens, pred_list=[], verbose=True):
    token_counter = Counter()
    total = 0
    for img in data:
        for relation in img['relationships']:
            predicate = relation['predicate']
            if not pred_list or predicate in pred_list:
                token_counter.update([predicate])
            total += 1
    tokens = set()
    token_counter_return = {}
    for token, count in token_counter.most_common():
        tokens.add(token)
        token_counter_return[token] = count
        if num_tokens > 0 and len(tokens) == num_tokens:
            break
    if verbose:
        print('保留 %d / %d 个谓词类别' % (len(tokens), len(token_counter)))
    return tokens, token_counter_return

def merge_duplicate_boxes(data, iou_threshold=0.7):
    def IoU(b1, b2):
        if b1[2] <= b2[0] or b1[3] <= b2[1] or b1[0] >= b2[2] or b1[1] >= b2[3]:
            return 0
        b1b2 = np.vstack([b1, b2])
        minc = np.min(b1b2, 0)
        maxc = np.max(b1b2, 0)
        union_area = (maxc[2] - minc[0]) * (maxc[3] - minc[1])
        int_area = (minc[2] - maxc[0]) * (minc[3] - maxc[1])
        return float(int_area) / float(union_area)

    def to_x1y1x2y2(obj):
        x1 = obj['x']
        y1 = obj['y']
        x2 = obj['x'] + obj['w']
        y2 = obj['y'] + obj['h']
        return np.array([x1, y1, x2, y2], dtype=np.int32)

    def inside(b1, b2):
        return b1[0] >= b2[0] and b1[1] >= b2[1] and b1[2] <= b2[2] and b1[3] <= b2[3]

    def overlap(obj1, obj2):
        b1 = to_x1y1x2y2(obj1)
        b2 = to_x1y1x2y2(obj2)
        iou = IoU(b1, b2)
        if all(b1 == b2) or iou > iou_threshold:
            return 1
        elif (inside(b1, b2) or inside(b2, b1)) and obj1['names'][0] == obj2['names'][0]:
            return 2
        elif iou > 0.6 and obj1['names'][0] == obj2['names'][0]:
            return 3
        else:
            return 0

    num_merged = {1: 0, 2: 0, 3: 0}
    print('合并边界框...')
    for img in data:
        objs = img['objects']
        num_obj = len(objs)
        for i in range(num_obj):
            if 'M_TYPE' in objs[i]:
                continue
            merged_objs = []
            for j in range(i + 1, num_obj):
                if 'M_TYPE' in objs[j]:
                    continue
                overlap_type = overlap(objs[i], objs[j])
                if overlap_type > 0:
                    objs[j]['M_TYPE'] = overlap_type
                    merged_objs.append(objs[j])
            objs[i]['mobjs'] = merged_objs

        filtered_objs = []
        merged_num_obj = 0
        for obj in objs:
            if 'M_TYPE' not in obj:
                ids = [obj['object_id']]
                dims = [to_x1y1x2y2(obj)]
                prominent_type = 1
                for mo in obj['mobjs']:
                    ids.append(mo['object_id'])
                    obj['names'].extend(mo['names'])
                    dims.append(to_x1y1x2y2(mo))
                    if mo['M_TYPE'] > prominent_type:
                        prominent_type = mo['M_TYPE']
                merged_num_obj += len(ids)
                obj['ids'] = ids
                mdims = np.zeros(4)
                if prominent_type > 1:
                    mdims[:2] = np.min(np.vstack(dims)[:, :2], 0)
                    mdims[2:] = np.max(np.vstack(dims)[:, 2:], 0)
                else:
                    mdims = np.mean(np.vstack(dims), 0)
                obj['x'] = int(mdims[0])
                obj['y'] = int(mdims[1])
                obj['w'] = int(mdims[2] - mdims[0])
                obj['h'] = int(mdims[3] - mdims[1])
                num_merged[prominent_type] += len(obj['mobjs'])
                obj['mobjs'] = None
                obj['names'] = list(set(obj['names']))
                filtered_objs.append(obj)
            else:
                assert 'mobjs' not in obj
        img['objects'] = filtered_objs
        assert merged_num_obj == num_obj
    print('# 合并边界框类型统计:')
    print(num_merged)

def build_token_dict(vocab):
    token_to_idx, idx_to_token = {}, {}
    next_idx = 1
    vocab_sorted = sorted(list(vocab))
    for token in vocab_sorted:
        token_to_idx[token] = next_idx
        idx_to_token[next_idx] = token
        next_idx += 1
    return token_to_idx, idx_to_token

def encode_box(region, org_h, org_w, im_long_size):
    x = region['x']
    y = region['y']
    w = region['w']
    h = region['h']
    if w <= 0 or h <= 0:
        print("警告：对象 %s 边界框无效 (x=%d, y=%d, w=%d, h=%d)，设置为最小值" % (region.get('object_id', '未知'), x, y, w, h))
        w = max(w, 1)
        h = max(h, 1)
    scale = float(im_long_size) / max(org_h, org_w)
    image_size = im_long_size
    x, y = math.floor(scale * (region['x'] - 1)), math.floor(scale * (region['y'] - 1))
    w, h = math.ceil(scale * region['w']), math.ceil(scale * region['h'])
    if w <= 0 or h <= 0:
        print("警告：对象 %s 缩放后边界框无效 (x=%d, y=%d, w=%d, h=%d)，设置为最小值" % (region.get('object_id', '未知'), x, y, w, h))
        w = max(w, 1)
        h = max(h, 1)
    if x < 0: x = 0
    if y < 0: y = 0
    if x > image_size - 2: x = image_size - 2
    if y > image_size - 2: y = image_size - 2
    if x + w >= image_size: w = image_size - x
    if y + h >= image_size: h = image_size - y
    if w <= 0 or h <= 0:
        print("警告：对象 %s 边界调整后无效 (x=%d, y=%d, w=%d, h=%d)，设置为最小值" % (region.get('object_id', '未知'), x, y, w, h))
        w = max(w, 1)
        h = max(h, 1)
    box = np.asarray([x + math.floor(w / 2), y + math.floor(h / 2), w, h], dtype=np.int32)
    return box

def encode_objects(obj_data, token_to_idx, token_counter, org_h, org_w, im_long_sizes):
    encoded_labels = []
    encoded_boxes = {size: [] for size in im_long_sizes}
    im_to_first_obj = np.zeros(len(obj_data), dtype=np.int32)
    im_to_last_obj = np.zeros(len(obj_data), dtype=np.int32)
    obj_counter = 0
    for i, img in enumerate(obj_data):
        im_to_first_obj[i] = obj_counter
        img['id_to_idx'] = {}
        for obj in img['objects']:
            max_occur = 0
            obj_label = None
            for name in obj['names']:
                if name in token_to_idx and token_counter[name] > max_occur:
                    obj_label = name
                    max_occur = token_counter[obj_label]
            if obj_label is not None:
                for size in im_long_sizes:
                    encoded_boxes[size].append(encode_box(obj, org_h[i], org_w[i], size))
                encoded_labels.append(token_to_idx[obj_label])
                for obj_id in obj['ids']:
                    img['id_to_idx'][obj_id] = obj_counter
                obj_counter += 1
            else:
                print("跳过对象 %s，无有效标签: %s" % (obj['object_id'], obj['names']))
        if im_to_first_obj[i] == obj_counter:
            im_to_first_obj[i] = -1
            im_to_last_obj[i] = -1
        else:
            im_to_last_obj[i] = obj_counter - 1
    for k, boxes in encoded_boxes.items():
        encoded_boxes[k] = np.vstack(boxes) if boxes else np.zeros((0, 4), dtype=np.int32)
    return np.vstack(encoded_labels) if encoded_labels else np.zeros((0,), dtype=np.int32), encoded_boxes, im_to_first_obj, im_to_last_obj

def encode_relationship(sub_id, obj_id, id_to_idx):
    sub_idx = id_to_idx[sub_id]
    obj_idx = id_to_idx[obj_id]
    return np.asarray([sub_idx, obj_idx], dtype=np.int32)

def encode_relationships(rel_data, token_to_idx, obj_data):
    encoded_pred = []
    encoded_rel = []
    im_to_first_rel = np.zeros(len(rel_data), dtype=np.int32)
    im_to_last_rel = np.zeros(len(rel_data), dtype=np.int32)
    rel_idx_counter = 0
    no_rel_counter = 0
    obj_filtered = 0
    predicate_filtered = 0
    duplicate_filtered = 0
    for i, img in enumerate(rel_data):
        im_to_first_rel[i] = rel_idx_counter
        id_to_idx = obj_data[i]['id_to_idx']
        for relation in img['relationships']:
            subj = relation['subject']
            obj = relation['object']
            predicate = relation['predicate']
            subj_id = subj['object_id']
            obj_id = obj['object_id']
            if subj_id not in id_to_idx or obj_id not in id_to_idx:
                obj_filtered += 1
                print("关系 %s 过滤：对象 %s 或 %s 未找到" % (relation['relationship_id'], subj_id, obj_id))
                continue
            elif predicate not in token_to_idx:
                predicate_filtered += 1
                print(u"关系 %s 过滤：谓词 %s 未找到" % (unicode(relation['relationship_id']), unicode(predicate)))
                continue
            elif id_to_idx[subj_id] == id_to_idx[obj_id]:
                duplicate_filtered += 1
                continue
            else:
                encoded_pred.append(token_to_idx[predicate])
                encoded_rel.append(encode_relationship(subj_id, obj_id, id_to_idx))
                rel_idx_counter += 1
        if im_to_first_rel[i] == rel_idx_counter:
            im_to_first_rel[i] = -1
            im_to_last_rel[i] = -1
            no_rel_counter += 1
        else:
            im_to_last_rel[i] = rel_idx_counter - 1
    print('%d 个关系因对象过滤' % obj_filtered)
    print('%d 个关系因谓词过滤' % predicate_filtered)
    print('%d 个关系因重复过滤' % duplicate_filtered)
    print('%d 个关系保留' % len(encoded_pred))
    print('%d / %d 张图片有有效关系' % (len(rel_data) - no_rel_counter, len(rel_data)))
    if not encoded_pred:
        print("警告：无有效关系，返回空数组")
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 2), dtype=np.int32), im_to_first_rel, im_to_last_rel
    return np.vstack(encoded_pred), np.vstack(encoded_rel), im_to_first_rel, im_to_last_rel

def sentence_preprocess(phrase):
    replacements = {
        '½': 'half', '—': '-', '™': '', '¢': 'cent', 'ç': 'c',
        'û': 'u', 'é': 'e', '°': ' degree', 'è': 'e', '…': '',
    }
    phrase = phrase.encode('utf-8').lstrip(' ').rstrip(' ')
    for k, v in replacements.iteritems():
        phrase = phrase.replace(k, v)
    return str(phrase).lower().translate(None, string.punctuation).decode('utf-8', 'ignore')

def encode_splits(obj_data, opt=None):
    split = np.zeros(len(obj_data), dtype=np.int32)
    for i in range(len(obj_data)):
        if i < 38:
            split[i] = 0  # 训练集
        elif i < 49:
            split[i] = 2  # 测试集
        else:  # 最后 1 张为验证集
            split[i] = 1  # 验证集
    print('分配 %d/%d/%d 到训练/验证/测试集' % (np.sum(split == 0), np.sum(split == 1), np.sum(split == 2)))
    return split

def make_alias_dict(dict_file):
    out_dict = {}
    vocab = []
    for line in open(dict_file, 'r'):
        alias = line.strip('\n').strip('\r').split(',')
        alias_target = alias[0] if alias[0] not in out_dict else out_dict[alias[0]]
        for a in alias:
            out_dict[a] = alias_target
        vocab.append(alias_target)
    return out_dict, vocab

def make_list(list_file):
    return [line.strip('\n').strip('\r') for line in open(list_file)]

def filter_object_boxes(data, heights, widths, area_frac_thresh):
    thresh_count = 0
    all_count = 0
    for i, img in enumerate(data):
        filtered_obj = []
        area = float(heights[i] * widths[i])
        for obj in img['objects']:
            if obj['w'] <= 0 or obj['h'] <= 0:
                print("过滤对象 %s：无效边界框 (w=%d, h=%d)" % (obj['object_id'], obj['w'], obj['h']))
            elif float(obj['h'] * obj['w']) > area * area_frac_thresh:
                filtered_obj.append(obj)
                thresh_count += 1
            else:
                print("过滤对象 %s：面积 %d 小于阈值 %d" % (obj['object_id'], obj['h'] * obj['w'], area * area_frac_thresh))
            all_count += 1
        img['objects'] = filtered_obj
    print('边界框过滤：保留 %d/%d 个边界框' % (thresh_count, all_count))

def filter_by_idx(data, valid_list):
    return [data[i] for i in valid_list]

def obj_rel_cross_check(obj_data, rel_data, verbose=False):
    num_img = len(obj_data)
    num_correct = 0
    total_rel = 0
    for i in range(num_img):
        assert obj_data[i]['image_id'] == rel_data[i]['image_id']
        objs = obj_data[i]['objects']
        rels = rel_data[i]['relationships']
        ids = [obj['object_id'] for obj in objs]
        for rel in rels:
            if rel['subject']['object_id'] in ids and rel['object']['object_id'] in ids:
                num_correct += 1
            elif verbose:
                if rel['subject']['object_id'] not in ids:
                    print("%s 未在图片 %d 中找到" % (rel['subject']['object_id'], i))
                if rel['object']['object_id'] not in ids:
                    print("%s 未在图片 %d 中找到" % (rel['object']['object_id'], i))
            total_rel += 1
    print('交叉检查：%d/%d 个关系正确' % (num_correct, total_rel))

def sync_objects(obj_data, rel_data):
    num_img = len(obj_data)
    for i in range(num_img):
        assert obj_data[i]['image_id'] == rel_data[i]['image_id']
        objs = obj_data[i]['objects']
        rels = rel_data[i]['relationships']
        ids = [obj['object_id'] for obj in objs]
        for rel in rels:
            if rel['subject']['object_id'] not in ids:
                rel_obj = rel['subject']
                rel_obj['names'] = [rel_obj.get('name', 'unknown')]
                objs.append(rel_obj)
                print("同步：添加主体对象 %s 到图片 %d" % (rel_obj['object_id'], i))
            if rel['object']['object_id'] not in ids:
                rel_obj = rel['object']
                rel_obj['names'] = [rel_obj.get('name', 'unknown')]
                objs.append(rel_obj)
                print("同步：添加客体对象 %s 到图片 %d" % (rel_obj['object_id'], i))
        obj_data[i]['objects'] = objs

def main(args):
    print('开始处理')
    pprint.pprint(vars(args))
    obj_alias_dict, obj_vocab_list = make_alias_dict(args.object_alias) if args.object_alias else ({}, [])
    print('使用对象别名: %s' % args.object_alias)
    pred_alias_dict, pred_vocab_list = make_alias_dict(args.pred_alias) if args.pred_alias else ({}, [])
    print('使用谓词别名: %s' % args.pred_alias)
    obj_list = make_list(args.object_list) if args.object_list else []
    print('使用对象列表: %s, 包含 %d 个类别' % (args.object_list, len(obj_list)))
    pred_list = make_list(args.pred_list) if args.pred_list else []
    print('使用谓词列表: %s, 包含 %d 个类别' % (args.pred_list, len(pred_list)))
    print('加载 JSON 文件...')
    obj_data = json.load(open(args.object_input))
    rel_data = json.load(open(args.relationship_input))
    img_data = json.load(open(args.metadata_input))
    assert len(rel_data) == len(obj_data) == len(img_data)
    print('读取图片数据库: %s' % args.imdb)
    imdb = h5.File(args.imdb, 'r')
    num_im, _, _, _ = imdb['images'].shape
    img_long_sizes = [512, 1024]
    valid_im_idx = imdb['valid_idx'][:]
    img_ids = imdb['image_ids'][:]
    obj_data = filter_by_idx(obj_data, valid_im_idx)
    rel_data = filter_by_idx(rel_data, valid_im_idx)
    img_data = filter_by_idx(img_data, valid_im_idx)
    for i in range(num_im):
        assert obj_data[i]['image_id'] == rel_data[i]['image_id'] == img_data[i]['image_id'] == img_ids[i]
    if args.load_frac < 1:
        num_im = int(num_im * args.load_frac)
        obj_data = obj_data[:num_im]
        rel_data = rel_data[:num_im]
    print('处理 %d 张图片' % num_im)
    sync_objects(obj_data, rel_data)
    obj_rel_cross_check(obj_data, rel_data, verbose=True)
    preprocess_object_labels(obj_data, alias_dict=obj_alias_dict)
    preprocess_predicates(rel_data, alias_dict=pred_alias_dict)
    heights, widths = imdb['original_heights'][:], imdb['original_widths'][:]
    if args.min_box_area_frac > 0:
        print('以 %f 面积比例阈值过滤边界框' % args.min_box_area_frac)
        filter_object_boxes(obj_data, heights, widths, args.min_box_area_frac)
    merge_duplicate_boxes(obj_data, iou_threshold=0.7)
    object_tokens, object_token_counter = extract_object_token(obj_data, args.num_objects, obj_list)
    label_to_idx, idx_to_label = build_token_dict(object_tokens)
    predicate_tokens, predicate_token_counter = extract_predicate_token(rel_data, args.num_predicates, pred_list)
    predicate_to_idx, idx_to_predicate = build_token_dict(predicate_tokens)
    print('对象类别:')
    print(object_token_counter)
    print('关系谓词:')
    print(predicate_token_counter)
    f = h5.File(args.h5_file, 'w')
    encoded_label, encoded_boxes, im_to_first_obj, im_to_last_obj = encode_objects(
        obj_data, label_to_idx, object_token_counter, heights, widths, img_long_sizes)
    f.create_dataset('labels', data=encoded_label)
    for k, boxes in encoded_boxes.items():
        f.create_dataset('boxes_%d' % k, data=boxes)
    f.create_dataset('img_to_first_box', data=im_to_first_obj)
    f.create_dataset('img_to_last_box', data=im_to_last_obj)
    encoded_predicate, encoded_rel, im_to_first_rel, im_to_last_rel = encode_relationships(
        rel_data, predicate_to_idx, obj_data)
    f.create_dataset('predicates', data=encoded_predicate)
    f.create_dataset('relationships', data=encoded_rel)
    f.create_dataset('img_to_first_rel', data=im_to_first_rel)
    f.create_dataset('img_to_last_rel', data=im_to_last_rel)
    print('对象数量 = %d' % encoded_label.shape[0])
    print('关系数量 = %d' % encoded_predicate.shape[0])
    split = encode_splits(obj_data)
    f.create_dataset('split', data=split)
    json_struct = {
        'label_to_idx': label_to_idx,
        'idx_to_label': idx_to_label,
        'predicate_to_idx': predicate_to_idx,
        'idx_to_predicate': idx_to_predicate,
        'predicate_count': predicate_token_counter,
        'object_count': object_token_counter
    }
    with open(args.json_file, 'w') as f:
        json.dump(json_struct, f)
    f.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--imdb', default='VG/imdb_1024.h5', type=str)
    parser.add_argument('--object_input', default='VG/objects.json', type=str)
    parser.add_argument('--relationship_input', default='VG/relationships.json', type=str)
    parser.add_argument('--metadata_input', default='VG/image_data.json', type=str)
    parser.add_argument('--object_alias', default='VG/object_alias.txt', type=str)
    parser.add_argument('--pred_alias', default='VG/predicate_alias.txt', type=str)
    parser.add_argument('--object_list', default='VG/object_list.txt', type=str)
    parser.add_argument('--pred_list', default='VG/predicate_list.txt', type=str)
    parser.add_argument('--num_objects', default=150, type=int, help="set to 0 to disable filtering")
    parser.add_argument('--num_predicates', default=50, type=int, help="set to 0 to disable filtering")
    parser.add_argument('--min_box_area_frac', default=0.002, type=float)
    parser.add_argument('--json_file', default='VG-dicts.json')
    parser.add_argument('--h5_file', default='VG.h5')
    parser.add_argument('--load_frac', default=1, type=float)
    parser.add_argument('--use_input_split', default=False, type=bool)
    parser.add_argument('--shuffle', default=False, type=bool)
    args = parser.parse_args()
    main(args)