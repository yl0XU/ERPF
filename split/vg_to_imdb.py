# coding=utf8

import argparse, os, json, string
from Queue import Queue
from threading import Thread, Lock

import h5py
import numpy as np
try:
    from PIL import Image
except ImportError:
    raise ImportError("请安装 Pillow：pip install Pillow")

def build_filename_dict(data):
    basenames_list = [os.path.basename(img.get('image_path', str(img['image_id']) + '.jpg')) for img in data]
    assert len(basenames_list) == len(set(basenames_list)), "图片文件名不唯一"
    next_idx = 1
    filename_to_idx, idx_to_filename = {}, {}
    for img in data:
        filename = os.path.basename(img.get('image_path', str(img['image_id']) + '.jpg'))
        filename_to_idx[filename] = next_idx
        idx_to_filename[next_idx] = filename
        next_idx += 1
    return filename_to_idx, idx_to_filename

def encode_filenames(data, filename_to_idx):
    filename_idxs = []
    for img in data:
        filename = os.path.basename(img.get('image_path', str(img['image_id']) + '.jpg'))
        idx = filename_to_idx[filename]
        filename_idxs.append(idx)
    return np.asarray(filename_idxs, dtype=np.int32)

def add_images(im_data, h5_file, args):
    fns = []; ids = []; idx = []
    corrupted_ims = ['1592.jpg', '1722.jpg', '4616.jpg', '4617.jpg']
    print("检查图片文件...")
    for i, img in enumerate(im_data):
        basename = str(img['image_id']) + '.jpg'
        if basename in corrupted_ims:
            print("跳过损坏图片: %s" % basename)
            continue
        filename = os.path.join(args.image_dir, basename)
        if os.path.exists(filename):
            fns.append(filename)
            ids.append(img['image_id'])
            idx.append(i)
        else:
            print("图片不存在: %s" % filename)

    if not fns:
        print("错误：未找到任何有效图片，请检查 --image_dir 和 VG/image_data.json")
        return []

    ids = np.array(ids, dtype=np.int32)
    idx = np.array(idx, dtype=np.int32)
    h5_file.create_dataset('image_ids', data=ids)
    h5_file.create_dataset('valid_idx', data=idx)

    num_images = len(fns)
    print("找到 %d 张有效图片" % num_images)

    shape = (num_images, 3, args.image_size, args.image_size)
    image_dset = h5_file.create_dataset('images', shape, dtype=np.uint8)
    original_heights = np.zeros(num_images, dtype=np.int32)
    original_widths = np.zeros(num_images, dtype=np.int32)
    image_heights = np.zeros(num_images, dtype=np.int32)
    image_widths = np.zeros(num_images, dtype=np.int32)

    lock = Lock()
    q = Queue()
    for i, fn in enumerate(fns):
        q.put((i, fn))

    def worker():
        while True:
            i, filename = q.get()
            if i % 10 == 0:  # 减少打印频率，适合小数据集
                print("处理第 %d 张图片..." % i)
            try:
                img = np.array(Image.open(filename).convert('RGB'))
                H0, W0 = img.shape[0], img.shape[1]
                scale = float(args.image_size) / max(H0, W0)
                img = np.array(Image.fromarray(img).resize(
                    (int(W0 * scale), int(H0 * scale)), resample=Image.BICUBIC))
                H, W = img.shape[0], img.shape[1]
                img = img[:, :, [2, 1, 0]]  # RGB to BGR
                lock.acquire()
                original_heights[i] = H0
                original_widths[i] = W0
                image_heights[i] = H
                image_widths[i] = W
                image_dset[i, :, :H, :W] = img.transpose(2, 0, 1)
                lock.release()
            except Exception as e:
                print("处理图片 %s 失败: %s" % (filename, str(e)))
            q.task_done()

    for i in range(args.num_workers):
        t = Thread(target=worker)
        t.daemon = True
        t.start()

    q.join()

    h5_file.create_dataset('image_heights', data=image_heights)
    h5_file.create_dataset('image_widths', data=image_widths)
    h5_file.create_dataset('original_heights', data=original_heights)
    h5_file.create_dataset('original_widths', data=original_widths)

    return fns

def main(args):
    print("加载元数据: %s" % args.metadata_input)
    im_metadata = json.load(open(args.metadata_input))
    print("元数据包含 %d 张图片" % len(im_metadata))
    h5_fn = 'imdb_' + str(args.image_size) + '.h5'
    h5_file = os.path.join(args.imh5_dir, h5_fn)
    print("输出 HDF5 文件: %s" % h5_file)
    f = h5py.File(h5_file, 'w')
    im_fns = add_images(im_metadata, f, args)
    f.close()
    if not im_fns:
        print("警告：未处理任何图片，生成的 HDF5 文件可能为空")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', default='VG/images')
    parser.add_argument('--image_size', default=1024, type=int)
    parser.add_argument('--imh5_dir', default='.')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--metadata_input', default='VG/image_data.json', type=str)
    args = parser.parse_args()
    main(args)