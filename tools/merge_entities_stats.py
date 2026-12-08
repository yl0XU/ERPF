#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

try:
    import openpyxl



def load_kg(out_dir):
    wb = openpyxl.load_workbook(os.path.join(out_dir, "关系_links.xlsx"))
    links = [tuple(r) for r in wb.active.iter_rows(min_row=2, values_only=True) if r[0]]
    wb2 = openpyxl.load_workbook(os.path.join(out_dir, "节点_nodes.xlsx"))
    nodes = [r[0] for r in wb2.active.iter_rows(min_row=2, values_only=True) if r[0]]
    return nodes, links


def entity_info(name):
    parts = name.split("_")
    return parts[0], name.rsplit("_", 1)[-1]


def features(out_dir, names, sim):
    img_dir = os.path.join(out_dir, "entity_images")
    feats = []
    for n in names:
        p = os.path.join(img_dir, n + ".png")
        with Image.open(p) as im:
            im = im.convert("RGBA").resize((32, 32), Image.LANCZOS)
            a = np.asarray(im, dtype=np.float32)
        rgb, alpha = a[..., :3], a[..., 3]
        m = alpha > 128
        if m.sum() == 0:
            m = np.ones_like(alpha, dtype=bool)
        rgb = np.where(m[..., None], rgb, rgb[m].mean(axis=0, keepdims=True))
        feats.append(rgb.reshape(-1))
    F = np.stack(feats, axis=0)
    if sim == "centered":
        F = F - F.mean(axis=0, keepdims=True)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)


def relation_profiles(names, links, mode):
    cls_of = [entity_info(n)[1] for n in names]
    idx = {n: i for i, n in enumerate(names)}
    prof = [set() for _ in names]
    for s, o, r in links:
        i, j = idx.get(s), idx.get(o)
        if i is None or j is None:
            continue
        if mode == "pred":
            prof[i].add((r,))
            prof[j].add((r,))
        elif mode == "nodir":
            prof[i].add((r, cls_of[j]))
            prof[j].add((r, cls_of[i]))
        else:
            prof[i].add(("out", r, cls_of[j]))
            prof[j].add(("in", r, cls_of[i]))
    return prof


def arel_matrix(prof):
    n = len(prof)
    A = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = prof[i], prof[j]
            if a and b:
                u = len(a | b)
                A[i, j] = A[j, i] = len(a & b) / u
    return A


def cluster(names, SIM, Arel, theta, tau_r, cross_image_only, use_class, use_rel):
    cls = [entity_info(n)[1] for n in names]
    img = [entity_info(n)[0] for n in names]
    clusters = [[i] for i in range(len(names))]
    while True:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                if use_class and cls[clusters[a][0]] != cls[clusters[b][0]]:
                    continue
                members = clusters[a] + clusters[b]
                if cross_image_only and len({img[i] for i in members}) != len(members):
                    continue
                minsim = min(SIM[i, j] for i in clusters[a] for j in clusters[b])
                if minsim < theta:
                    continue
                if use_rel:
                    minarel = min(Arel[i, j] for i in clusters[a] for j in clusters[b])
                    if minarel < tau_r:
                        continue
                if best is None or minsim > best[0]:
                    best = (minsim, a, b)
        if best is None:
            break
        _, a, b = best
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    return clusters


def cluster_map(clusters):
    cid = {}
    for k, members in enumerate(clusters):
        for i in members:
            cid[i] = k
    return cid


def count_triplets(links, idx, cid, keep_self_loops):
    tri = set()
    for s, o, r in links:
        if s not in idx or o not in idx:
            continue
        a, b = cid[idx[s]], cid[idx[o]]
        if a == b and not keep_self_loops:
            continue
        tri.add((a, r, b))
    return tri


def mean_degree(links, idx, cid, n_clusters):
    deg = [0] * n_clusters
    seen = set()
    for s, o, r in links:
        if s not in idx or o not in idx:
            continue
        a, b = cid[idx[s]], cid[idx[o]]
        if (a, b, r) in seen:
            continue
        seen.add((a, b, r))
        deg[a] += 1
        deg[b] += 1
    return np.mean(deg) if deg else 0.0


def consolidated_pair_arel(clusters, Arel, img):
    vals = []
    for members in clusters:
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                if img[members[x]] != img[members[y]]:
                    vals.append(Arel[members[x], members[y]])
    return np.mean(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser(description="三条件合并判据下的跨图像实体合并统计")
    ap.add_argument("--out-dir", default="checkpoints/kg_testset_output")
    ap.add_argument("--theta", type=float, default=0.85, help="视觉相似度阈值 tau_s")
    ap.add_argument("--tau-r", type=float, default=0.50, help="关系一致性阈值 tau_r")
    ap.add_argument("--profile", choices=["nodir", "full", "pred"], default="nodir",
                    help="关系轮廓描述符口径；nodir=(关系,邻居类别) 推荐")
    ap.add_argument("--sim", choices=["centered", "raw"], default="centered")
    args = ap.parse_args()

    names, links = load_kg(args.out_dir)
    cls = [entity_info(n)[1] for n in names]
    img = [entity_info(n)[0] for n in names]
    idx = {n: i for i, n in enumerate(names)}

    F = features(args.out_dir, names, args.sim)
    SIM = F @ F.T
    prof = relation_profiles(names, links, args.profile)
    Arel = arel_matrix(prof)

    print("=" * 94)
    print("输入：%d 个实体、%d 条边 | 相似度=%s | 轮廓=%s | tau_s=%.2f | tau_r=%.2f"
          % (len(names), len(links), args.sim, args.profile, args.theta, args.tau_r))
    print("实体类别分布：%s | 图像数：%d"
          % (dict(sorted(Counter(cls).items())), len(set(img))))
    print("=" * 94)

    # 视觉相似度结构
    iu = np.triu_indices(len(names), k=1)
    same = np.array([cls[a] == cls[b] for a, b in zip(*iu)])
    s = SIM[iu]
    print("视觉相似度：同类 mean=%.3f | 异类 mean=%.3f | Δ=%.3f"
          % (s[same].mean(), s[~same].mean(), s[same].mean() - s[~same].mean()))

    # 关系一致性在候选对 / 跨类对上的判别
    cross = np.array([img[a] != img[b] for a, b in zip(*iu)])
    cand_mask = same & cross & (s >= args.theta)
    xcls_mask = (~same) & cross & (s >= args.theta)
    ar = Arel[iu]
    print("关系一致性 A_rel（轮廓=%s）：" % args.profile)
    print("  候选对（同类跨图 sim>=tau_s）n=%d  mean=%.3f  过 tau_r 比例=%.1f%%"
          % (cand_mask.sum(), ar[cand_mask].mean() if cand_mask.any() else 0.0,
             100.0 * (ar[cand_mask] >= args.tau_r).mean() if cand_mask.any() else 0.0))
    print("  跨类对（异类跨图 sim>=tau_s）n=%d  mean=%.3f  过 tau_r 比例=%.1f%%"
          % (xcls_mask.sum(), ar[xcls_mask].mean() if xcls_mask.any() else 0.0,
             100.0 * (ar[xcls_mask] >= args.tau_r).mean() if xcls_mask.any() else 0.0))
    print()

    # 四组判据变体
    variants = [
        ("A  纯按类别（同类全并）", None),
        ("V  仅视觉（跨图）", cluster(names, SIM, Arel, args.theta, args.tau_r, True, False, False)),
        ("V+C  视觉+同类（跨图）", cluster(names, SIM, Arel, args.theta, args.tau_r, True, True, False)),
        ("V+C+Rel  视觉+同类+关系（跨图，推荐）",
         cluster(names, SIM, Arel, args.theta, args.tau_r, True, True, True)),
    ]

    rows = []
    for tag, clusters in variants:
        if clusters is None:
            by_cls = defaultdict(list)
            for i, c in enumerate(cls):
                by_cls[c].append(i)
            clusters = list(by_cls.values())
        cid = cluster_map(clusters)
        tri = count_triplets(links, idx, cid, keep_self_loops=False)
        rows.append({
            "tag": tag, "n": len(clusters),
            "merge%": 100.0 * (len(names) - len(clusters)) / len(names),
            "tri": len(tri),
            "maxc": max(len(c) for c in clusters),
            "deg": mean_degree(links, idx, cid, len(clusters)),
            "arel": consolidated_pair_arel(clusters, Arel, img),
        })

    print("%-34s %6s %7s %8s %6s %6s %8s"
          % ("方案", "节点数", "合并率", "三元组", "最大簇", "平均度", "合并对Arel"))
    print("-" * 94)
    deg0 = mean_degree(links, idx, {i: i for i in range(len(names))}, len(names))
    print("%-34s %6d %7s %8d %6s %6.2f %8s"
          % ("合并前（原始）", len(names), "-", len(set(links)), "-", deg0, "-"))
    for r in rows:
        print("%-34s %6d %6.1f%% %8d %6d %6.2f %8.3f"
              % (r["tag"], r["n"], r["merge%"], r["tri"], r["maxc"], r["deg"], r["arel"]))

    # 推荐方案（V+C+Rel）的细节
    rec = variants[-1][1]
    cid = cluster_map(rec)
    print()
    print("--- V+C+Rel 下各关系类型三元组保留率（去自环）---")
    per_before, per_after = Counter(), Counter()
    for s_, o_, r_ in links:
        per_before[r_] += 1
        if s_ in idx and o_ in idx:
            a, b = cid[idx[s_]], cid[idx[o_]]
            if a != b:
                per_after[r_] += 1
    print("  %-10s %10s %10s %8s" % ("关系", "合并前", "合并后", "保留率"))
    for r_ in sorted(per_before):
        print("  %-10s %10d %10d %7.1f%%"
              % (r_, per_before[r_], per_after[r_], 100.0 * per_after[r_] / per_before[r_]))

    print()
    print("--- V+C+Rel 合并簇明细（多成员簇）---")
    n_merged = 0
    for members in rec:
        if len(members) > 1:
            n_merged += 1
            names_ = [names[i] for i in members]
            print("  [%s] %d 个：%s" % (cls[members[0]], len(members),
                                        ", ".join(names_[:8]) + (" ..." if len(names_) > 8 else "")))
    if n_merged == 0:
        print("  （无合并：当前 tau_s/tau_r 下没有满足三条件的跨图同类对）")
    else:
        print("  共 %d 个多成员簇，涉及 %d 个实体，合并掉 %d 个节点"
              % (n_merged, sum(len(c) for c in rec if len(c) > 1),
                 sum(len(c) - 1 for c in rec if len(c) > 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
