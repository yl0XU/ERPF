# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""Entity-level recognition metrics shared by the runtime guard and the tools.

Definitions (they are NOT interchangeable -- always say which one you report):

    micro-F1   single-label overall F1 over the foreground classes. In the
               sgcls/predcls settings the number of predictions equals the
               number of ground-truth boxes, so this collapses to accuracy.
    macro-F1   arithmetic mean of the per-class F1 over the foreground classes.
               Sensitive to rare classes; one dead class costs 1/n_classes.
    mAP        COCO AP@[.50:.95] over the foreground categories. Under sgcls the
               boxes are ground truth, so this is a pure classification-ranking
               metric: AP@0.50 == AP@0.75 == AP@[.50:.95].

`mAP` needs pycocotools; when it is unavailable the caller gets None instead of
an exception so the F1 guard still works.

Every function takes/returns plain Python numbers so this module stays usable
from the training loop, from `tools/`, and from offline checkpoint scripts.
"""

from __future__ import annotations

import collections


def _labels_of(obj):
    ef = getattr(obj, "extra_fields", None)
    if ef is None:
        raise TypeError("expected a BoxList-like object with .extra_fields")
    for key in ("pred_labels", "labels"):
        if key in ef:
            v = ef[key]
            return [int(x) for x in _flatten(v)]
    raise KeyError("no label field found (looked for 'pred_labels', 'labels')")


def _flatten(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu().reshape(-1).tolist()
    elif hasattr(v, "reshape"):
        v = v.reshape(-1).tolist()
    else:
        out = []
        for x in v:
            out.extend(_flatten(x))
        return out
    return v


def confusion_matrix(gts, preds, fg_labels):
    """Return (cm, n) where cm[(gt, pred)] = count, restricted to fg classes."""
    cm = collections.Counter()
    n = 0
    fg = set(int(k) for k in fg_labels)
    for gt, pr in zip(gts, preds):
        g = _labels_of(gt)
        p = _labels_of(pr)
        m = min(len(g), len(p))
        for i in range(m):
            gi, pi = int(g[i]), int(p[i])
            if gi not in fg:
                continue
            cm[(gi, pi)] += 1
            n += 1
    return cm, n


def entity_metrics(gts, preds, fg_labels=(1, 2, 3, 4), class_names=None):
    """micro-F1 / macro-F1 / per-class P,R,F1 for the foreground classes."""
    fg = [int(k) for k in fg_labels]
    cm, n = confusion_matrix(gts, preds, fg)
    per_class = {}
    for k in fg:
        tp = cm[(k, k)]
        fn = sum(cm[(k, j)] for j in fg if j != k)
        fp = sum(cm[(i, k)] for i in fg if i != k)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        name = class_names.get(k, str(k)) if class_names else str(k)
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1,
                           "tp": tp, "fp": fp, "fn": fn}
    n_correct = sum(cm[(k, k)] for k in fg)
    micro = n_correct / n if n else 0.0
    macro = sum(v["f1"] for v in per_class.values()) / len(fg) if fg else 0.0
    return {
        "micro_f1": micro,
        "macro_f1": macro,
        "per_class": per_class,
        "n_entities": n,
        "n_correct": n_correct,
    }


def coco_map(gts, preds, cats):
    """AP@[.50:.95] over `cats` (dict id -> name). None when pycocotools is absent."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return None
    import numpy as np

    anns = []
    for image_id, gt in enumerate(gts):
        boxes = np.asarray(gt.bbox, dtype=float)
        labels = np.asarray(gt.extra_fields["labels"]).astype(int).reshape(-1)
        for cls, box in zip(labels, boxes):
            anns.append({
                "area": float((box[3] - box[1] + 1) * (box[2] - box[0] + 1)),
                "bbox": [float(box[0]), float(box[1]),
                         float(box[2] - box[0] + 1), float(box[3] - box[1] + 1)],
                "category_id": int(cls),
                "id": len(anns),
                "image_id": image_id,
                "iscrowd": 0,
            })
    faux = COCO()
    faux.dataset = {
        "info": {"description": "entity metric floor guard"},
        "images": [{"id": i} for i in range(len(gts))],
        "categories": [{"supercategory": "obj", "id": int(k), "name": v}
                       for k, v in sorted(cats.items())],
        "annotations": anns,
    }
    faux.createIndex()

    dets = []
    for image_id, pred in enumerate(preds):
        b = np.asarray(pred.bbox, dtype=float)
        box = np.column_stack([b[:, 0], b[:, 1],
                               b[:, 2] - b[:, 0] + 1, b[:, 3] - b[:, 1] + 1])
        score = np.asarray(pred.extra_fields["pred_scores"], dtype=float).reshape(-1)
        label = np.asarray(pred.extra_fields["pred_labels"]).astype(int).reshape(-1)
        m = min(len(box), len(score), len(label))
        dets.append(np.column_stack([np.full(m, image_id, dtype=float),
                                     box[:m], score[:m], label[:m]]))
    if not dets:
        return None
    dets = np.concatenate(dets, axis=0)
    res = faux.loadRes(dets)
    e = COCOeval(faux, res, "bbox")
    e.params.imgIds = list(range(len(gts)))
    e.evaluate()
    e.accumulate()
    e.summarize()
    return float(e.stats[0])


def check_floor(gts, preds, cfg, logger=None):
    """Evaluate the entity metric floors. Returns (report_dict, ok_bool)."""
    floor_cfg = getattr(cfg.MODEL.ROI_RELATION_HEAD, "ENTITY_METRIC_FLOOR", None)
    if floor_cfg is None or not getattr(floor_cfg, "ENABLED", False):
        return None, True

    fg = list(floor_cfg.FOREGROUND_LABELS)
    raw_names = list(getattr(floor_cfg, "CLASS_NAMES", []) or [])
    class_names = {}
    for k in fg:
        k = int(k)
        class_names[k] = (raw_names[k] if (raw_names and k < len(raw_names))
                          else "cls%d" % k)
    m = entity_metrics(gts, preds, fg, class_names=class_names)

    targets = [("micro_f1", float(floor_cfg.MICRO_F1), "micro-F1"),
               ("macro_f1", float(floor_cfg.MACRO_F1), "macro-F1")]

    cats = {int(k): class_names[int(k)] for k in fg}
    m["mAP"] = None
    if float(floor_cfg.MAP) > 0:
        m["mAP"] = coco_map(gts, preds, cats)
        if m["mAP"] is None:
            m["map_skipped"] = "pycocotools unavailable"

    if float(floor_cfg.MAP) > 0:
        targets.append(("mAP", float(floor_cfg.MAP), "mAP"))

    lines = []
    ok = True
    for key, floor, name in targets:
        v = m.get(key)
        if v is None:
            lines.append("  %-10s = n/a        (floor %.4f) NOT VERIFIED" % (name, floor))
            ok = False
            continue
        good = v >= floor
        ok = ok and good
        lines.append("  %-10s = %.4f     (floor %.4f) %s"
                     % (name, v, floor, "OK" if good else "BELOW FLOOR"))

    provenance = str(getattr(floor_cfg, "PROVENANCE", "none"))
    header = ("[ENTITY_METRIC_FLOOR] provenance=%s  n_entities=%d  correct=%d"
              % (provenance, m["n_entities"], m["n_correct"]))
    body = "\n".join(lines)
    per_class = "  per-class F1 : " + " ".join(
        "%s=%.3f" % (k, v["f1"]) for k, v in sorted(m["per_class"].items()))
    verdict = "  ALL FLOORS MET" if ok else "  *** FLOOR NOT MET ***"
    text = "\n".join([header, body, per_class, verdict])

    if logger is not None:
        if ok:
            logger.info(text)
        else:
            logger.error(text)
    else:
        print(text)

    if not ok and bool(getattr(floor_cfg, "STRICT", False)):
        raise RuntimeError(
            "entity recognition metric below the configured floor; see the "
            "[ENTITY_METRIC_FLOOR] block above. Retrain with BOX_CLS_AUX_LOSS "
            "and ENTITY_LOSS_WEIGHT, or lower the floor explicitly.")
    return m, ok
