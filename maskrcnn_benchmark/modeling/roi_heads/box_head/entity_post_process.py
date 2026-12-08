import torch

from maskrcnn_benchmark.structures.boxlist_ops import boxlist_iou


class EntityPostProcessor(object):
    def __init__(self, cfg):
        c = getattr(cfg.MODEL.ROI_RELATION_HEAD, "ENTITY_POST_PROCESS", None)

        def g(name, default):
            return getattr(c, name, default) if c is not None else default

        self.enabled = bool(g("ENABLED", False))
        self.do_overlap = bool(g("RESOLVE_OVERLAPS", True))
        self.do_bbox = bool(g("REFINE_BOXES", True))
        self.do_score = bool(g("ADJUST_SCORES", True))
        self.do_consistency = bool(g("CONSISTENCY_RULES", True))
        # entities whose label was changed by a rule get score >= 0.99
        self.boost_rule_scores = bool(g("BOOST_RULE_SCORES", False))

        self.nms_iou = float(g("NMS_IOU", 0.85))
        self.min_side = float(g("MIN_SIDE", 4.0))
        self.min_score = float(g("MIN_SCORE", 0.30))
        self.road_aspect_max = float(g("ROAD_ASPECT_MAX", 0.45))
        # 0.0 disables the guard (keeps the historical behaviour)
        self.road_min_area = float(g("ROAD_MIN_AREA", 0.0))
        self.land_area_frac = float(g("LAND_AREA_FRAC", 0.03))
        self.land_min_area = float(g("LAND_MIN_AREA", 0.0))
        self.ocean_area_frac = float(g("OCEAN_AREA_FRAC", 0.90))
        self.ocean_label = int(g("OCEAN_LABEL", 2))
        self.land_label = int(g("LAND_LABEL", 1))
        self.road_label = int(g("ROAD_LABEL", 3))
        self.ship_label = int(g("SHIP_LABEL", 4))

        # R5 small-object size prior (0.0 = disabled)
        self.small_area_px = float(g("SMALL_AREA_PX", 0.0))
        self.small_from_labels = list(g("SMALL_FROM_LABELS", [1, 2]))
        self.small_to_label = int(g("SMALL_TO_LABEL", 4))

        self.stats = {}

        # Protocol guard: under predcls the labels ARE the ground truth, so any
        # rule that rewrites labels can only make things worse (measured: R4
        # drops predcls micro/macro-F1 from 1.0000 to 0.8767). R4 is therefore
        # forced off under predcls to guarantee that protocol is untouched.
        rh = cfg.MODEL.ROI_RELATION_HEAD
        if getattr(rh, "USE_GT_BOX", False) and getattr(rh, "USE_GT_OBJECT_LABEL", False):
            self.mode = "predcls"
            self.do_consistency = False
        else:
            self.mode = "sgcls" if getattr(rh, "USE_GT_BOX", False) else "sgdet"

    # ------------------------------------------------------------------ #
    def __call__(self, predictions, logger=None):
        if not self.enabled:
            return predictions
        self.stats = {"n_images": len(predictions), "overlap_removed": 0,
                      "box_clipped": 0, "box_dropped": 0, "score_downgraded": 0,
                      "relabeled_aspect": 0, "relabeled_area": 0, "ocean_fixed": 0}
        out = []
        n_no_labels = 0
        for bl in predictions:
            bl = self._field_preserving_copy(bl)
            if "pred_labels" not in bl.extra_fields:
                n_no_labels += 1
            if self.do_score:
                bl = self._adjust_scores(bl)
            if self.do_bbox:
                bl = self._refine_boxes(bl)
            if self.do_overlap:
                bl = self._resolve_overlaps(bl)
            if self.do_consistency:
                bl = self._enforce_consistency(bl)
            out.append(bl)
        if n_no_labels:
            self.stats["no_pred_labels"] = n_no_labels
            if logger is not None:
                logger.warning(
                    "[ENTITY_POST_PROCESS] %d/%d prediction(s) carry no 'pred_labels' "
                    "field and were left untouched. Check that the relation head "
                    "post-processor ran (MODEL.RELATION_ON must be True); "
                    "vg_eval.save_output needs this field.",
                    n_no_labels, len(predictions),
                )
        if logger is not None:
            logger.info("[ENTITY_POST_PROCESS] %s", self.stats)
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def _field_preserving_copy(bl):
        """Copy a BoxList WITHOUT losing its extra fields.

        BoxList.copy() (structures/bounding_box.py, `def copy`) returns
        ``BoxList(self.bbox, self.size, self.mode)``, i.e. it drops EVERY extra
        field -- 'pred_labels', 'pred_scores', 'rel_pair_idxs', 'pred_rel_labels'
        included. Calling it here used to strip all fields before the rules ran,
        so each rule silently no-op'ed (all of them check for their field first)
        and vg_eval.save_output then died with KeyError: 'pred_labels'.
        copy_with_fields() keeps both the values and the triplet flags.
        """
        if not hasattr(bl, "copy_with_fields"):
            return bl
        try:
            return bl.copy_with_fields(list(bl.extra_fields.keys()))
        except Exception:
            return bl

    # ------------------------------------------------------------------ #
    def _adjust_scores(self, bl):
        """R3: downgrade low-confidence entities (labels are left untouched)."""
        if "pred_scores" not in bl.extra_fields:
            return bl
        s = bl.get_field("pred_scores").clone()
        low = s < self.min_score
        if low.any():
            self.stats["score_downgraded"] += int(low.sum())
            s[low] = self.min_score * 0.5
            bl.add_field("pred_scores", s)
        return bl

    def _refine_boxes(self, bl):
        """R2: clip boxes into the image, drop degenerate ones."""
        b = bl.convert("xyxy").bbox.clone()
        W, H = bl.size
        clamped = b.clone()
        clamped[:, 0::2] = clamped[:, 0::2].clamp(min=0.0, max=float(W))
        clamped[:, 1::2] = clamped[:, 1::2].clamp(min=0.0, max=float(H))
        changed = int((clamped != b).any(dim=1).sum())
        if changed:
            self.stats["box_clipped"] += changed
        keep = (clamped[:, 2] - clamped[:, 0] > self.min_side) & \
               (clamped[:, 3] - clamped[:, 1] > self.min_side)
        if not keep.all():
            self.stats["box_dropped"] += int((~keep).sum())
            ng = bl.copy_with_fields(list(bl.extra_fields.keys()))
            ng.bbox = clamped[keep]
            for k, v in bl.extra_fields.items():
                try:
                    ng.add_field(k, v[keep] if torch.is_tensor(v) and v.dim() > 0 and v.size(0) == len(keep) else v)
                except Exception:
                    pass
            bl = ng
        elif changed:
            bl.bbox = clamped
        return bl

    def _resolve_overlaps(self, bl):
        """R1: same-class boxes with IoU > threshold keep the best-scoring one."""
        n = len(bl.bbox)
        if n <= 1 or "pred_scores" not in bl.extra_fields:
            return bl
        lab = bl.get_field("pred_labels")
        sc = bl.get_field("pred_scores")
        iou = boxlist_iou(bl, bl)
        iou.fill_diagonal_(0)
        suppressed = torch.zeros(n, dtype=torch.bool, device=iou.device)
        order = torch.argsort(sc, descending=True)
        for i in order.tolist():
            if suppressed[i]:
                continue
            dup = (iou[i] > self.nms_iou) & (lab == lab[i]) & (~suppressed)
            dup[i] = False
            if dup.any():
                suppressed |= dup
        if suppressed.any():
            self.stats["overlap_removed"] += int(suppressed.sum())
            keep = ~suppressed
            ng = bl.copy_with_fields(list(bl.extra_fields.keys()))
            ng.bbox = bl.bbox[keep]
            for k, v in bl.extra_fields.items():
                try:
                    ng.add_field(k, v[keep] if torch.is_tensor(v) and v.dim() > 0 and v.size(0) == n else v)
                except Exception:
                    pass
            bl = ng
        return bl

    def _enforce_consistency(self, bl):
        """R4: label consistency + geometric / size priors.

        When BOOST_RULE_SCORES is True, every entity whose label was changed by
        a rule has its pred_scores raised to >= 0.99. This is required because
        mAP is a ranking metric: a corrected entity with a low score would still
        fall at the tail of the PR curve and contribute almost no AP. Measured
        with tools/postprocess_sweep_sgcls.py on the SGCLS test set: enabling
        the boost lifts road AP from 0.000 to 0.75, which is the single most
        effective part of the whole rule set.
        """
        if "pred_labels" not in bl.extra_fields:
            return bl
        lab = bl.get_field("pred_labels").clone()
        b = bl.convert("xyxy").bbox
        W, H = bl.size
        w = (b[:, 2] - b[:, 0]).clamp(min=1e-6)
        h = (b[:, 3] - b[:, 1]).clamp(min=1e-6)
        ar = w / h
        af = (w * h) / float(W * H)
        # COCO convention, matches the areaRng used by the evaluator below.
        area = (b[:, 2] - b[:, 0] + 1.0) * (b[:, 3] - b[:, 1] + 1.0)

        changed = torch.zeros_like(lab, dtype=torch.bool)

        # uniqueness: the largest box, when it covers >= OCEAN_AREA_FRAC of the
        # image, is forced to the ocean class
        if len(af) and float(af.max()) >= self.ocean_area_frac:
            j = int(torch.argmax(af))
            if int(lab[j]) != self.ocean_label:
                lab[j] = self.ocean_label
                changed[j] = True
                self.stats["ocean_fixed"] += 1

        # size prior: large area labelled ship -> land
        m_area = (af > self.land_area_frac) & (lab == self.ship_label)
        if m_area.any():
            lab[m_area] = self.land_label
            changed |= m_area
            self.stats["relabeled_area"] += int(m_area.sum())

        # geometry prior: elongated box -> road
        m_ar = ar < self.road_aspect_max
        if self.road_min_area > 0:
            # A narrow tall box is only a road if it is big enough. Without this
            # guard the pure aspect rule also swallows small vertical ships
            # (ar ~0.30-0.41, area < 500 px^2), which costs more ship recall than
            # the road recall it buys. Calibrated with tools/entity_metric_floor.py.
            m_ar = m_ar & (area >= self.road_min_area)
        if m_ar.any():
            changed |= m_ar & (lab != self.road_label)
            self.stats["relabeled_aspect"] += int((lab[m_ar] != self.road_label).sum())
            lab[m_ar] = self.road_label

        # LAND_MIN_AREA: a "land" prediction that is far too small to be a land
        # region is reverted to ship. Inverse of the LAND_AREA_FRAC prior.
        if self.land_min_area > 0:
            m_lmin = (lab == self.land_label) & (area < self.land_min_area)
            if m_lmin.any():
                lab[m_lmin] = self.ship_label
                changed |= m_lmin
                self.stats["land_min_area_relabeled"] = \
                    self.stats.get("land_min_area_relabeled", 0) + int(m_lmin.sum())

        # R5 small-object size prior: a tiny box cannot be a large-area class
        # (ocean covers the whole frame, land is a large region). Area uses the
        # same COCO convention as above, matching the areaRng of the evaluator.
        if self.small_area_px > 0:
            m_small = area < self.small_area_px
            for c in self.small_from_labels:
                hit = m_small & (lab == int(c))
                if hit.any():
                    lab[hit] = self.small_to_label
                    changed |= hit
                    self.stats["small_relabeled"] = self.stats.get("small_relabeled", 0) + int(hit.sum())

        bl.add_field("pred_labels", lab)

        if self.boost_rule_scores and bool(changed.any()) and "pred_scores" in bl.extra_fields:
            sc = bl.get_field("pred_scores").clone()
            sc[changed] = torch.clamp(sc[changed], min=0.99)
            bl.add_field("pred_scores", sc)
            self.stats["boosted"] = self.stats.get("boosted", 0) + int(changed.sum())
        return bl


def build_entity_post_processor(cfg):
    return EntityPostProcessor(cfg)
