"""Pure unit tests: segment merging, single-frame review policy, clip range padding."""

from __future__ import annotations

import numpy as np
import pytest

from facereel.clip_exporter import merge_export_ranges
from facereel.config import load_config
from facereel.matcher import LEVEL_REVIEW, LEVEL_STRONG
from facereel.video_search import (
    SegmentAccumulator,
    classify_segment,
    hits_to_ranges,
    resolve_search_settings,
    segment_from_hits,
)
from tests.conftest import make_thresholds


def hit(ts: float, sim: float, width: int = 100) -> dict:
    return {
        "timestamp": float(ts), "similarity": float(sim),
        "bbox": [10.0, 10.0, 10.0 + width, 10.0 + width],
        "face_width": width, "face_height": width, "det_score": 0.99, "blur_laplacian": 100.0,
    }


class TestSegmentAccumulator:
    def test_merges_consecutive_hits_and_splits_on_gap(self):
        th = make_thresholds()
        acc = SegmentAccumulator(merge_gap_seconds=2.0, minimum_hits=2, thresholds=th)
        assert acc.add(hit(0.0, 0.60)) == []
        assert acc.add(hit(0.5, 0.70)) == []
        assert acc.add(hit(1.0, 0.55)) == []
        finalized = acc.add(hit(4.0, 0.40))  # gap 3.0 > 2.0 -> finalize first
        assert len(finalized) == 1
        seg = finalized[0]
        assert seg["index"] == 1
        assert seg["start_seconds"] == 0.0 and seg["end_seconds"] == 1.0
        assert seg["duration_seconds"] == 1.0
        assert seg["hit_count"] == 3
        assert seg["max_similarity"] == pytest.approx(0.70)
        assert seg["avg_similarity"] == pytest.approx((0.60 + 0.70 + 0.55) / 3, abs=1e-6)
        assert seg["level"] == LEVEL_STRONG and seg["review_reason"] is None
        assert seg["best"]["timestamp"] == 0.5 and seg["best"]["similarity"] == pytest.approx(0.70)

        assert acc.add(hit(4.5, 0.45)) == []
        rest = acc.finish()
        assert len(rest) == 1
        seg2 = rest[0]
        assert seg2["index"] == 2
        assert seg2["start_seconds"] == 4.0 and seg2["end_seconds"] == 4.5
        assert seg2["hit_count"] == 2
        assert seg2["max_similarity"] == pytest.approx(0.45)
        assert seg2["level"] == LEVEL_REVIEW and seg2["review_reason"] is None
        assert acc.finish() == []

    def test_single_frame_hit_is_kept_for_manual_review_even_if_strong(self):
        acc = SegmentAccumulator(2.0, 2, make_thresholds())
        assert acc.add(hit(0.6, 0.95)) == []
        segs = acc.finish()
        assert len(segs) == 1  # never dropped
        seg = segs[0]
        assert seg["hit_count"] == 1
        assert seg["level"] == LEVEL_REVIEW
        assert seg["review_reason"] == "single_frame_hit"
        assert seg["start_seconds"] == 0.6 and seg["end_seconds"] == 0.6
        assert seg["duration_seconds"] == 0.0
        assert seg["max_similarity"] == pytest.approx(0.95)
        assert seg["best"]["timestamp"] == 0.6

    def test_two_single_hits_far_apart_stay_separate_review_items(self):
        acc = SegmentAccumulator(2.0, 2, make_thresholds())
        acc.add(hit(0.0, 0.9))
        out = acc.add(hit(5.0, 0.9))
        assert len(out) == 1 and out[0]["level"] == LEVEL_REVIEW and out[0]["review_reason"] == "single_frame_hit"
        rest = acc.finish()
        assert len(rest) == 1 and rest[0]["index"] == 2 and rest[0]["level"] == LEVEL_REVIEW

    def test_gap_equal_to_merge_gap_merges(self):
        acc = SegmentAccumulator(2.0, 2, make_thresholds())
        acc.add(hit(0.0, 0.6))
        assert acc.add(hit(2.0, 0.6)) == []
        segs = acc.finish()
        assert len(segs) == 1 and segs[0]["hit_count"] == 2

    def test_gap_just_over_merge_gap_splits(self):
        acc = SegmentAccumulator(2.0, 2, make_thresholds())
        acc.add(hit(0.0, 0.6))
        out = acc.add(hit(2.0001, 0.6))
        assert len(out) == 1 and out[0]["hit_count"] == 1
        rest = acc.finish()
        assert len(rest) == 1 and rest[0]["hit_count"] == 1

    def test_minimum_hits_three(self):
        acc = SegmentAccumulator(5.0, 3, make_thresholds())
        acc.add(hit(0.0, 0.9))
        acc.add(hit(0.5, 0.9))
        seg = acc.finish()[0]
        assert seg["level"] == LEVEL_REVIEW and seg["review_reason"] == "insufficient_hits"

    def test_best_frame_image_replaced_only_by_higher_similarity(self):
        th = make_thresholds()
        img_a, img_b, img_c = np.full((4, 4, 3), 1), np.full((4, 4, 3), 2), np.full((4, 4, 3), 3)
        acc = SegmentAccumulator(2.0, 2, th)
        acc.add(hit(0.0, 0.60), img_a)
        acc.add(hit(0.5, 0.80), img_b)
        acc.add(hit(1.0, 0.70), img_c)  # lower than 0.80 -> keep B
        seg = acc.finish()[0]
        assert seg["best"]["timestamp"] == 0.5
        assert np.array_equal(seg["_best_image"], img_b)

    def test_best_image_none_when_not_requested(self):
        acc = SegmentAccumulator(2.0, 2, make_thresholds())
        acc.add(hit(0.0, 0.6), None)
        acc.add(hit(0.5, 0.7), None)
        seg = acc.finish()[0]
        assert seg["_best_image"] is None


class TestSegmentHelpers:
    def test_classify_segment(self):
        th = make_thresholds(candidate=0.35, strong=0.50)
        assert classify_segment(2, 0.50, th, 2) == (LEVEL_STRONG, None)
        assert classify_segment(3, 0.499, th, 2) == (LEVEL_REVIEW, None)
        assert classify_segment(1, 0.99, th, 2) == (LEVEL_REVIEW, "single_frame_hit")
        assert classify_segment(2, 0.99, th, 3) == (LEVEL_REVIEW, "insufficient_hits")
        assert classify_segment(3, 0.99, th, 3) == (LEVEL_STRONG, None)

    def test_segment_from_hits_tie_picks_earliest(self):
        seg = segment_from_hits([hit(1.0, 0.8, 50), hit(0.0, 0.8, 70), hit(0.5, 0.4, 60)], make_thresholds(), 2)
        assert seg["best"]["timestamp"] == 0.0 and seg["best"]["face_width"] == 70
        assert seg["hit_count"] == 3
        assert seg["max_similarity"] == pytest.approx(0.8)
        assert seg["avg_similarity"] == pytest.approx((0.8 + 0.8 + 0.4) / 3, abs=1e-6)
        assert seg["screenshot"] is None and seg["thumbnail"] is None and seg["clip"] is None

    def test_hits_to_ranges(self):
        assert hits_to_ranges([], 2.0) == []
        assert hits_to_ranges([0.0, 0.5, 1.0, 4.0, 4.5, 9.0], 2.0) == [(0.0, 1.0), (4.0, 4.5), (9.0, 9.0)]
        assert hits_to_ranges([5.0, 1.0, 3.0], 2.0) == [(1.0, 5.0)]  # sorting + gap == 2 merges
        assert hits_to_ranges([1.0, 3.0001], 2.0) == [(1.0, 1.0), (3.0001, 3.0001)]


class TestExportRanges:
    @staticmethod
    def seg(index: int, start: float, end: float) -> dict:
        return {"index": index, "start_seconds": start, "end_seconds": end}

    def test_padding_and_clamping(self):
        segs = [self.seg(1, 0.5, 1.5), self.seg(2, 8.0, 9.5)]
        ranges = merge_export_ranges(segs, duration=10.0, padding_before=3.0, padding_after=3.0)
        assert len(ranges) == 2
        assert ranges[0] == {"clip_index": 1, "start_seconds": 0.0, "end_seconds": 4.5,
                             "duration_seconds": 4.5, "segment_indices": [1]}
        assert ranges[1] == {"clip_index": 2, "start_seconds": 5.0, "end_seconds": 10.0,
                             "duration_seconds": 5.0, "segment_indices": [2]}

    def test_overlapping_padded_ranges_are_merged(self):
        # Gap between hit spans (8.5 - 6.0 = 2.5) > merge gap, so these stay two segments,
        # but after 3s padding their ranges [2,9] and [5.5,12] overlap -> one clip.
        segs = [self.seg(1, 5.0, 6.0), self.seg(2, 8.5, 10.0)]
        ranges = merge_export_ranges(segs, duration=12.0, padding_before=3.0, padding_after=3.0)
        assert len(ranges) == 1
        assert ranges[0]["start_seconds"] == 2.0 and ranges[0]["end_seconds"] == 12.0
        assert ranges[0]["segment_indices"] == [1, 2]
        assert ranges[0]["duration_seconds"] == 10.0

    def test_touching_padded_ranges_merge(self):
        segs = [self.seg(1, 2.0, 3.0), self.seg(2, 5.0, 6.0)]
        ranges = merge_export_ranges(segs, duration=20.0, padding_before=1.0, padding_after=1.0)
        assert len(ranges) == 1 and ranges[0]["start_seconds"] == 1.0 and ranges[0]["end_seconds"] == 7.0
        assert ranges[0]["segment_indices"] == [1, 2]

    def test_separate_ranges_stay_separate(self):
        segs = [self.seg(1, 5.0, 6.0), self.seg(2, 13.0, 14.0)]
        ranges = merge_export_ranges(segs, duration=20.0, padding_before=3.0, padding_after=3.0)
        assert [(r["start_seconds"], r["end_seconds"], r["segment_indices"]) for r in ranges] == [
            (2.0, 9.0, [1]), (10.0, 17.0, [2]),
        ]

    def test_zero_padding(self):
        ranges = merge_export_ranges([self.seg(1, 5.0, 6.0)], duration=10.0, padding_before=0.0, padding_after=0.0)
        assert ranges[0]["start_seconds"] == 5.0 and ranges[0]["end_seconds"] == 6.0

    def test_padding_clamped_to_short_video(self):
        ranges = merge_export_ranges([self.seg(1, 0.0, 1.0)], duration=3.0, padding_before=5.0, padding_after=5.0)
        assert len(ranges) == 1 and ranges[0]["start_seconds"] == 0.0 and ranges[0]["end_seconds"] == 3.0

    def test_empty_and_invalid_duration(self):
        assert merge_export_ranges([], 10.0, 3.0, 3.0) == []
        assert merge_export_ranges([self.seg(1, 1.0, 2.0)], 0.0, 3.0, 3.0) == []
        assert merge_export_ranges([self.seg(1, 1.0, 2.0)], None, 3.0, 3.0) == []  # type: ignore[arg-type]
        assert merge_export_ranges([self.seg(1, 12.0, 13.0)], 10.0, 0.0, 0.0) == []

    def test_input_order_does_not_matter(self):
        segs = [self.seg(2, 8.0, 9.0), self.seg(1, 0.5, 1.5)]
        ranges = merge_export_ranges(segs, 10.0, 2.0, 2.0)
        assert [r["segment_indices"] for r in ranges] == [[1], [2]]


def test_resolve_search_settings(tmp_path):
    cfg = load_config(None, base_dir=tmp_path)
    defaults = resolve_search_settings(cfg)
    assert defaults == {"sample_fps": 2.0, "merge_gap_seconds": 2.0, "minimum_hits": 2,
                        "clip_padding_before": 3.0, "clip_padding_after": 3.0}
    over = resolve_search_settings(cfg, sample_fps=5, merge_gap_seconds=1.5, minimum_hits=3,
                                   clip_padding_before=0, clip_padding_after=1.25)
    assert over["sample_fps"] == 5.0 and over["merge_gap_seconds"] == 1.5 and over["minimum_hits"] == 3
    with pytest.raises(ValueError):
        resolve_search_settings(cfg, sample_fps=0)
    with pytest.raises(ValueError):
        resolve_search_settings(cfg, minimum_hits=0)
    with pytest.raises(ValueError):
        resolve_search_settings(cfg, clip_padding_before=-1)
