# tests/test_stage01_dense_frame_guard.py
"""Stage 1 copes with frames flooded by false detections.

A failed FG/BG subtraction can turn a frame into hundreds of false detections (sample
20261125_plate203_well7: five frames with 280-732 detections, median 12). Linking two
consecutive flooded frames kept trackpy's exact subnetwork solver busy until a 12-h job
limit. Two layers guard against this:

1. ``_exclude_dense_frames`` drops the detections of frames whose count exceeds
   ``max(min_detections, median_factor x median)`` before tracking, and fails the sample
   when more than ``max_excluded_frame_fraction`` of its frames are affected.
2. ``_track_particles_3d`` links with trackpy's adaptive search, which bounds the size of
   the subnetworks that trackpy solves exactly.
"""
import multiprocessing
import re
from typing import Dict, Set

import numpy as np
import pandas as pd
import pytest
import trackpy as tp

from src.stages import stage_01_initial_detection as stage1
from src.utils.common_exceptions import ConfigError, ImageProcessingError, ProcessingError

# Detection counts of the flooded frames of 20261125_plate203_well7 (median 12 per frame).
_FLOOD_FRAMES = {133: 280, 199: 732, 265: 471, 266: 433, 330: 548}
_GUARD_CONFIG = {'min_detections': 100, 'median_factor': 10, 'max_excluded_frame_fraction': 0.05}
_WELL_RADIUS_MM = 7.0
_WELL_CENTRE_MM = 7.75
_PIXEL_TO_MM = 0.004295
# Linking settings under which the flooded layout of seed 6 runs away without adaptive search.
_LINK_KW = dict(search_range_mm=0.55, memory_frames=5, min_track_length=10, track_in_2d=False)
_ADAPTIVE_KW = dict(adaptive_stop_mm=0.055, adaptive_step=0.95)


def _focal_depth_mm(frame: int) -> float:
    """Triangle focus sweep: 66-frame period, 0.35 mm steps, shallowest plane at frame 0, 66, ..."""
    step = frame % 66
    return 0.35 * (step if step <= 33 else 66 - step)


def _sample_mm(seed: int, flood: Dict[int, int]) -> pd.DataFrame:
    """12 drifting particles in each of 330 frames, plus uniform false detections in ``flood`` frames."""
    rng = np.random.default_rng(seed)

    def in_well(n: int):
        radius = _WELL_RADIUS_MM * np.sqrt(rng.random(n))
        angle = 2 * np.pi * rng.random(n)
        return _WELL_CENTRE_MM + radius * np.cos(angle), _WELL_CENTRE_MM + radius * np.sin(angle)

    x0, y0 = in_well(12)
    vx, vy = rng.normal(0, 0.05, 12), rng.normal(0, 0.05, 12)
    rows = []
    for frame in range(1, 331):
        xs, ys = x0 + vx * frame, y0 + vy * frame
        if frame in flood:
            fx, fy = in_well(flood[frame])
            xs, ys = np.r_[xs, fx], np.r_[ys, fy]
        z_mm = _focal_depth_mm(frame)
        rows.extend({'frame': frame, 'x_mm': x, 'y_mm': y, 'z_mm': z_mm} for x, y in zip(xs, ys))
    return pd.DataFrame(rows)


def _swimmers_mm(seed: int, n_animals: int = 60, p_detect: float = 0.5, speed_mm: float = 0.05) -> pd.DataFrame:
    """A dense normal sample: animals swimming with persistent random headings, each detected
    in a frame with probability ``p_detect`` (focus sweep), reflected at the well wall."""
    rng = np.random.default_rng(seed)
    radius = _WELL_RADIUS_MM * np.sqrt(rng.random(n_animals))
    angle = 2 * np.pi * rng.random(n_animals)
    pos = np.c_[_WELL_CENTRE_MM + radius * np.cos(angle), _WELL_CENTRE_MM + radius * np.sin(angle)]
    heading = 2 * np.pi * rng.random(n_animals)
    rows = []
    for frame in range(1, 331):
        heading += rng.normal(0, 0.3, n_animals)
        step = speed_mm * np.c_[np.cos(heading), np.sin(heading)]
        pos += step
        outside = np.hypot(pos[:, 0] - _WELL_CENTRE_MM, pos[:, 1] - _WELL_CENTRE_MM) > _WELL_RADIUS_MM
        pos[outside] -= 2 * step[outside]
        heading[outside] += np.pi
        detected = rng.random(n_animals) < p_detect
        z_mm = _focal_depth_mm(frame)
        rows.extend({'frame': frame, 'x_mm': x, 'y_mm': y, 'z_mm': z_mm} for x, y in pos[detected])
    return pd.DataFrame(rows)


def _fused_df(sample_mm: pd.DataFrame) -> pd.DataFrame:
    """The sample as Stage-1 fused detections: frame filename and pixel coordinates."""
    filenames = sample_mm['frame'].map(
        lambda frame: f"20261125_plateT_well7_f{frame:05d}_dpt-1.844_fd{_focal_depth_mm(frame):.2f}mm.png"
    )
    return pd.DataFrame({
        'source_image_filename': filenames,
        'X': sample_mm['x_mm'] / _PIXEL_TO_MM,
        'Y': sample_mm['y_mm'] / _PIXEL_TO_MM,
    })


def _frames_of(detections: pd.DataFrame) -> Set[int]:
    return {int(re.search(r'_f(\d+)', name).group(1)) for name in detections['source_image_filename']}


def _partition(tracks: pd.DataFrame) -> Set[frozenset]:
    """Tracks as sets of detections, independent of the track numbering."""
    return {
        frozenset(zip(group['frame'], group['x'].round(9), group['y'].round(9)))
        for _, group in tracks.groupby('track_id')
    }


def _link_flooded_sample() -> None:
    """Child-process target: link the flooded layout that runs away without adaptive search."""
    stage1._track_particles_3d(_sample_mm(6, _FLOOD_FRAMES), **_LINK_KW, **_ADAPTIVE_KW)


def test_guard_excludes_exactly_the_flooded_frames():
    fused = _fused_df(_sample_mm(6, _FLOOD_FRAMES))

    kept, excluded = stage1._exclude_dense_frames(fused, _GUARD_CONFIG, 330, 'plateT')

    assert _frames_of(excluded) == set(_FLOOD_FRAMES)
    # The real particles of the flooded frames go with them; every other frame is kept whole.
    assert len(kept) == 12 * (330 - len(_FLOOD_FRAMES))
    assert len(kept) + len(excluded) == len(fused)


def test_guard_leaves_a_normal_sample_untouched():
    fused = _fused_df(_sample_mm(6, {}))

    kept, excluded = stage1._exclude_dense_frames(fused, _GUARD_CONFIG, 330, 'plateT')

    assert excluded.empty
    assert len(kept) == len(fused)


def test_guard_fails_the_sample_when_too_many_frames_are_flooded():
    flood = {frame: 300 for frame in range(10, 330, 16)}   # 20 of 330 frames, more than 5 %
    fused = _fused_df(_sample_mm(1, flood))

    with pytest.raises(ImageProcessingError, match="Dense-frame guard"):
        stage1._exclude_dense_frames(fused, _GUARD_CONFIG, 330, 'plateT')


def test_adaptive_search_leaves_tracks_of_a_dense_normal_sample_unchanged():
    sample = _swimmers_mm(seed=3)

    plain = stage1._track_particles_3d(sample, **_LINK_KW)
    adaptive = stage1._track_particles_3d(sample, **_LINK_KW, **_ADAPTIVE_KW)

    assert _partition(adaptive) == _partition(plain)


def test_adaptive_search_bounds_linking_of_flooded_frames():
    """Without adaptive search this layout keeps trackpy busy for many minutes; with it,
    linking takes about a second. Runs in a child process so a regression fails instead of
    hanging the test suite."""
    child = multiprocessing.get_context('spawn').Process(target=_link_flooded_sample)
    child.start()
    child.join(timeout=120)
    still_running = child.is_alive()
    if still_running:
        child.terminate()
        child.join()

    assert not still_running, "linking the flooded frames did not finish within 120 s"
    assert child.exitcode == 0


def test_oversized_subnetwork_stops_the_sample(monkeypatch):
    def raise_oversize(*args, **kwargs):
        raise tp.SubnetOversizeException("Subnetwork contains 471 points")

    monkeypatch.setattr(stage1.tp, 'link', raise_oversize)

    with pytest.raises(ProcessingError, match="too large to solve"):
        stage1._track_particles_3d(_sample_mm(6, {}), **_LINK_KW, **_ADAPTIVE_KW)


@pytest.mark.parametrize("key, value", [("adaptive_stop_fraction", 0.0), ("adaptive_step", 1.0)])
def test_adaptive_settings_outside_0_1_are_rejected(key, value):
    tracking_config = {
        'enabled': True, 'track_in_2d': True, 'search_range_mm': 1.0, 'memory_frames': 10,
        'min_track_length': 5, 'adaptive_stop_fraction': 0.1, 'adaptive_step': 0.95, key: value,
    }

    with pytest.raises(ConfigError, match=key):
        stage1.run_particle_tracking(_fused_df(_sample_mm(6, {})), 'plateT', tracking_config, 10, 1.0, _PIXEL_TO_MM)
