"""Stage 2 (and the Stage-3 crop copy) fail instead of silently dropping particles.

A sample with an unreadable frame or a final particle without its crop file must fail as
a whole: run_pipeline.py then marks it failed, writes no completion marker and adds none of
its rows to the batch rollups, instead of passing on an incomplete sample.
"""
import os

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2", reason="OpenCV is required for Stage 2 cropping.", exc_type=ImportError)

from src.core.particle_operations import normalized_crop_config
from src.stages import stage_02_characterization as stage2
from src.stages.stage_03_filtering_and_classification import _copy_filtered_crops
from src.utils.common_exceptions import ImageProcessingError, ProcessingError

FRAME_NAME = "20261128_plate1_well1_f00007_dpt0.000_fd0.00mm.png"
CROP_CONFIG = normalized_crop_config({'mode': 'bounding_box', 'adaptive_padding_factor': 0.2})


def _final_particles(image_filename=FRAME_NAME) -> pd.DataFrame:
    return pd.DataFrame([{
        'source_image_filename': image_filename, 'track_id': 3, 'X': 50.0, 'Y': 60.0,
        'bounding_x': 40, 'bounding_y': 45, 'bounding_w': 20, 'bounding_h': 30,
    }])


@pytest.fixture
def image_dir(tmp_path):
    frame = np.full((120, 120, 3), 200, dtype=np.uint8)
    cv2.circle(frame, (50, 60), 10, (20, 20, 20), -1)
    assert cv2.imwrite(str(tmp_path / FRAME_NAME), frame)
    return str(tmp_path)


def test_image_processing_error_is_a_pipeline_processing_error():
    """run_pipeline.py logs ProcessingError as 'HALTED processing' (not as unexpected)."""
    assert issubclass(ImageProcessingError, ProcessingError)


def test_crop_particles_raises_without_frame_number():
    frame = np.zeros((120, 120), dtype=np.uint8)
    particles = _final_particles().assign(s1_original_index=0)
    with pytest.raises(ImageProcessingError, match="frame number"):
        stage2.crop_particles(
            frame, frame, particles, CROP_CONFIG, 'S', 'no_frame_token.png', None,
            'collimated', {'thresholding_mode': 'fixed', 'otsu_threshold_multiplier': 1.0,
                           'fixed_threshold_value': 128},
        )


def test_unreadable_frame_raises(tmp_path):
    with pytest.raises(ImageProcessingError, match="Failed to load image"):
        stage2._load_frame_or_raise(str(tmp_path / "missing.png"))


def test_final_crops_written_for_every_particle(image_dir, tmp_path):
    out_dir = str(tmp_path / "out")
    result = stage2.crop_and_save_final_particle_images(_final_particles(), image_dir, CROP_CONFIG, 'S', out_dir)

    filename = result.loc[0, 'final_crop_filename']
    assert isinstance(filename, str)
    assert os.path.exists(os.path.join(out_dir, 'final_particles', filename))


def test_final_crop_raises_when_source_image_unreadable(tmp_path):
    with pytest.raises(ImageProcessingError, match="Failed to load image"):
        stage2.crop_and_save_final_particle_images(
            _final_particles(), str(tmp_path), CROP_CONFIG, 'S', str(tmp_path / "out")
        )


def test_final_crop_raises_on_invalid_source_filename(image_dir, tmp_path):
    with pytest.raises(ImageProcessingError, match="no valid source image filename"):
        stage2.crop_and_save_final_particle_images(
            _final_particles(image_filename=np.nan), image_dir, CROP_CONFIG, 'S', str(tmp_path / "out")
        )


def test_final_crop_raises_when_imwrite_returns_false(image_dir, tmp_path, monkeypatch):
    """OpenCV reports most write failures by returning False, not by raising."""
    monkeypatch.setattr(stage2.cv2, 'imwrite', lambda *args, **kwargs: False)
    with pytest.raises(ImageProcessingError, match="imwrite returned False"):
        stage2.crop_and_save_final_particle_images(_final_particles(), image_dir, CROP_CONFIG, 'S', str(tmp_path / "out"))


@pytest.mark.parametrize('crop_filename', [np.nan, None, 'not_there.png'])
def test_stage3_copy_raises_for_particle_without_crop(tmp_path, crop_filename):
    df = pd.DataFrame([{'crop_filename': crop_filename}])
    with pytest.raises(ImageProcessingError):
        _copy_filtered_crops(df, str(tmp_path), [str(tmp_path / "dest")])
