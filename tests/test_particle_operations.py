import numpy as np
import pandas as pd
import pytest
cv2 = pytest.importorskip("cv2", reason="OpenCV is required for particle cropping utilities.", exc_type=ImportError)


from src.core.particle_operations import (
    compute_square_for_rotated_rectangle,
    crop_particle_from_arrays,
    crop_rotated,
    detect_cropped_particle_on_boundary,
)

CROP_MODES = ['rotational_rectangle', 'centroid_square', 'centroid_square_rr', 'bounding_box', 'bounding_box_rr']


def _smooth_frame(side: int = 600) -> np.ndarray:
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.integers(0, 256, (side, side), dtype=np.uint8), (0, 0), 4)


def _full_frame_rotated_crop(image, center, size, angle):
    """The former crop_rotated(): rotate the whole frame, then slice the window (padding 0)."""
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)
    x0, y0 = int(center[0] - size[0] / 2), int(center[1] - size[1] / 2)
    return rotated[max(0, y0):min(image.shape[0], y0 + size[1]), max(0, x0):min(image.shape[1], x0 + size[0])]


@pytest.mark.parametrize('mode', CROP_MODES)
def test_crop_owns_its_data(mode):
    """No crop may be a view of the frame: Stage 2 keeps every crop of a sample, and a
    view keeps its whole (or whole rotated) frame alive."""
    frame = _smooth_frame()
    particle = pd.Series({
        'X': 300.0, 'Y': 280.0, 'bounding_x': 280, 'bounding_y': 240, 'bounding_w': 40, 'bounding_h': 80,
        'rot_rect_width': 35.0, 'rot_rect_height': 75.0, 'rot_rect_angle': 30.0,
    })
    crop, _ = crop_particle_from_arrays({'mode': mode, 'adaptive_padding_factor': 0.2}, frame, frame, particle)

    assert crop is not None and crop.size > 0
    assert crop.base is None
    assert not np.shares_memory(crop, frame)


@pytest.mark.parametrize('center, size, angle', [
    ((300.0, 280.0), (40, 90), 30.0),      # interior
    ((310.7, 255.2), (61, 23), -75.5),     # interior, fractional centre
    ((12.0, 300.0), (50, 120), 120.0),     # clipped at the left edge
    ((590.0, 595.0), (80, 80), 45.0),      # clipped at a corner
])
def test_crop_rotated_matches_full_frame_rotation(center, size, angle):
    """Warping only the window gives the window of the rotated full frame (same shape;
    pixel values within OpenCV's 1/32-pixel fixed-point resampling)."""
    frame = _smooth_frame()
    crop = crop_rotated(frame, center, size, angle, padding=0)
    reference = _full_frame_rotated_crop(frame, center, size, angle)

    assert crop.shape == reference.shape
    diff = np.abs(crop.astype(int) - reference.astype(int))
    assert diff.max() <= 2
    assert np.mean(diff > 0) < 0.02


def test_crop_rotated_window_outside_image_is_empty():
    """A window entirely outside the frame gives an empty crop (the former slicing
    wrapped negative indices around and returned a strip of the frame)."""
    frame = _smooth_frame()
    crop = crop_rotated(frame, (-60.0, 300.0), (40, 40), 10.0, padding=0)
    assert crop.size == 0


def test_compute_square_for_rotated_rectangle_builds_square_and_clips_to_image():
    """Square helper returns a square crop and respects image bounds."""
    center = (100.0, 150.0)
    width_with_padding = 60.0
    height_with_padding = 40.0
    angle_degrees = 45.0
    image_shape = (300, 300)

    x1, y1, x2, y2 = compute_square_for_rotated_rectangle(
        center,
        width_with_padding,
        height_with_padding,
        angle_degrees,
        image_shape
    )

    assert x2 - x1 == y2 - y1
    assert 0 <= x1 < x2 <= image_shape[1]
    assert 0 <= y1 < y2 <= image_shape[0]

    edge_center = (5.0, 5.0)
    x1_edge, y1_edge, x2_edge, y2_edge = compute_square_for_rotated_rectangle(
        edge_center,
        10.0,
        10.0,
        0.0,
        image_shape
    )
    assert x1_edge == 0
    assert y1_edge == 0
    assert x2_edge - x1_edge == y2_edge - y1_edge


def test_centroid_square_rr_mode_returns_square_crop():
    """centroid_square_rr mode yields a square crop and metadata entry."""
    crop_config = {'mode': 'centroid_square_rr', 'adaptive_padding_factor': 0.2}
    full_image = np.zeros((120, 120), dtype=np.uint8)
    particle_data = pd.Series({
        'X': 60.0,
        'Y': 60.0,
        'rot_rect_width': 30.0,
        'rot_rect_height': 20.0,
        'rot_rect_angle': 30.0,
    })

    crop, metadata = crop_particle_from_arrays(
        crop_config,
        full_image,
        full_image,
        particle_data
    )

    assert crop is not None
    assert crop.shape[0] == crop.shape[1]
    assert metadata.get('mode') == 'centroid_square_rr'
    assert 'square_bbox' in metadata


def test_boundary_detection_ignores_disconnected_edge_speck():
    """Disconnected edge specks should not flag the crop as boundary-touching."""
    img = np.full((120, 120), 255, dtype=np.uint8)
    cv2.ellipse(img, (60, 60), (18, 35), 0, 0, 360, 20, -1)
    img[0:2, 5:7] = 10  # small disconnected speck on the top edge

    result = detect_cropped_particle_on_boundary(
        image_crop_gray=img,
        crop_filename="synthetic_disconnected.png",
        illumination_mode_of_crop="collimated",
        threshold_params={
            "thresholding_mode": "fixed",
            "fixed_threshold_value": 128,
        },
    )

    assert result is False


def test_boundary_detection_flags_when_edge_artifact_connects_to_main_particle():
    """If an edge artifact is connected to the main body, boundary flag should remain true."""
    img = np.full((120, 120), 255, dtype=np.uint8)
    cv2.ellipse(img, (60, 60), (18, 35), 0, 0, 360, 20, -1)
    cv2.line(img, (60, 0), (60, 25), 20, 2)  # connected to the top of the main body

    result = detect_cropped_particle_on_boundary(
        image_crop_gray=img,
        crop_filename="synthetic_connected.png",
        illumination_mode_of_crop="collimated",
        threshold_params={
            "thresholding_mode": "fixed",
            "fixed_threshold_value": 128,
        },
    )

    assert result is True
