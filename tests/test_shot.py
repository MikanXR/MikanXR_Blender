"""Tests of the pure modules. Run with: python -m pytest tests"""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mikanxr_blender"))

import convert  # noqa: E402
import shot as shot_module  # noqa: E402
import synthetic_shot  # noqa: E402


def test_loads_a_synthetic_shot(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    shot = shot_module.load_shot(folder)

    assert shot.frame_count == synthetic_shot.FRAME_COUNT
    assert shot.image_width == synthetic_shot.IMAGE_WIDTH
    assert shot.plate_path.name == "plate.mp4"
    assert len(shot.meshes) == 1
    assert shot.meshes[0].name == "Table"
    assert shot.meshes[0].local_to_world == synthetic_shot.mesh_local_to_world()
    assert shot.environment is not None and shot.environment.width == 128
    assert shot.lighting is not None and len(shot.lighting.sh_coefficients) == 27
    assert shot.frames[2].camera_to_world == synthetic_shot.camera_frames()[2]["matrix"]


def test_accepts_the_manifest_path(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    assert shot_module.load_shot(folder / "shot.json").frame_count == synthetic_shot.FRAME_COUNT


def test_lighting_is_optional(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_lighting=False)
    shot = shot_module.load_shot(folder)
    assert shot.lighting is None and shot.environment is None


def _rewrite_manifest(folder, change):
    path = folder / "shot.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_refuses_a_newer_version(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_manifest(folder, lambda m: m.update(version=2))
    with pytest.raises(shot_module.ShotError, match="Update the add-on"):
        shot_module.load_shot(folder)


def test_refuses_another_format(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_manifest(folder, lambda m: m.update(format="something-else"))
    with pytest.raises(shot_module.ShotError):
        shot_module.load_shot(folder)


def test_refuses_a_member_outside_the_folder(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    (tmp_path / "outside.mp4").write_bytes(b"x")
    _rewrite_manifest(folder, lambda m: m.update(plate="../outside.mp4"))
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


def test_refuses_a_missing_member(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    (folder / "camera.json").unlink()
    with pytest.raises(shot_module.ShotError, match="missing"):
        shot_module.load_shot(folder)


def test_records_are_numbered_by_time(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert shot_module.frame_numbers(shot) == [1, 2, 3, 4, 5]


def test_a_plate_frame_without_a_pose_leaves_a_gap(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    # The second plate frame was recorded without a pose, so every later record is a frame on
    for frame in shot.frames[1:]:
        frame.time_us += synthetic_shot.FRAME_PERIOD_US
    assert shot_module.frame_numbers(shot) == [1, 3, 4, 5, 6]


def test_a_plate_frame_just_past_its_mark_shows_a_frame_later():
    # Times from a real take against the plate's own 30 fps: the second plate frame is
    # presented 7 microseconds after frame 3's mark, so Blender first shows it on frame 4
    assert [shot_module.first_frame_showing(t, 30.0) for t in (0, 66674, 100012, 133349)] == [1, 4, 5, 6]
    # A plate frame on its mark, as rounded to whole microseconds, shows on that frame
    assert [shot_module.first_frame_showing(t, 30.0) for t in (33333, 66667, 100000)] == [2, 3, 4]


def test_a_repeated_plate_frame_holds_its_record(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    for frame, time_us in zip(shot.frames, (0, 66674, 100012, 133349, 166687)):
        frame.time_us = time_us
    records = shot_module.records_by_frame(shot, 30.0)
    assert [shot.frames.index(record) for record in records] == [0, 0, 0, 1, 2, 3, 4]


def test_axis_conversion_keeps_up_and_forward():
    assert convert.direction_to_blender((0.0, 1.0, 0.0)) == (0.0, 0.0, 1.0)
    # Mikan's forward, -Z, is Blender's +Y
    assert convert.direction_to_blender((0.0, 0.0, -1.0)) == (0.0, 1.0, 0.0)
    assert convert.direction_to_blender((1.0, 0.0, 0.0)) == (1.0, 0.0, 0.0)


def test_the_two_axis_matrices_are_inverses():
    product = convert.matmul(convert.MIKAN_TO_BLENDER, convert.BLENDER_TO_MIKAN)
    for row in range(4):
        for column in range(4):
            assert product[row][column] == (1.0 if row == column else 0.0)


def test_mesh_matrix_moves_a_converted_vertex_to_the_converted_world_point():
    transform = synthetic_shot.mesh_local_to_world()
    local = (0.5, 0.0, -0.5)
    world = tuple(sum(transform[r][c] * (local + (1.0,))[c] for c in range(4)) for r in range(3))

    blender_matrix = convert.mesh_matrix_to_blender(transform)
    blender_local = convert.point_to_blender(local) + (1.0,)
    blender_world = tuple(sum(blender_matrix[r][c] * blender_local[c] for c in range(4)) for r in range(3))

    for found, expected in zip(blender_world, convert.point_to_blender(world)):
        assert found == pytest.approx(expected, abs=1.0e-9)


def test_projection_of_the_look_target_is_the_principal_point():
    frame = synthetic_shot.camera_frames()[0]
    pixel = convert.project_to_pixel(frame["matrix"], frame["fx"], frame["fy"], frame["cx"], frame["cy"], (0.2, 0.75, -0.4))
    assert pixel[0] == pytest.approx(frame["cx"], abs=1.0e-6)
    assert pixel[1] == pytest.approx(frame["cy"], abs=1.0e-6)


def test_projection_rejects_a_point_behind_the_camera():
    matrix = synthetic_shot.look_at_camera_to_world((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    assert convert.project_to_pixel(matrix, 1000.0, 1000.0, 500.0, 500.0, (0.0, 0.0, 1.0)) is None


def test_quaternion_of_identity_and_a_quarter_turn():
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert convert.quaternion_from_matrix(identity) == pytest.approx((1.0, 0.0, 0.0, 0.0))
    # A quarter turn about +Z
    quarter = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    half = math.sqrt(0.5)
    assert convert.quaternion_from_matrix(quarter) == pytest.approx((half, 0.0, 0.0, half))


def test_continuous_quaternions_flip_a_far_neighbour():
    result = convert.continuous_quaternions([(1.0, 0.0, 0.0, 0.0), (-0.99, -0.1, 0.0, 0.0)])
    assert result[1] == (0.99, 0.1, -0.0, -0.0)


def test_frame_rate_splits_into_fps_and_base():
    fps, base = convert.blender_frame_rate(29.97)
    assert fps == 30
    assert fps / base == pytest.approx(29.97)


def test_pixel_aspect_is_square_for_matching_focal_lengths():
    assert convert.pixel_aspect_from_intrinsics(1450.0, 1450.0) == (1.0, 1.0)
    x, y = convert.pixel_aspect_from_intrinsics(1000.0, 1020.0)
    assert (x, y) == (pytest.approx(1.02), 1.0)
