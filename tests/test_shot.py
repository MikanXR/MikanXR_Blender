"""Tests of the pure modules. Run with: python -m pytest tests"""

import json
import math
import struct
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mikanxr_blender"))

import convert  # noqa: E402
import shot as shot_module  # noqa: E402
import synthetic_shot  # noqa: E402
import wav  # noqa: E402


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
    _rewrite_manifest(folder, lambda m: m.update(version=3))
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


def _transform_point(matrix, point):
    return tuple(sum(matrix[r][c] * (tuple(point) + (1.0,))[c] for c in range(4)) for r in range(3))


def _assert_points_close(found, expected, tolerance=1.0e-5):
    for a, b in zip(found, expected):
        assert a == pytest.approx(b, abs=tolerance)


def _rotation(axis, angle, translation=(0.0, 0.0, 0.0)):
    return convert.matrix_from_joint_pose(synthetic_shot._axis_angle_quaternion(axis, angle) + tuple(translation))


def test_loads_the_synthetic_avatar(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert len(shot.avatars) == 1
    avatar = shot.avatars[0]
    assert avatar.name == synthetic_shot.AVATAR_NAME
    assert avatar.joint_names == synthetic_shot.AVATAR_JOINT_NAMES
    assert avatar.joint_parents == synthetic_shot.AVATAR_JOINT_PARENTS
    assert avatar.morph_target_names == synthetic_shot.AVATAR_MORPH_NAMES
    assert avatar.model_path is not None and avatar.model_path.name == f"{avatar.model_sha256}.vrm"
    for found, expected in zip(avatar.rest_pose, synthetic_shot.avatar_rest_pose()):
        assert found == pytest.approx(expected)

    expected_records = synthetic_shot.avatar_records()
    assert len(avatar.records) == len(expected_records)
    time_us, root, joints, morphs = expected_records[2]
    record = avatar.records[2]
    assert record.time_us == time_us
    for found_row, expected_row in zip(record.root_to_world, root):
        assert found_row == pytest.approx(expected_row, abs=1.0e-6)
    for found, expected in zip(record.joint_poses, joints):
        assert found == pytest.approx(expected, abs=1.0e-6)
    assert record.morph_weights == pytest.approx(morphs)


def test_avatars_are_optional(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_avatars=False)
    shot = shot_module.load_shot(folder)
    assert shot.avatars == []
    assert shot.frame_count == synthetic_shot.FRAME_COUNT and len(shot.meshes) == 1


def _rewrite_avatars(folder, change):
    path = folder / "avatars.json"
    table = json.loads(path.read_text(encoding="utf-8"))
    change(table)
    path.write_text(json.dumps(table), encoding="utf-8")


def test_an_avatar_without_a_model_file_has_no_model_path(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_avatars(folder, lambda t: t["avatars"][0].pop("model"))
    assert shot_module.load_shot(folder).avatars[0].model_path is None


def test_avatar_record_size():
    # 8 bytes of time, then 16 root, 7 per joint and 1 per morph target floats
    assert shot_module.avatar_record_size(3, 2) == 8 + 4 * (16 + 21 + 2)


def test_refuses_a_short_avatars_bin(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    path = folder / "avatars.bin"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(shot_module.ShotError, match="short"):
        shot_module.load_shot(folder)


def test_refuses_a_missing_avatars_bin(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    (folder / "avatars.bin").unlink()
    with pytest.raises(shot_module.ShotError, match="avatars.bin"):
        shot_module.load_shot(folder)


def test_refuses_another_avatars_format(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_avatars(folder, lambda t: t.update(format="something-else"))
    with pytest.raises(shot_module.ShotError, match="mikan-shot-avatars"):
        shot_module.load_shot(folder)


def test_refuses_a_newer_avatars_version(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_avatars(folder, lambda t: t.update(version=2))
    with pytest.raises(shot_module.ShotError, match="Update the add-on"):
        shot_module.load_shot(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda a: a.update(joint_parents=[-1, 0]), "3 joint names and 2 joint parents"),
        (lambda a: a.update(rest_pose=a["rest_pose"][:-1]), "rest pose values"),
        (lambda a: a.update(joint_parents=[-1, 0, 5]), "not a joint"),
        (lambda a: a.update(joint_names=["hips", "spine", 3]), "not a list of names"),
        (lambda a: a.update(record_offset=-8), "record_offset"),
    ],
)
def test_refuses_a_malformed_avatar(tmp_path, change, message):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_avatars(folder, lambda t: change(t["avatars"][0]))
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(folder)


def test_refuses_records_out_of_time_order(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    records = synthetic_shot.avatar_records()
    records[1], records[2] = records[2], records[1]
    (folder / "avatars.bin").write_bytes(synthetic_shot.pack_avatar_records(records))
    with pytest.raises(shot_module.ShotError, match="out of time order"):
        shot_module.load_shot(folder)


def test_refuses_two_avatars_sharing_records(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_avatars(folder, lambda t: t["avatars"].append(dict(t["avatars"][0], name="Copy")))
    with pytest.raises(shot_module.ShotError, match="share bytes"):
        shot_module.load_shot(folder)


def test_avatar_records_go_to_the_camera_frames(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    held = shot_module.avatar_records_by_frame(shot, shot.avatars[0])
    assert [number for number, _ in held] == shot_module.frame_numbers(shot)
    assert [record for _, record in held] == shot.avatars[0].records


def test_avatar_records_hold_on_a_repeated_plate_frame(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    avatar = shot.avatars[0]
    for record, time_us in zip(avatar.records, (0, 66674, 100012, 133349, 166687)):
        record.time_us = time_us
    held = shot_module.avatar_records_by_frame(shot, avatar, 30.0)
    assert [number for number, _ in held] == [1, 2, 3, 4, 5, 6, 7]
    assert [avatar.records.index(record) for _, record in held] == [0, 0, 0, 1, 2, 3, 4]


def _rewrite_stem(folder, change):
    _rewrite_manifest(folder, lambda m: change(m["audio"]["stems"][0]))


def test_audio_is_optional(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_audio=False)
    shot = shot_module.load_shot(folder)
    assert shot.audio is None
    assert shot.frame_count == synthetic_shot.FRAME_COUNT


def test_loads_the_synthetic_audio_stems(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    shot = shot_module.load_shot(folder)
    assert shot.audio is not None and len(shot.audio.stems) == len(synthetic_shot.AUDIO_STEMS)
    for index, (stem, expected) in enumerate(zip(shot.audio.stems, synthetic_shot.AUDIO_STEMS)):
        label, kind, sample_rate, channel_count, frame_count = expected
        assert (stem.label, stem.kind, stem.sample_format) == (label, kind, "s16")
        assert (stem.sample_rate, stem.channel_count, stem.frame_count) == (sample_rate, channel_count, frame_count)
        assert stem.path == (folder / "audio" / f"{label}.wav").resolve() and stem.path.is_file()
        assert stem.anchors == [tuple(anchor) for anchor in synthetic_shot.audio_stem_anchors(index)]


def test_a_stem_whose_file_is_missing_still_loads(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    (folder / "audio" / "mic.wav").unlink()
    stem = shot_module.load_shot(folder).audio.stems[0]
    assert stem.label == "mic" and not stem.path.is_file()


def test_refuses_a_stem_outside_the_folder(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    (tmp_path / "outside.wav").write_bytes(b"x")
    _rewrite_stem(folder, lambda s: s.update(file="../outside.wav"))
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s.update(kind="output"), "'kind' is 'output'"),
        (lambda s: s.pop("kind"), "'kind' is None"),
        (lambda s: s.update(sample_format="u8"), "'sample_format' is 'u8'"),
        (lambda s: s.update(label=""), "no valid 'label'"),
        (lambda s: s.update(file=""), "empty member"),
        (lambda s: s.update(sample_rate=0), "no valid 'sample_rate'"),
        (lambda s: s.update(sample_rate="48000"), "no valid 'sample_rate'"),
        (lambda s: s.update(channel_count=0), "no valid 'channel_count'"),
        (lambda s: s.update(frame_count=-1), "no valid 'frame_count'"),
        (lambda s: s.update(anchors={}), "'anchors' is not a list"),
        (lambda s: s.update(anchors=[[0, 0], [4800]]), "not a \\[frame, time_us\\] pair"),
        (lambda s: s.update(anchors=[[0, 0], [4800.5, 100000]]), "not a \\[frame, time_us\\] pair"),
        (lambda s: s.update(anchors=[[0, 0], "4800,100000"]), "not a \\[frame, time_us\\] pair"),
        (lambda s: s.update(anchors=[[-1, 0]]), "not a \\[frame, time_us\\] pair"),
        (lambda s: s.update(anchors=[[4800, 100000], [0, 0]]), "anchors out of order"),
        (lambda s: s.update(anchors=[[0, 0], [4800, 0]]), "anchors out of order"),
    ],
)
def test_refuses_a_malformed_stem(tmp_path, change, message):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_stem(folder, change)
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(audio=[]), "malformed audio block"),
        (lambda m: m.update(audio={}), "no 'stems'"),
        (lambda m: m.update(audio={"stems": {}}), "'stems' is not a list"),
        (lambda m: m.update(audio={"stems": ["mic"]}), "audio stem 0 is malformed"),
    ],
)
def test_refuses_a_malformed_audio_block(tmp_path, change, message):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_manifest(folder, change)
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(folder)


def _stem(sample_rate, anchors):
    return shot_module.AudioStem(
        label="mic", kind="input", path=Path("mic.wav"), sample_rate=sample_rate, channel_count=2,
        sample_format="f32", frame_count=0, anchors=anchors,
    )


def test_a_stem_on_its_nominal_rate_has_no_offset():
    stem = _stem(48000, [(0, 0), (48000, 1000000), (96000, 2000000)])
    assert shot_module.stem_measured_rate(stem) == pytest.approx(48000.0)
    assert convert.stem_offset_ms(stem.anchors, 48000, 60000000) == pytest.approx(0.0, abs=1.0e-9)


def test_a_slow_device_puts_its_sound_before_the_picture():
    # A second of the device's clock took 1.000021 seconds of plate time
    stem = _stem(96000, [(0, 0), (96000, 1000021), (192000, 2000042)])
    assert shot_module.stem_measured_rate(stem) == pytest.approx(96000.0 / 1.000021)
    # After a minute the device has made 21 parts in a million fewer frames than nominal
    assert convert.stem_offset_ms(stem.anchors, 96000, 60000000) == pytest.approx(-60000.0 * 21.0e-6 / 1.000021, abs=1.0e-6)


def test_a_fast_device_puts_its_sound_after_the_picture():
    assert convert.stem_offset_ms([(0, 0), (48048, 1000000)], 48000, 10000000) == pytest.approx(10.0)


def test_a_first_anchor_off_zero_carries_into_the_offset():
    # Stem frame 0 was captured 5 ms into the plate, on a device that keeps its nominal rate
    assert convert.stem_offset_ms([(0, 5000), (48000, 1005000)], 48000, 10000000) == pytest.approx(-5.0)


def test_a_stem_with_one_anchor_has_no_measured_rate():
    stem = _stem(48000, [(0, 0)])
    assert shot_module.stem_measured_rate(stem) is None
    with pytest.raises(ValueError):
        convert.stem_frame_at_plate_time(stem.anchors, 1000000)
    with pytest.raises(ValueError):
        convert.plate_time_at_stem_frame(stem.anchors, 48000)


# A device 0.1 percent fast for two seconds, then 0.05 percent slow for two
TWO_SLOPE_ANCHORS = [(0, 0), (48048, 1000000), (96096, 2000000), (144072, 3000000), (192048, 4000000)]


def test_the_anchor_map_is_straight_between_anchors():
    for frame, time in TWO_SLOPE_ANCHORS:
        assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, frame) == pytest.approx(time, abs=1.0e-6)
        assert convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, time) == pytest.approx(frame, abs=1.0e-6)
    # Half way along a segment of each slope
    assert convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, 500000) == pytest.approx(24024.0)
    assert convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, 2500000) == pytest.approx(96096.0 + 23988.0)
    assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, 24024) == pytest.approx(500000.0)
    assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, 96096 + 23988) == pytest.approx(2500000.0)


def test_the_anchor_map_runs_past_its_ends_on_the_end_slopes():
    # Past the last anchor on the slow slope, 47976 frames a second
    assert convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, 6000000) == pytest.approx(192048.0 + 2 * 47976.0)
    assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, 192048 + 47976) == pytest.approx(5000000.0)
    # Before the first on the fast slope, 48048 frames a second
    assert convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, -1000000) == pytest.approx(-48048.0)
    assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, -24024) == pytest.approx(-500000.0)


def test_the_anchor_map_and_its_inverse_undo_each_other():
    for time in (-750000, 0, 1, 999999, 1000000, 1234567, 2000001, 3999999, 4000000, 9000000):
        frame = convert.stem_frame_at_plate_time(TWO_SLOPE_ANCHORS, time)
        assert convert.plate_time_at_stem_frame(TWO_SLOPE_ANCHORS, frame) == pytest.approx(time, abs=1.0e-6)


def test_anchors_covering_a_span_add_an_end_on_each_end_slope():
    covering = convert.anchors_covering(TWO_SLOPE_ANCHORS[1:], 0.0, 5000000.0)
    assert covering[0] == pytest.approx((0.0, 0.0), abs=1.0e-6)
    assert covering[-1] == pytest.approx((192048.0 + 47976.0, 5000000.0))
    assert covering[1:-1] == [(float(frame), float(time)) for frame, time in TWO_SLOPE_ANCHORS[1:]]
    # A span the anchors already cover adds nothing
    assert len(convert.anchors_covering(TWO_SLOPE_ANCHORS, 0.0, 4000000.0)) == len(TWO_SLOPE_ANCHORS)


def test_the_worst_offset_of_a_stem_can_be_inside_it():
    # 2 ms after the picture two seconds in, and back to 1 ms after it at the stem's end
    assert convert.stem_offset_ms(TWO_SLOPE_ANCHORS, 48000, 4000000) == pytest.approx(1.0)
    assert convert.stem_worst_offset_ms(TWO_SLOPE_ANCHORS, 48000, 192048) == pytest.approx(2.0)
    # A stem that ends before the turn has its worst at its end
    assert convert.stem_worst_offset_ms(TWO_SLOPE_ANCHORS, 48000, 48048) == pytest.approx(1.0)
    # A slow device's worst offset is before the picture, and keeps its sign
    assert convert.stem_worst_offset_ms([(0, 0), (47952, 1000000)], 48000, 479520) == pytest.approx(-10.0)


def test_a_corrected_stem_runs_from_plate_zero_to_the_stems_end():
    assert convert.stem_end_time_us(TWO_SLOPE_ANCHORS, 192048) == pytest.approx(4000000.0)
    assert convert.corrected_stem_frame_count(TWO_SLOPE_ANCHORS, 48000, 192048) == 192000
    # The stem runs a second past its last anchor, on the slow slope
    assert convert.corrected_stem_frame_count(TWO_SLOPE_ANCHORS, 48000, 192048 + 47976) == 240000
    # A stem whose first frame is 5 ms into the plate starts with that much silence
    assert convert.corrected_stem_frame_count([(0, 5000), (48000, 1005000)], 48000, 48000) == 48240


def _write_wav(path, layout, frame_count, rf64=None):
    data = bytes(range(256)) * (frame_count * layout.frame_bytes // 256 + 1)
    data = data[: frame_count * layout.frame_bytes]
    path.write_bytes(wav.header(layout, frame_count, rf64) + data + (b"\0" if len(data) % 2 else b""))
    return data


@pytest.mark.parametrize(
    "layout",
    [
        wav.WavLayout(48000, 2, 16, False),
        wav.WavLayout(44100, 1, 24, False),
        wav.WavLayout(96000, 2, 32, False),
        wav.WavLayout(96000, 2, 32, True),
        wav.WavLayout(48000, 6, 24, False, extensible=True, channel_mask=0x3F),
        wav.WavLayout(96000, 2, 32, True, extensible=True, channel_mask=0x3),
    ],
)
@pytest.mark.parametrize("rf64", [False, True])
def test_a_wav_header_reads_back_as_written(tmp_path, layout, rf64):
    path = tmp_path / "stem.wav"
    data = _write_wav(path, layout, 101, rf64)
    found = wav.read_layout(path)
    assert (found.sample_rate, found.channel_count, found.bits, found.is_float) == (
        layout.sample_rate, layout.channel_count, layout.bits, layout.is_float,
    )
    assert (found.extensible, found.channel_mask) == (layout.extensible, layout.channel_mask)
    assert found.frame_count == 101
    assert path.read_bytes()[found.data_offset : found.data_offset + len(data)] == data
    assert path.read_bytes()[:4] == (b"RF64" if rf64 else b"RIFF")


def test_a_wav_header_is_rf64_only_past_what_riff_holds():
    layout = wav.WavLayout(96000, 2, 32, True)
    assert wav.header(layout, 1000)[:4] == b"RIFF"
    assert wav.header(layout, (1 << 32) // 8)[:4] == b"RF64"


def test_the_standard_library_reads_a_pcm_header_written_here(tmp_path):
    import wave

    path = tmp_path / "stem.wav"
    _write_wav(path, wav.WavLayout(48000, 2, 16, False), 77)
    with wave.open(str(path), "rb") as handle:
        assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes()) == (2, 2, 48000, 77)


def test_reads_the_layout_of_the_synthetic_stems(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    for label, _, sample_rate, channel_count, frame_count in synthetic_shot.AUDIO_STEMS:
        found = wav.read_layout(folder / "audio" / f"{label}.wav")
        assert (found.sample_rate, found.channel_count, found.bits, found.is_float) == (sample_rate, channel_count, 16, False)
        assert found.frame_count == frame_count and not found.extensible


def test_a_wav_whose_data_size_was_never_filled_in_is_read_to_its_end(tmp_path):
    path = tmp_path / "stem.wav"
    layout = wav.WavLayout(48000, 2, 16, False)
    head = bytearray(wav.header(layout, 0))
    head[-4:] = b"\xff\xff\xff\xff"
    path.write_bytes(bytes(head) + bytes(4 * 50))
    assert wav.read_layout(path).frame_count == 50


@pytest.mark.parametrize(
    "content, message",
    [
        (b"not a wav", "is not a WAV file"),
        (b"RIFF\x04\x00\x00\x00WAVE", "no format chunk"),
        (b"RIFF\x00\x00\x00\x00WAVEdata\x00\x00\x00\x00", "no format chunk before its data"),
        (wav.header(wav.WavLayout(48000, 2, 16, False), 0)[:-8], "no data chunk"),
        # 8 bit PCM, and 64 bit float
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\x80\xbb\x00\x00\x01\x00\x08\x00", "is not read"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x01\x00\x80\xbb\x00\x00\x00\xdc\x05\x00\x08\x00\x40\x00", "is not read"),
        # A block size that is not the channels times the sample size
        (b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x02\x00\x80\xbb\x00\x00\x00\xee\x02\x00\x02\x00\x10\x00", "does not add up"),
    ],
)
def test_refuses_a_file_that_is_not_a_stems_kind_of_wav(tmp_path, content, message):
    path = tmp_path / "stem.wav"
    path.write_bytes(content)
    with pytest.raises(wav.WavError, match=message):
        wav.read_layout(path)


def test_the_imported_model_faces_blender_minus_y():
    # The model's up is Blender's up, its forward (-Z) is Blender's -Y, and its +X is Blender's -X
    k = convert.MODEL_TO_IMPORTED
    assert _transform_point(k, (0.0, 1.0, 0.0)) == (0.0, 0.0, 1.0)
    assert _transform_point(k, (0.0, 0.0, -1.0)) == (0.0, -1.0, 0.0)
    assert _transform_point(k, (1.0, 0.0, 0.0)) == (-1.0, 0.0, 0.0)
    # A half turn about Blender's +Z after the axis change
    half_turn_z = [[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    assert convert.matmul(half_turn_z, convert.MIKAN_TO_BLENDER) == k
    # The same as the axis change after a half turn about the model's +Y
    half_turn_y = [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    assert convert.matmul(convert.MIKAN_TO_BLENDER, half_turn_y) == k


def test_inverse_of_a_scaled_turned_moved_matrix():
    matrix = _rotation((0.3, 1.0, -0.2), 0.7, (0.5, -1.0, 2.0))
    for row in range(3):
        for column in range(3):
            matrix[row][column] *= 1.5
    product = convert.matmul(matrix, convert.inverse(matrix))
    for row in range(4):
        assert product[row] == pytest.approx(convert.IDENTITY[row], abs=1.0e-12)


def test_joint_pose_matrix_decomposes_back():
    quaternion = synthetic_shot._axis_angle_quaternion((0.3, 1.0, -0.2), 0.7)
    location, rotation, scale = convert.decompose(convert.matrix_from_joint_pose(quaternion + (0.5, -1.0, 2.0)))
    assert location == pytest.approx((0.5, -1.0, 2.0))
    assert scale == pytest.approx((1.0, 1.0, 1.0))
    # decompose gives (w, x, y, z)
    assert rotation == pytest.approx((quaternion[3],) + quaternion[:3])


# Where an armature object sat after the import, so the conversion cannot lean on identity
ARMATURE_IMPORT_WORLD = _rotation((0.0, 0.0, 1.0), 0.4, (1.0, 2.0, 0.5))


def test_avatar_object_matrix_puts_the_model_where_the_root_does():
    k = convert.model_to_armature(ARMATURE_IMPORT_WORLD)
    root = synthetic_shot.avatar_root(3)
    world = convert.avatar_object_matrix(root, convert.inverse(k))
    for model_point in [(0.0, 0.0, 0.0), (0.3, 1.6, -0.2), (-1.0, 0.5, 0.25)]:
        armature_point = _transform_point(k, model_point)
        expected = convert.point_to_blender(_transform_point(root, model_point))
        _assert_points_close(_transform_point(world, armature_point), expected)


def _synthetic_rig():
    """An armature as an importer could leave the synthetic avatar: each bone at its joint
    with axes of its own, a helper bone between spine and head that no joint names, and a
    bone for the head's end."""
    k = convert.model_to_armature(ARMATURE_IMPORT_WORLD)
    rest_pose = synthetic_shot.avatar_rest_pose()

    def bone_at(joint, axes):
        return convert.matmul(convert.matmul(k, convert.matrix_from_joint_pose(rest_pose[joint])), axes)

    hips = bone_at(0, _rotation((1.0, 0.0, 0.0), 1.2))
    spine = bone_at(1, _rotation((0.0, 1.0, 1.0), -0.6))
    helper = convert.matmul(spine, _rotation((0.0, 0.0, 1.0), 0.5, (0.0, 0.1, 0.0)))
    head = bone_at(2, _rotation((1.0, 1.0, 0.0), 2.0))
    head_end = convert.matmul(head, _rotation((0.0, 1.0, 0.0), 0.0, (0.0, 0.15, 0.0)))
    names = ["hips", "spine", "helper", "head", "head_end"]
    parents = [-1, 0, 1, 2, 3]
    rests = [hips, spine, helper, head, head_end]
    joints = [0, 1, -1, 2, -1]
    return k, names, parents, rests, joints, rest_pose


def _blender_pose(parents, rests, bases):
    """Each bone's posed armature space matrix as Blender computes it from matrix_basis."""
    posed = []
    for index, basis in enumerate(bases):
        parent = parents[index]
        if parent >= 0:
            local = convert.matmul(convert.inverse(rests[parent]), rests[index])
            posed.append(convert.matmul(convert.matmul(posed[parent], local), basis))
        else:
            posed.append(convert.matmul(rests[index], basis))
    return posed


def test_bone_bases_put_every_joint_where_the_record_does():
    k, names, parents, rests, joints, rest_pose = _synthetic_rig()
    rig = convert.prepare_avatar_rig(names, parents, rests, joints, rest_pose, k)

    for _, _, joint_poses, _ in synthetic_shot.avatar_records():
        posed = _blender_pose(parents, rests, convert.avatar_bone_bases(rig, joint_poses))
        for bone, joint in enumerate(joints):
            if joint < 0:
                continue
            rest_joint = convert.matrix_from_joint_pose(rest_pose[joint])
            pose_joint = convert.matrix_from_joint_pose(joint_poses[joint])
            # The head is the joint's translation, and a point fixed to the joint moves with it
            for joint_point in [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.2, -0.05)]:
                rest_armature_point = _transform_point(convert.matmul(k, rest_joint), joint_point)
                bone_point = _transform_point(convert.inverse(rests[bone]), rest_armature_point)
                expected = _transform_point(convert.matmul(k, pose_joint), joint_point)
                _assert_points_close(_transform_point(posed[bone], bone_point), expected)


def test_a_bone_no_joint_names_keeps_its_rest_under_its_parent():
    k, names, parents, rests, joints, rest_pose = _synthetic_rig()
    rig = convert.prepare_avatar_rig(names, parents, rests, joints, rest_pose, k)
    bases = convert.avatar_bone_bases(rig, synthetic_shot.avatar_records()[4][2])
    for bone in (2, 4):
        for row in range(4):
            assert bases[bone][row] == pytest.approx(convert.IDENTITY[row], abs=1.0e-9)


def test_the_rest_pose_keys_every_bone_at_rest():
    k, names, parents, rests, joints, rest_pose = _synthetic_rig()
    rig = convert.prepare_avatar_rig(names, parents, rests, joints, rest_pose, k)
    for basis in convert.avatar_bone_bases(rig, rest_pose):
        for row in range(4):
            assert basis[row] == pytest.approx(convert.IDENTITY[row], abs=1.0e-9)


def test_frame_rate_splits_into_fps_and_base():
    fps, base = convert.blender_frame_rate(29.97)
    assert fps == 30
    assert fps / base == pytest.approx(29.97)


def test_pixel_aspect_is_square_for_matching_focal_lengths():
    assert convert.pixel_aspect_from_intrinsics(1450.0, 1450.0) == (1.0, 1.0)
    x, y = convert.pixel_aspect_from_intrinsics(1000.0, 1020.0)
    assert (x, y) == (pytest.approx(1.02), 1.0)


def test_a_shot_without_a_lens_has_no_depth_of_field(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert (shot.lens.focus_distance, shot.lens.aperture_diameter_mm) == (1.0, 0.0)


def test_loads_the_lens(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_lens=True))
    assert shot.lens.focus_distance == synthetic_shot.LENS["focus_distance"]
    assert shot.lens.aperture_diameter_mm == synthetic_shot.LENS["aperture_diameter_mm"]


def test_a_lens_may_be_closed_and_take_whole_numbers(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_manifest(folder, lambda m: m.update(lens={"focus_distance": 3, "aperture_diameter_mm": 0}))
    lens = shot_module.load_shot(folder).lens
    assert (lens.focus_distance, lens.aperture_diameter_mm) == (3.0, 0.0)


@pytest.mark.parametrize(
    "lens, message",
    [
        ([2.0, 10.0], "malformed lens"),
        ({"aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": 2.0}, "lens has no valid 'aperture_diameter_mm'"),
        ({"focus_distance": 0.0, "aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": -1.0, "aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": "2", "aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": True, "aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": math.inf, "aperture_diameter_mm": 10.0}, "lens has no valid 'focus_distance'"),
        ({"focus_distance": 2.0, "aperture_diameter_mm": -0.5}, "lens has no valid 'aperture_diameter_mm'"),
        ({"focus_distance": 2.0, "aperture_diameter_mm": math.nan}, "lens has no valid 'aperture_diameter_mm'"),
    ],
)
def test_refuses_a_malformed_lens(tmp_path, lens, message):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot")
    _rewrite_manifest(folder, lambda m: m.update(lens=lens))
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(folder)


def test_aperture_fstop_is_the_lens_over_the_pupil():
    assert convert.aperture_fstop(50.0, 25.0) == pytest.approx(2.0)
    assert convert.aperture_fstop(36.0, 12.5) == pytest.approx(2.88)


@pytest.mark.parametrize("fx, image_width", [(1450.1, 1920), (600.0, 640), (3000.0, 1280)])
def test_blender_blurs_by_the_pixels_mikan_does(fx, image_width):
    aperture_mm = 12.5
    focus, depth = 2.2, 0.9
    lens_mm = convert.lens_from_intrinsics(fx, image_width)
    fstop = convert.aperture_fstop(lens_mm, aperture_mm)
    # Blender's thin lens on the sensor, in millimeters, then in pixels across its width
    sensor_blur_mm = lens_mm * (lens_mm / fstop) * abs(1.0 / (focus * 1000.0) - 1.0 / (depth * 1000.0))
    blender_pixels = sensor_blur_mm / convert.SENSOR_WIDTH_MM * image_width
    mikan_pixels = fx * aperture_mm / 1000.0 * abs(1.0 / focus - 1.0 / depth)
    assert blender_pixels == pytest.approx(mikan_pixels)


def test_the_recording_carries_the_lens_on_its_first_shot_only(tmp_path):
    recording = _recording(tmp_path)
    lenses = [shot_module.load_shot(recording / name).lens for name, *_ in synthetic_shot.RECORDING_SHOTS]
    assert lenses[0].aperture_diameter_mm == synthetic_shot.LENS["aperture_diameter_mm"]
    assert lenses[1].aperture_diameter_mm == 0.0


def _recording(tmp_path):
    return synthetic_shot.write_synthetic_recording(tmp_path / "recording")


def _first_shot_folder(recording):
    return recording / synthetic_shot.RECORDING_SHOTS[0][0]


def test_loads_a_version_2_shot_of_a_recording(tmp_path):
    recording = _recording(tmp_path)
    shot = shot_module.load_shot(_first_shot_folder(recording))
    shared = (recording / "shared").resolve()
    assert shot.version == 2
    assert shot.recording_id == synthetic_shot.RECORDING_ID
    assert shot.shot_index == 0
    assert (shot.scene_name, shot.scene_id) == ("SCN_DeskGuest", 2206)
    assert shared in shot.meshes[0].path.parents and shot.meshes[0].path.is_file()
    assert shared in shot.avatars[0].model_path.parents and shot.avatars[0].model_path.is_file()
    assert shot.frame_count == synthetic_shot.FRAME_COUNT
    assert len(shot.audio.stems) == len(synthetic_shot.AUDIO_STEMS)


def test_the_shots_of_a_recording_share_one_mesh(tmp_path):
    recording = _recording(tmp_path)
    paths = [shot_module.load_shot(recording / name).meshes[0].path for name, *_ in synthetic_shot.RECORDING_SHOTS]
    assert paths[0] == paths[1]


def test_a_version_1_shot_keeps_no_recording_keys(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert shot.version == 1
    assert (shot.recording_id, shot.shot_index, shot.scene_name, shot.scene_id) == ("", None, "", None)


def _rewrite_mesh_file(folder, relative):
    _rewrite_manifest(folder, lambda m: m["meshes"][0].update(file=relative))


def test_a_version_2_shot_refuses_a_sibling_other_than_shared(tmp_path):
    recording = _recording(tmp_path)
    folder = _first_shot_folder(recording)
    (recording / "other").mkdir()
    (recording / "other" / "table.glb").write_bytes(b"x")
    _rewrite_mesh_file(folder, "../other/table.glb")
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


def test_a_version_2_shot_refuses_a_shared_folder_further_up(tmp_path):
    recording = _recording(tmp_path)
    folder = _first_shot_folder(recording)
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "table.glb").write_bytes(b"x")
    _rewrite_mesh_file(folder, "../../shared/table.glb")
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


def test_a_version_2_shot_refuses_a_path_out_of_shared(tmp_path):
    recording = _recording(tmp_path)
    folder = _first_shot_folder(recording)
    (recording / "outside.glb").write_bytes(b"x")
    _rewrite_mesh_file(folder, "../shared/../outside.glb")
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


def test_a_version_1_shot_refuses_the_shared_folder(tmp_path):
    recording = _recording(tmp_path)
    folder = _first_shot_folder(recording)
    _rewrite_manifest(folder, lambda m: m.update(version=1))
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)


def test_a_missing_shared_member_is_named_as_shared(tmp_path):
    recording = _recording(tmp_path)
    for mesh in (recording / "shared" / "meshes").iterdir():
        mesh.unlink()
    with pytest.raises(shot_module.ShotError, match="missing from the recording's shared folder"):
        shot_module.load_shot(_first_shot_folder(recording))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(recording=7), "'recording' is not a string"),
        (lambda m: m.update(shot_index=-1), "no valid 'shot_index'"),
        (lambda m: m.update(scene="SCN_DeskGuest"), "malformed scene"),
        (lambda m: m.update(scene={"name": 3}), "scene 'name' is not a string"),
        (lambda m: m.update(scene={"name": "a", "id": [1]}), "scene 'id' is not a number or a string"),
    ],
)
def test_refuses_malformed_recording_keys(tmp_path, change, message):
    folder = _first_shot_folder(_recording(tmp_path))
    _rewrite_manifest(folder, change)
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(folder)


def test_loads_the_synthetic_recording_in_shot_order(tmp_path):
    folder = _recording(tmp_path)
    recording = shot_module.load_recording(folder / "recording.json")
    assert recording.recording_id == synthetic_shot.RECORDING_ID
    assert recording.producer == "synthetic"
    assert recording.warnings == []
    assert [shot.name for shot in recording.shots] == [name for name, *_ in synthetic_shot.RECORDING_SHOTS]
    assert [shot.shot_index for shot in recording.shots] == [0, 1]
    assert [shot.scene for shot in recording.shots] == ["SCN_DeskGuest", "SCN_Wide"]
    assert [shot.frame_count for shot in recording.shots] == [count for _, _, _, count, _ in synthetic_shot.RECORDING_SHOTS]
    assert recording.shots[0].folder == (folder / "shot_01_SCN_DeskGuest").resolve()
    assert recording.shots[0].frame_rate == pytest.approx(1.0e6 / synthetic_shot.FRAME_PERIOD_US)


def _rewrite_recording(folder, change):
    path = folder / "recording.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_a_missing_shot_folder_is_skipped_with_a_warning(tmp_path):
    folder = _recording(tmp_path)
    _rewrite_recording(folder, lambda m: m["shots"].append(dict(m["shots"][0], folder="shot_03_SCN_Gone", shot_index=2)))
    recording = shot_module.load_recording(folder)
    assert [shot.shot_index for shot in recording.shots] == [0, 1]
    assert len(recording.warnings) == 1 and "shot_03_SCN_Gone" in recording.warnings[0]


def test_refuses_a_shot_folder_without_a_shot_json(tmp_path):
    folder = _recording(tmp_path)
    (folder / "shot_02_SCN_Wide" / "shot.json").unlink()
    with pytest.raises(shot_module.ShotError, match="holds no shot.json"):
        shot_module.load_recording(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(format="mikan-shot"), "not a mikan-recording file"),
        (lambda m: m.update(version=2), "Update the add-on"),
        (lambda m: m.pop("shots"), "no 'shots'"),
        (lambda m: m.update(shots={}), "'shots' is not a list"),
        (lambda m: m["shots"].append("shot_03"), "shot 2 is malformed"),
        (lambda m: m["shots"][0].pop("shot_index"), "no valid 'shot_index'"),
        (lambda m: m["shots"][0].update(folder=""), "no valid 'folder'"),
        (lambda m: m["shots"][0].update(folder="../elsewhere"), "not a folder of the recording's own"),
        (lambda m: m["shots"][0].update(folder="shot_02_SCN_Wide/audio"), "not a folder of the recording's own"),
        (lambda m: m["shots"][0].update(frame_rate="30"), "no valid 'frame_rate'"),
        (lambda m: m["shots"].append(dict(m["shots"][0])), "more than once"),
        (lambda m: m.update(recording_id=5), "'recording_id' is not a string"),
    ],
)
def test_refuses_a_malformed_recording(tmp_path, change, message):
    folder = _recording(tmp_path)
    _rewrite_recording(folder, change)
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_recording(folder)


def _shapes_shot(tmp_path, change=None):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_shapes=True)
    if change is not None:
        _rewrite_manifest(folder, change)
    return shot_module.load_shot(folder)


def test_loads_the_synthetic_textures_and_shapes(tmp_path):
    shot = _shapes_shot(tmp_path)
    assert [texture.name for texture in shot.textures] == [name for name, _ in synthetic_shot.TEXTURES]
    texture = shot.textures[0]
    assert texture.path == (shot.folder / "textures" / "SRC_Browser.mp4").resolve()
    assert (texture.width, texture.height, texture.frame_count) == (
        synthetic_shot.TEXTURE_WIDTH,
        synthetic_shot.TEXTURE_HEIGHT,
        synthetic_shot.FRAME_COUNT,
    )

    # The sphere is skipped, and the rest keep their order
    built = [entry for entry in synthetic_shot.SHAPES if entry[1] == "quad"]
    assert [shape.name for shape in shot.shapes] == [name for name, *_ in built]
    first = shot.shapes[0]
    assert (first.kind, first.width, first.height, first.double_sided) == ("quad", 0.32, 0.18, True)
    assert first.local_to_world == synthetic_shot.shape_local_to_world(0)
    assert (first.material, first.sampler, first.texture) == ("shapePT", "rgbaTexture", "SRC_Browser")
    assert shot.shapes[1].double_sided is False


def test_a_texture_movie_whose_file_is_missing_still_loads(tmp_path):
    shot = _shapes_shot(tmp_path)
    assert not shot.textures[1].path.exists()
    assert shot.shapes[2].texture == "SRC_Missing"


def test_a_shape_without_a_texture_has_no_picture(tmp_path):
    shot = _shapes_shot(tmp_path)
    blank = next(shape for shape in shot.shapes if shape.name == "SHP_Blank")
    assert (blank.texture, blank.material, blank.sampler) == (None, "", "")


def test_a_shape_naming_an_unlisted_texture_keeps_no_picture_with_a_warning(tmp_path):
    shot = _shapes_shot(tmp_path)
    unlisted = next(shape for shape in shot.shapes if shape.name == "SHP_Unlisted")
    assert unlisted.texture is None
    assert any("'SHP_Unlisted'" in w and "'SRC_Unlisted'" in w for w in shot.warnings)


def test_a_shape_of_an_unknown_kind_is_skipped_with_a_warning(tmp_path):
    shot = _shapes_shot(tmp_path)
    assert all(shape.name != "SHP_Ball" for shape in shot.shapes)
    assert any("'SHP_Ball' is skipped" in w and "'sphere'" in w for w in shot.warnings)


def test_shapes_and_textures_are_optional(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert shot.textures == [] and shot.shapes == [] and shot.warnings == []


def test_shapes_without_textures_have_no_picture(tmp_path):
    shot = _shapes_shot(tmp_path, lambda m: m.pop("textures"))
    assert shot.textures == []
    assert all(shape.texture is None for shape in shot.shapes)
    assert sum("which the shot does not list" in w for w in shot.warnings) == 4


def test_a_version_2_shot_of_a_recording_reads_its_shapes(tmp_path):
    folder = synthetic_shot.write_synthetic_recording(tmp_path / "recording", with_shapes=True)
    shot = shot_module.load_shot(_first_shot_folder(folder))
    assert shot.version == 2
    assert len(shot.shapes) == 5 and shot.textures[0].path.parent == (shot.folder / "textures").resolve()


def test_refuses_a_texture_outside_the_folder(tmp_path):
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        _shapes_shot(tmp_path, lambda m: m["textures"][0].update(file="../outside.mp4"))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(textures={}), "'textures' is not a list"),
        (lambda m: m["textures"].append("x"), "texture 2 is malformed"),
        (lambda m: m["textures"][0].pop("name"), "texture 0 has no valid 'name'"),
        (lambda m: m["textures"][1].update(name="SRC_Browser"), "'SRC_Browser' more than once"),
        (lambda m: m["textures"][0].update(file=""), "empty member"),
        (lambda m: m["textures"][0].update(width=0), "texture 0 has no valid 'width'"),
        (lambda m: m["textures"][0].update(frame_count=-1), "texture 0 has no valid 'frame_count'"),
        (lambda m: m.update(shapes={}), "'shapes' is not a list"),
        (lambda m: m["shapes"].append(3), "shape 6 is malformed"),
        (lambda m: m["shapes"][0].update(name=""), "shape 0 has no valid 'name'"),
        (lambda m: m["shapes"][0].update(width=-0.1), "shape 0 has no valid 'width'"),
        (lambda m: m["shapes"][0].update(height="0.1"), "shape 0 has no valid 'height'"),
        (lambda m: m["shapes"][0].update(double_sided="yes"), "'double_sided' is not true or false"),
        (lambda m: m["shapes"][0].pop("transform"), "no 'transform'"),
        (lambda m: m["shapes"][0].update(transform=[1.0] * 12), "16 numbers"),
        (lambda m: m["shapes"][0].update(texture=4), "'texture' is not a string"),
    ],
)
def test_refuses_malformed_shapes_and_textures(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        _shapes_shot(tmp_path, change)


def test_shape_matrix_puts_a_local_corner_at_the_converted_world_point():
    transform = synthetic_shot.shape_local_to_world(1)
    matrix = convert.shape_matrix_to_blender(transform)
    for corner, _ in convert.quad_corners(0.4, 0.3):
        expected = convert.point_to_blender(_transform_point(transform, corner))
        _assert_points_close(_transform_point(matrix, corner), expected)


def test_quad_corners_put_the_picture_top_at_plus_y_and_its_left_at_minus_x():
    for (x, y, z), (u, v) in convert.quad_corners(0.4, 0.3):
        assert z == 0.0 and abs(x) == pytest.approx(0.2) and abs(y) == pytest.approx(0.15)
        assert u == (1.0 if x > 0.0 else 0.0)
        assert v == (1.0 if y > 0.0 else 0.0)


def _surfaces_shot(tmp_path, change=None):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_shapes=True, with_surfaces=True)
    if change is not None:
        _rewrite_manifest(folder, change)
    return shot_module.load_shot(folder)


# Where the surfaces and their textures start in a shot that has the quads too
FIRST_SURFACE = len(synthetic_shot.SHAPES)
FIRST_SURFACE_TEXTURE = len(synthetic_shot.TEXTURES)


def test_a_texture_without_a_layout_is_opaque_and_one_may_be_colour_and_alpha(tmp_path):
    shot = _surfaces_shot(tmp_path)
    layouts = {texture.name: texture.layout for texture in shot.textures}
    assert layouts == {"SRC_Browser": "", "SRC_Missing": "", "SRC_Character": "color_alpha", "SRC_Hologram": "depth_alpha"}
    character = next(texture for texture in shot.textures if texture.name == "SRC_Character")
    # The size is the picture's, not the movie's
    assert (character.width, character.height) == (synthetic_shot.TEXTURE_WIDTH, synthetic_shot.TEXTURE_HEIGHT)


def test_loads_the_synthetic_surfaces(tmp_path):
    shot = _surfaces_shot(tmp_path)
    # The quads are read as before
    assert [shape.name for shape in shot.shapes] == [name for name, kind, *_ in synthetic_shot.SHAPES if kind == "quad"]
    assert [surface.name for surface in shot.surfaces] == [
        "SHP_Character",
        "SHP_Poster",
        "SHP_Ghost",
        "SHP_Mannequin",
        "SHP_Hologram",
        "SHP_Phantom",
    ]
    first = shot.surfaces[0]
    assert first.mesh_path == (shot.folder / "meshes" / "character.glb").resolve() and first.mesh_path.is_file()
    assert first.local_to_world == synthetic_shot.surface_local_to_world(0)
    assert (first.alpha_cutoff, first.casts_shadow, first.double_sided) == (0.25, True, True)
    assert (first.material, first.sampler, first.texture) == ("surfaceCutout", "rgbaTexture", "SRC_Character")
    assert shot.surfaces[1].casts_shadow is False and shot.surfaces[2].double_sided is False
    blank = shot.surfaces[3]
    assert (blank.texture, blank.material, blank.sampler) == (None, "", "")


def test_a_surface_takes_the_defaults_for_what_it_leaves_out(tmp_path):
    def change(manifest):
        for key in ("alpha_cutoff", "casts_shadow", "double_sided"):
            manifest["shapes"][FIRST_SURFACE].pop(key)

    first = _surfaces_shot(tmp_path, change).surfaces[0]
    # Both faces, as the live surface draws
    assert (first.alpha_cutoff, first.casts_shadow, first.double_sided) == (0.5, True, True)


def test_a_quad_that_leaves_out_double_sided_is_single_sided(tmp_path):
    shot = _surfaces_shot(tmp_path, lambda m: m["shapes"][0].pop("double_sided"))
    assert shot.shapes[0].double_sided is False


def test_a_surface_may_cut_nothing_or_all_but_full_alpha(tmp_path):
    for index, cutoff in enumerate((0, 1.0)):
        shot = _surfaces_shot(tmp_path / str(index), lambda m: m["shapes"][FIRST_SURFACE].update(alpha_cutoff=cutoff))
        assert shot.surfaces[0].alpha_cutoff == cutoff


def test_a_shape_whose_texture_has_an_unknown_layout_keeps_no_picture_with_a_warning(tmp_path):
    shot = _surfaces_shot(tmp_path)
    hologram = next(surface for surface in shot.surfaces if surface.name == "SHP_Hologram")
    assert hologram.texture is None
    assert any("'SHP_Hologram'" in w and "'SRC_Hologram'" in w and "'depth_alpha'" in w for w in shot.warnings)
    assert not any("'SHP_Hologram' is skipped" in w for w in shot.warnings)

    # A quad that shows such a texture keeps no picture either
    shot = _surfaces_shot(tmp_path / "quad", lambda m: m["shapes"][0].update(texture="SRC_Hologram"))
    assert shot.shapes[0].name == "SHP_TierList" and shot.shapes[0].texture is None
    assert any("'SHP_TierList'" in w and "'depth_alpha'" in w and "no picture" in w for w in shot.warnings)


def test_the_synthetic_surface_with_no_mesh_file_still_loads(tmp_path):
    shot = _surfaces_shot(tmp_path)
    phantom = next(surface for surface in shot.surfaces if surface.name == synthetic_shot.SURFACE_WITHOUT_MESH_FILE)
    assert not phantom.mesh_path.is_file()


def test_a_shape_of_an_unknown_kind_beside_the_surfaces_is_skipped_with_a_warning(tmp_path):
    shot = _surfaces_shot(tmp_path)
    assert all(shape.name != "SHP_Cloud" for shape in shot.shapes + shot.surfaces)
    assert any("'SHP_Cloud' is skipped" in w and "'volume'" in w for w in shot.warnings)


def test_a_surface_naming_an_unlisted_texture_keeps_no_picture_with_a_warning(tmp_path):
    shot = _surfaces_shot(tmp_path, lambda m: m["shapes"][FIRST_SURFACE].update(texture="SRC_Unlisted"))
    assert shot.surfaces[0].texture is None
    assert any("'SHP_Character'" in w and "which the shot does not list" in w for w in shot.warnings)


def test_a_surface_without_a_mesh_is_skipped_with_a_warning(tmp_path):
    shot = _surfaces_shot(tmp_path, lambda m: m["shapes"][FIRST_SURFACE].pop("mesh"))
    assert [surface.name for surface in shot.surfaces][:3] == ["SHP_Poster", "SHP_Ghost", "SHP_Mannequin"]
    assert any("'SHP_Character' is skipped" in w and "no mesh" in w for w in shot.warnings)


def test_a_surface_whose_mesh_is_missing_still_loads(tmp_path):
    shot = _surfaces_shot(tmp_path, lambda m: m["shapes"][FIRST_SURFACE].update(mesh="meshes/absent.glb"))
    assert shot.surfaces[0].mesh_path == (shot.folder / "meshes" / "absent.glb").resolve()


def test_a_version_2_shot_of_a_recording_shares_its_surface_mesh(tmp_path):
    folder = synthetic_shot.write_synthetic_recording(tmp_path / "recording", with_shapes=True, with_surfaces=True)
    recording = shot_module.load_recording(folder)
    meshes = [shot_module.load_shot(entry.folder).surfaces[0].mesh_path for entry in recording.shots]
    assert meshes[0] == meshes[1] and meshes[0].parent == (folder / "shared" / "meshes").resolve()
    assert meshes[0].is_file()


def test_a_version_1_shot_refuses_a_surface_mesh_in_the_shared_folder(tmp_path):
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        _surfaces_shot(tmp_path, lambda m: m["shapes"][FIRST_SURFACE].update(mesh="../shared/meshes/character.glb"))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m["textures"][FIRST_SURFACE_TEXTURE].update(layout=3), "texture 2 has no valid 'layout'"),
        (lambda m: m["textures"][FIRST_SURFACE_TEXTURE].update(layout=""), "texture 2 has no valid 'layout'"),
        (lambda m: m["textures"][FIRST_SURFACE_TEXTURE].update(layout=None), "texture 2 has no valid 'layout'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(mesh=7), "empty member"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(mesh="../../outside.glb"), "outside the shot folder"),
        (lambda m: m["shapes"][FIRST_SURFACE].pop("transform"), "no 'transform'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(transform=[1.0] * 15), "16 numbers"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(alpha_cutoff=-0.1), "shape 6 has no valid 'alpha_cutoff'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(alpha_cutoff=1.5), "shape 6 has no valid 'alpha_cutoff'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(alpha_cutoff="0.5"), "shape 6 has no valid 'alpha_cutoff'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(alpha_cutoff=True), "shape 6 has no valid 'alpha_cutoff'"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(casts_shadow=1), "'casts_shadow' is not true or false"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(double_sided="no"), "'double_sided' is not true or false"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(texture=4), "'texture' is not a string"),
        (lambda m: m["shapes"][FIRST_SURFACE].update(name=""), "shape 6 has no valid 'name'"),
    ],
)
def test_refuses_malformed_surfaces_and_layouts(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        _surfaces_shot(tmp_path, change)


def test_the_surface_strip_is_bent_and_shows_a_crop_of_the_picture():
    vertices = synthetic_shot.surface_vertices()
    assert len({position[2] for position, _ in vertices}) > 2
    assert min(u for _, (u, _) in vertices) > 0.0 and max(u for _, (u, _) in vertices) < 1.0
    # The picture's top row is at the strip's top, and its left at local -X
    top = max(vertices, key=lambda vertex: vertex[0][1])
    left = min(vertices, key=lambda vertex: vertex[0][0])
    assert top[1][1] == 0.0 and left[1][0] == min(u for _, (u, _) in vertices)
    for position, (u, v) in vertices:
        _assert_points_close(synthetic_shot.surface_point(u, v), position)


def test_the_surface_mesh_matrix_puts_an_imported_vertex_at_the_converted_world_point():
    # The glTF importer moves a vertex into Blender's axes, and the mesh matrix places that
    transform = synthetic_shot.surface_local_to_world(0)
    matrix = convert.mesh_matrix_to_blender(transform)
    for position, _ in synthetic_shot.surface_vertices():
        expected = convert.point_to_blender(_transform_point(transform, position))
        _assert_points_close(_transform_point(matrix, convert.point_to_blender(position)), expected)


def test_srgb_to_linear_at_its_ends_and_its_middle():
    assert convert.srgb_to_linear(0.0) == 0.0
    assert convert.srgb_to_linear(1.0) == pytest.approx(1.0)
    assert convert.srgb_to_linear(0.5) == pytest.approx(0.21404, abs=1.0e-5)
    assert convert.srgb_to_linear(0.04) == pytest.approx(0.04 / 12.92)


def test_picture_u_range_stops_at_the_first_and_last_pixel_centres():
    low, high = convert.picture_u_range(64)
    assert (low, high) == (pytest.approx(0.5 / 64), pytest.approx(63.5 / 64))
    # Halved into a movie of twice the width, both ends are pixel centres of their own half
    assert low * 0.5 * 128 == pytest.approx(0.5) and (0.5 + high * 0.5) * 128 == pytest.approx(127.5)
    assert high * 0.5 * 128 == pytest.approx(63.5) and (0.5 + low * 0.5) * 128 == pytest.approx(64.5)


def _lights_shot(tmp_path, change=None):
    """A synthetic shot with lights. change, when given, edits lights.json before the load."""
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_lights=True)
    if change is not None:
        path = folder / "lights.json"
        table = json.loads(path.read_text(encoding="utf-8"))
        change(table)
        path.write_text(json.dumps(table), encoding="utf-8")
    return shot_module.load_shot(folder)


def test_loads_the_synthetic_lights(tmp_path):
    shot = _lights_shot(tmp_path)
    # The grid is skipped, and the spots keep their order
    assert [light.name for light in shot.lights] == ["LIGHT_gen_0", "LIGHT_gen_1"]
    first = shot.lights[0]
    assert first.kind == "spot"
    assert first.local_to_world == synthetic_shot.light_local_to_world(0)
    assert (first.cone_angle_degrees, first.cone_range_meters) == (90.0, 0.3)
    assert (first.max_wattage, first.lumens_per_watt) == (0.3, 83.0)
    assert first.keys == [(0, 255, 180, 120), (2, 0, 0, 0), (3, 64, 128, 32)]
    assert shot.lights[1].keys == [(0, 0, 0, 0)]


def test_a_light_of_an_unknown_kind_is_skipped_with_a_warning(tmp_path):
    shot = _lights_shot(tmp_path)
    assert all(light.name != "LIGHT_grid_0" for light in shot.lights)
    assert any("'LIGHT_grid_0' is skipped" in w and "'grid'" in w for w in shot.warnings)


def test_lights_are_optional(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert shot.lights == [] and shot.warnings == []


def test_a_lights_file_with_no_lights_loads(tmp_path):
    assert _lights_shot(tmp_path, lambda t: t.update(lights=[])).lights == []


def test_a_version_2_shot_of_a_recording_reads_its_lights(tmp_path):
    folder = synthetic_shot.write_synthetic_recording(tmp_path / "recording", with_lights=True)
    shot = shot_module.load_shot(_first_shot_folder(folder))
    assert shot.version == 2 and len(shot.lights) == 2


def test_refuses_lights_outside_the_folder_or_missing(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_lights=True)
    _rewrite_manifest(folder, lambda m: m.update(lights="../lights.json"))
    with pytest.raises(shot_module.ShotError, match="outside the shot folder"):
        shot_module.load_shot(folder)
    _rewrite_manifest(folder, lambda m: m.update(lights="absent.json"))
    with pytest.raises(shot_module.ShotError, match="'absent.json' is missing"):
        shot_module.load_shot(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.update(format="mikan-shot-lighting"), "not a mikan-shot-lights file"),
        (lambda t: t.update(version=2), "reads up to version 1"),
        (lambda t: t.pop("frame_count"), "no valid 'frame_count'"),
        (lambda t: t.pop("lights"), "no 'lights'"),
        (lambda t: t.update(lights={}), "'lights' is not a list"),
        (lambda t: t["lights"].append(7), "light 3 is malformed"),
        (lambda t: t["lights"][0].update(name=""), "light 0 has no valid 'name'"),
        (lambda t: t["lights"][0].pop("transform"), "no 'transform'"),
        (lambda t: t["lights"][0].update(transform=[0.0] * 9), "16 numbers"),
        (lambda t: t["lights"][0].update(cone_angle_degrees=-1.0), "light 0 has no valid 'cone_angle_degrees'"),
        (lambda t: t["lights"][0].pop("cone_angle_degrees"), "light 0 has no valid 'cone_angle_degrees'"),
        (lambda t: t["lights"][0].update(cone_range_meters="far"), "light 0 has no valid 'cone_range_meters'"),
        (lambda t: t["lights"][0].update(cone_range_meters=-0.5), "light 0 has no valid 'cone_range_meters'"),
        (lambda t: t["lights"][0].update(max_wattage=-1.0), "light 0 has no valid 'max_wattage'"),
        (lambda t: t["lights"][0].pop("lumens_per_watt"), "light 0 has no valid 'lumens_per_watt'"),
        (lambda t: t["lights"][0].pop("keys"), "light 0 has no 'keys'"),
        (lambda t: t["lights"][0].update(keys=[]), "light 0 has no 'keys'"),
        (lambda t: t["lights"][0].update(keys=[[0, 255, 180]]), r"not a \[frame, red, green, blue\] key"),
        (lambda t: t["lights"][0].update(keys=[[0, 256, 0, 0]]), r"not a \[frame, red, green, blue\] key"),
        (lambda t: t["lights"][0].update(keys=[[0, 1.5, 0, 0]]), r"not a \[frame, red, green, blue\] key"),
        (lambda t: t["lights"][0].update(keys=[[-1, 0, 0, 0]]), r"not a \[frame, red, green, blue\] key"),
        (lambda t: t["lights"][0].update(keys=[[0, 1, 1, 1], [3, 0, 0, 0], [3, 9, 9, 9]]), "keys out of order"),
        (lambda t: t["lights"][0].update(keys=[[1, 255, 255, 255]]), "first key on frame 1, not on frame 0"),
    ],
)
def test_refuses_malformed_lights(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        _lights_shot(tmp_path, change)


def test_a_zero_wattage_light_loads(tmp_path):
    shot = _lights_shot(tmp_path, lambda t: t["lights"][0].update(max_wattage=0))
    assert shot.lights[0].max_wattage == 0.0


def test_a_light_with_no_cone_angle_or_range_loads(tmp_path):
    shot = _lights_shot(tmp_path, lambda t: t["lights"][0].update(cone_angle_degrees=0, cone_range_meters=0.0))
    assert (shot.lights[0].cone_angle_degrees, shot.lights[0].cone_range_meters) == (0.0, 0.0)
    # Blender's narrowest cone stands in for no angle, and the power is that cone's
    assert convert.spot_size_from_cone_angle(0.0) == pytest.approx(math.radians(1.0))
    assert convert.light_color_and_watts(255, 255, 255, 0.3, 83.0, 0.0) == convert.light_color_and_watts(
        255, 255, 255, 0.3, 83.0, 1.0
    )


@pytest.fixture
def unscaled_lights(monkeypatch):
    """The lights' powers as the formula gives them, without the fitted tuning constant."""
    monkeypatch.setattr(convert, "LIGHT_STRENGTH_SCALE", 1.0)


def test_light_colour_is_the_bytes_over_the_largest_and_power_follows_the_lumens(unscaled_lights):
    # A cone of 180 degrees is half the sphere, so the point light it is cut from has twice the lumens
    color, watts = convert.light_color_and_watts(255, 180, 120, 0.3, 83.0, 180.0)
    assert color == pytest.approx((1.0, 180 / 255, 120 / 255))
    # 0.3 W at 83 lm/W is 24.9 lm at full output
    assert watts == pytest.approx(24.9 / 683.0 * 2.0)

    color, watts = convert.light_color_and_watts(64, 128, 32, 0.3, 83.0, 180.0)
    assert color == pytest.approx((0.5, 1.0, 0.25))
    assert watts == pytest.approx(24.9 * (128 / 255) / 683.0 * 2.0)


def test_light_power_puts_the_lumens_inside_the_cone(unscaled_lights):
    # The cone's share of the sphere times the point light's lumens is the fixture's lumens
    for cone_angle in (10.0, 90.0, 120.0):
        _, watts = convert.light_color_and_watts(255, 255, 255, 0.3, 83.0, cone_angle)
        share = (1.0 - math.cos(math.radians(cone_angle) / 2.0)) / 2.0
        assert watts * 683.0 * share == pytest.approx(24.9)
    # The example light: 24.9 lm in a cone of 90 degrees
    _, watts = convert.light_color_and_watts(255, 180, 120, 0.3, 83.0, 90.0)
    assert watts == pytest.approx(0.24894, abs=1.0e-5)


def test_light_power_takes_the_cone_angle_blender_takes(unscaled_lights):
    _, wide = convert.light_color_and_watts(255, 255, 255, 1.0, 683.0, 270.0)
    assert wide == pytest.approx(2.0)
    _, narrow = convert.light_color_and_watts(255, 255, 255, 1.0, 683.0, 0.1)
    assert narrow == pytest.approx(2.0 / (1.0 - math.cos(math.radians(0.5))))


def test_a_dimmer_key_of_the_same_hue_keeps_its_colour_and_loses_power():
    bright_color, bright_watts = convert.light_color_and_watts(200, 100, 50, 5.0, 90.0, 40.0)
    dim_color, dim_watts = convert.light_color_and_watts(100, 50, 25, 5.0, 90.0, 40.0)
    assert dim_color == pytest.approx(bright_color)
    assert dim_watts == pytest.approx(bright_watts * 0.5)


def test_a_black_key_is_black_with_no_power():
    assert convert.light_color_and_watts(0, 0, 0, 0.3, 83.0, 90.0) == ((0.0, 0.0, 0.0), 0.0)


def test_light_power_scales_with_the_tuning_constant(monkeypatch, unscaled_lights):
    _, watts = convert.light_color_and_watts(255, 255, 255, 1.0, 683.0, 180.0)
    assert watts == pytest.approx(2.0)
    monkeypatch.setattr(convert, "LIGHT_STRENGTH_SCALE", 2.5)
    _, scaled = convert.light_color_and_watts(255, 255, 255, 1.0, 683.0, 180.0)
    assert scaled == pytest.approx(5.0)


def test_light_keys_go_to_the_frames_the_camera_is_keyed_on(tmp_path):
    shot = _lights_shot(tmp_path)
    rate = 1.0e6 / synthetic_shot.FRAME_PERIOD_US
    light = shot.lights[0]
    # An even take: plate frame N is on frame N + 1
    assert shot_module.light_keys_by_frame(shot, light, rate) == ([(1, 255, 180, 120), (3, 0, 0, 0), (4, 64, 128, 32)], 0)

    # The plate holds its second frame for two frames more, so every later plate frame, the
    # camera's records and the light's keys with them, shows two frames later
    for frame in shot.frames[2:]:
        frame.time_us += 2 * synthetic_shot.FRAME_PERIOD_US
    numbers = shot_module.frame_numbers(shot, rate)
    assert numbers == [1, 2, 5, 6, 7]
    keys, past_the_end = shot_module.light_keys_by_frame(shot, light, rate)
    assert keys == [(numbers[0], 255, 180, 120), (numbers[2], 0, 0, 0), (numbers[3], 64, 128, 32)]
    assert past_the_end == 0


def test_light_keys_past_the_last_frame_go_to_it_and_are_counted(tmp_path):
    shot = _lights_shot(tmp_path)
    rate = 1.0e6 / synthetic_shot.FRAME_PERIOD_US
    light = shot.lights[0]
    last = shot_module.frame_numbers(shot, rate)[-1]
    light.keys = [(0, 1, 2, 3), (4, 9, 9, 9), (7, 10, 20, 30), (12, 40, 50, 60)]
    # The key on the last frame gives way to the later ones put there, and the latest stays
    assert shot_module.light_keys_by_frame(shot, light, rate) == ([(1, 1, 2, 3), (last, 40, 50, 60)], 2)


def test_light_matrix_sends_local_minus_z_along_the_converted_direction():
    transform = synthetic_shot.light_local_to_world(0)
    matrix = convert.light_matrix_to_blender(transform)
    origin = _transform_point(matrix, (0.0, 0.0, 0.0))
    ahead = _transform_point(matrix, (0.0, 0.0, -1.0))
    _assert_points_close(origin, convert.point_to_blender(_transform_point(transform, (0.0, 0.0, 0.0))))
    mikan_direction = tuple(-transform[row][2] for row in range(3))
    _assert_points_close(
        tuple(a - o for a, o in zip(ahead, origin)), convert.direction_to_blender(mikan_direction)
    )


def test_spot_size_is_the_full_cone_angle_within_what_blender_takes():
    assert convert.spot_size_from_cone_angle(90.0) == pytest.approx(math.pi / 2.0)
    assert convert.spot_size_from_cone_angle(0.2) == pytest.approx(math.radians(1.0))
    assert convert.spot_size_from_cone_angle(270.0) == pytest.approx(math.pi)


@pytest.mark.parametrize("cone_angle", [10.0, 90.0, 180.0])
def test_spot_blend_ends_full_strength_on_the_inner_cone(cone_angle):
    size = math.radians(cone_angle)
    blend = convert.spot_blend_for_inner_cone(size)
    assert 0.0 < blend < 1.0
    # Blender's fade reaches full strength where the cosine off the axis is this
    cos_half = math.cos(size / 2.0)
    full_from = cos_half + (1.0 - cos_half) * blend
    assert math.degrees(math.acos(full_from)) == pytest.approx(cone_angle / 2.0 * convert.SPOT_INNER_CONE)


def test_toon_ramp_of_the_measured_model_maps_to_its_size_and_smooth():
    # Shift -0.2 and toony 0.9: whole while N.L >= 0.3, the shade colour from N.L <= 0.1
    size, smooth = convert.toon_size_and_smooth(-0.2, 0.9)
    assert size == pytest.approx(math.degrees(math.acos(0.3)) / 90.0)
    assert size + smooth == pytest.approx(math.degrees(math.acos(0.1)) / 90.0)
    assert size == pytest.approx(0.806, abs=5.0e-4)
    assert smooth == pytest.approx(0.1305, abs=5.0e-4)
    assert convert.toon_band_factor(size, smooth) == pytest.approx(0.9)


def test_toon_ramp_at_toony_1_is_a_hard_step():
    # Both thresholds are N.L = -shift, so nothing fades
    size, smooth = convert.toon_size_and_smooth(-0.5, 1.0)
    assert size == pytest.approx(60.0 / 90.0)
    assert smooth == pytest.approx(0.0, abs=1.0e-12)
    assert convert.toon_size_and_smooth(0.0, 1.0) == pytest.approx((1.0, 0.0))


def test_toon_ramp_stops_at_the_normal_and_at_the_horizon():
    # Whole only past N.L = 1.5, which no light reaches: no whole cone, a fade from the normal
    size, smooth = convert.toon_size_and_smooth(-1.0, 0.5)
    assert size == 0.0
    assert smooth == pytest.approx(math.degrees(math.acos(0.5)) / 90.0)
    # Whole from N.L = -0.5, behind the surface, where Cycles lights nothing
    assert convert.toon_size_and_smooth(1.0, 0.5) == (1.0, 0.0)
    # The fade ends behind the surface, so it is cut at the horizon
    size, smooth = convert.toon_size_and_smooth(0.0, 0.5)
    assert size == pytest.approx(60.0 / 90.0)
    assert size + smooth == pytest.approx(1.0)
    # Thresholds past 1 and -1 are held there
    assert convert.toon_size_and_smooth(-5.0, 1.0) == (0.0, 0.0)
    assert convert.toon_size_and_smooth(5.0, 1.0) == (1.0, 0.0)


def _toon_lobe_response(size, smooth):
    """A diffuse Toon BSDF's radiance inside its cone, per unit of colour and of E / pi, as measured."""
    return 0.5 / (1.0 - math.cos(min(size + smooth, 1.0) * math.pi / 2.0))


@pytest.mark.parametrize("shift, toony", [(-0.2, 0.9), (-0.5, 1.0), (0.0, 0.5), (0.3, 0.7)])
def test_toon_lobes_add_up_to_the_base_colour_inside_the_band(shift, toony):
    base = (0.8, 0.6, 0.3)
    shade = (0.6, 0.3, 0.3)
    size, smooth = convert.toon_size_and_smooth(shift, toony)
    factor = convert.toon_band_factor(size, smooth)
    for base_channel, shade_channel in zip(base, shade):
        band_channel = max(base_channel - shade_channel, 0.0) * factor
        lit = shade_channel * _toon_lobe_response(1.0, 0.0) + band_channel * _toon_lobe_response(size, smooth)
        # What a size 1 lobe of the base colour returns
        assert lit == pytest.approx(base_channel * _toon_lobe_response(1.0, 0.0))


def test_toon_band_factor_is_1_for_a_lobe_as_wide_as_the_hemisphere():
    assert convert.toon_band_factor(1.0, 0.0) == pytest.approx(1.0)
    assert convert.toon_band_factor(0.9, 0.5) == pytest.approx(1.0)
    assert convert.toon_band_factor(0.5, 0.0) == pytest.approx(1.0 - math.cos(math.pi / 4.0))


def _content_shot(tmp_path, change=None, change_lights=None):
    """A synthetic shot with the quads, the surfaces, the lights and the scene content.
    change edits shot.json and change_lights edits lights.json before the load."""
    folder = synthetic_shot.write_synthetic_shot(
        tmp_path / "shot", with_shapes=True, with_surfaces=True, with_lights=True, with_content=True
    )
    if change is not None:
        _rewrite_manifest(folder, change)
    if change_lights is not None:
        path = folder / "lights.json"
        table = json.loads(path.read_text(encoding="utf-8"))
        change_lights(table)
        path.write_text(json.dumps(table), encoding="utf-8")
    return shot_module.load_shot(folder)


# Where the content's shapes and grids start in their blocks
FIRST_BOX = len(synthetic_shot.SHAPES) + len(synthetic_shot.SURFACES)
FIRST_MODEL = FIRST_BOX + len(synthetic_shot.BOXES)
FIRST_GRID = len(synthetic_shot.LIGHTS)


def test_content_leaves_the_quads_the_surfaces_and_the_spots_as_they_were(tmp_path):
    shot = _content_shot(tmp_path)
    plain = _surfaces_shot(tmp_path / "plain")
    assert [shape.name for shape in shot.shapes] == [shape.name for shape in plain.shapes]
    assert [surface.name for surface in shot.surfaces] == [surface.name for surface in plain.surfaces]
    assert [light.name for light in shot.lights] == ["LIGHT_gen_0", "LIGHT_gen_1"]


def test_loads_the_synthetic_boxes(tmp_path):
    shot = _content_shot(tmp_path)
    assert [box.name for box in shot.boxes] == [name for name, *_ in synthetic_shot.BOXES]
    first = shot.boxes[0]
    assert (first.size_x, first.size_y, first.size_z) == (0.2, 0.3, 0.4)
    assert first.local_to_world == synthetic_shot.content_local_to_world(0)
    assert (first.casts_shadow, first.material, first.sampler, first.texture) == (
        True,
        "shapePT",
        "rgbaTexture",
        "SRC_Browser",
    )
    assert shot.boxes[1].casts_shadow is False
    assert (shot.boxes[2].texture, shot.boxes[2].material) == (None, "")


def test_loads_the_synthetic_model_shapes(tmp_path):
    shot = _content_shot(tmp_path)
    # The model with no mesh is skipped, and the one whose file is missing still loads
    assert [model.name for model in shot.models] == ["SHP_Statue", "SHP_Billboard", "SHP_Idol"]
    statue, billboard, idol = shot.models
    assert statue.mesh_path == (shot.folder / "meshes" / "statue.glb").resolve() and statue.mesh_path.is_file()
    assert statue.local_to_world == synthetic_shot.content_local_to_world(len(synthetic_shot.BOXES))
    assert (statue.casts_shadow, statue.texture, statue.material) == (False, None, "")
    assert (billboard.casts_shadow, billboard.texture, billboard.sampler) == (True, "SRC_Browser", "rgbaTexture")
    assert not idol.mesh_path.exists()
    assert any("'SHP_Relic' is skipped" in w and "no mesh" in w for w in shot.warnings)


def test_a_quad_follows_casts_shadow_and_casts_none_without_the_key(tmp_path):
    shot = _content_shot(tmp_path, lambda m: m["shapes"][0].update(casts_shadow=True))
    assert shot.shapes[0].casts_shadow is True and shot.shapes[1].casts_shadow is False


def test_a_box_and_a_model_cast_no_shadow_without_the_key(tmp_path):
    def change(manifest):
        manifest["shapes"][FIRST_BOX].pop("casts_shadow")
        manifest["shapes"][FIRST_MODEL + 1].pop("casts_shadow")

    shot = _content_shot(tmp_path, change)
    assert shot.boxes[0].casts_shadow is False and shot.models[1].casts_shadow is False


def test_loads_the_synthetic_stencils(tmp_path):
    shot = _content_shot(tmp_path)
    assert [stencil.name for stencil in shot.stencils] == ["STN_Window", "STN_Door", "STN_Desk", "STN_Shelf"]
    window, door, desk, shelf = shot.stencils
    assert (window.kind, window.size, window.double_sided, window.cull_mode) == ("quad", (1.2, 0.8), False, "zAxis")
    assert window.local_to_world == synthetic_shot.stencil_local_to_world(0)
    assert (door.double_sided, door.cull_mode) == (True, "none")
    assert (desk.kind, desk.size, desk.cull_mode) == ("box", (0.5, 0.25, 0.3), "xAxis")
    assert shelf.cull_mode == "none"
    assert any("'STN_Pipe' is skipped" in w and "'cylinder'" in w for w in shot.warnings)


def test_a_mesh_carries_its_cull_mode(tmp_path):
    assert _content_shot(tmp_path).meshes[0].cull_mode == synthetic_shot.MESH_CULL_MODE
    plain = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "plain"))
    assert plain.meshes[0].cull_mode == "none"


def test_the_content_is_optional(tmp_path):
    shot = _surfaces_shot(tmp_path)
    assert shot.boxes == [] and shot.models == [] and shot.stencils == [] and shot.pixel_grids == []


def test_an_empty_stencils_block_loads(tmp_path):
    assert _content_shot(tmp_path, lambda m: m.update(stencils=[])).stencils == []


def test_a_version_2_shot_of_a_recording_shares_its_model_mesh(tmp_path):
    folder = synthetic_shot.write_synthetic_recording(
        tmp_path / "recording", with_shapes=True, with_surfaces=True, with_lights=True, with_content=True
    )
    shots = [shot_module.load_shot(entry.folder) for entry in shot_module.load_recording(folder).shots]
    meshes = [shot.models[0].mesh_path for shot in shots]
    assert meshes[0] == meshes[1] and meshes[0].parent == (folder / "shared" / "meshes").resolve()
    assert meshes[0].is_file() and meshes[0] != shots[0].surfaces[0].mesh_path
    # Each shot's grid image has a row per frame of its own
    assert [shot.pixel_grids[0].image_rows for shot in shots] == [shot.frame_count for shot in shots]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m["shapes"][FIRST_BOX].pop("size_y"), f"shape {FIRST_BOX} has no valid 'size_y'"),
        (lambda m: m["shapes"][FIRST_BOX].update(size_z=0), f"shape {FIRST_BOX} has no valid 'size_z'"),
        (lambda m: m["shapes"][FIRST_BOX].update(casts_shadow="no"), "'casts_shadow' is not true or false"),
        (lambda m: m["shapes"][FIRST_BOX].pop("transform"), "no 'transform'"),
        (lambda m: m["shapes"][FIRST_MODEL].update(mesh=""), "empty member"),
        (lambda m: m["shapes"][FIRST_MODEL].update(mesh="../../outside.glb"), "outside the shot folder"),
        (lambda m: m["shapes"][FIRST_MODEL].update(transform=[0.0] * 9), "16 numbers"),
        (lambda m: m.update(stencils={}), "'stencils' is not a list"),
        (lambda m: m["stencils"].append(1), "stencil 5 is malformed"),
        (lambda m: m["stencils"][0].update(name=""), "stencil 0 has no valid 'name'"),
        (lambda m: m["stencils"][0].update(width=0.0), "stencil 0 has no valid 'width'"),
        (lambda m: m["stencils"][2].pop("size_z"), "stencil 2 has no valid 'size_z'"),
        (lambda m: m["stencils"][0].update(double_sided=1), "'double_sided' is not true or false"),
        (lambda m: m["stencils"][0].update(cull_mode=2), "stencil 0 'cull_mode' is not a name"),
        (lambda m: m["stencils"][0].pop("transform"), "no 'transform'"),
        (lambda m: m["meshes"][0].update(cull_mode=[]), "mesh 0 'cull_mode' is not a name"),
    ],
)
def test_refuses_malformed_content(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        _content_shot(tmp_path, change)


def test_loads_the_synthetic_pixel_grids(tmp_path):
    shot = _content_shot(tmp_path)
    assert [grid.name for grid in shot.pixel_grids] == ["GRID_Panel", "GRID_Strip"]
    panel = shot.pixel_grids[0]
    assert (panel.columns, panel.rows) == (4, 3)
    assert panel.pixel_size_mm == (30.0, 20.0, 10.0) and panel.pixel_separation_mm == (40.0, 35.0)
    assert (panel.max_wattage, panel.lumens_per_watt) == (0.3, 83.0)
    assert panel.local_to_world == synthetic_shot.pixel_grid_local_to_world(0)
    assert panel.pixels_path == (shot.folder / "lights" / "GRID_Panel.png").resolve()
    assert panel.image_rows == synthetic_shot.FRAME_COUNT
    assert not any("'GRID_Panel'" in w for w in shot.warnings)


def test_a_pixel_grid_whose_image_is_short_is_built_with_a_warning(tmp_path):
    shot = _content_shot(tmp_path)
    strip = shot.pixel_grids[1]
    assert strip.image_rows == synthetic_shot.FRAME_COUNT - 1
    assert any("'GRID_Strip'" in w and "4 rows" in w and "5 frames" in w for w in shot.warnings)


def test_a_pixel_grid_whose_image_is_missing_or_of_another_width_is_skipped_with_a_warning(tmp_path):
    shot = _content_shot(tmp_path)
    assert any("'GRID_Lost' is skipped" in w and "missing" in w for w in shot.warnings)
    assert any("'GRID_Wrong' is skipped" in w and "3 by 5" in w and "4 wide" in w for w in shot.warnings)


def test_a_pixel_grid_whose_image_is_not_a_png_is_skipped_with_a_warning(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_lights=True, with_content=True)
    (folder / "lights" / "GRID_Panel.png").write_bytes(b"not a picture at all, however long it is")
    shot = shot_module.load_shot(folder)
    assert [grid.name for grid in shot.pixel_grids] == ["GRID_Strip"]
    assert any("'GRID_Panel' is skipped" in w and "not a PNG" in w for w in shot.warnings)


def test_png_size_reads_the_header(tmp_path):
    path = tmp_path / "image.png"
    synthetic_shot.write_png(path, 7, 3, lambda x, y: (x, y, 0))
    assert shot_module.png_size(path) == (7, 3)
    assert shot_module.png_size(tmp_path / "absent.png") is None


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t["lights"][FIRST_GRID].update(columns=0), "has no valid 'columns'"),
        (lambda t: t["lights"][FIRST_GRID].update(rows=1.5), "has no valid 'rows'"),
        (lambda t: t["lights"][FIRST_GRID].update(pixel_size_mm=[30.0, 20.0]), "'pixel_size_mm' is not a list of 3"),
        (lambda t: t["lights"][FIRST_GRID].update(pixel_size_mm=[30.0, 0.0, 1.0]), "not a number above 0"),
        (lambda t: t["lights"][FIRST_GRID].update(pixel_separation_mm=40.0), "'pixel_separation_mm' is not a list of 2"),
        (lambda t: t["lights"][FIRST_GRID].update(max_wattage=-1.0), "has no valid 'max_wattage'"),
        (lambda t: t["lights"][FIRST_GRID].pop("lumens_per_watt"), "has no valid 'lumens_per_watt'"),
        (lambda t: t["lights"][FIRST_GRID].pop("transform"), "no 'transform'"),
        (lambda t: t["lights"][FIRST_GRID].pop("pixels"), "empty member"),
        (lambda t: t["lights"][FIRST_GRID].update(pixels="../../outside.png"), "outside the shot folder"),
    ],
)
def test_refuses_a_malformed_pixel_grid(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        _content_shot(tmp_path, change_lights=change)


# The format's table of a box's faces: face, the picture's top edge, the picture's left edge
BOX_FACE_TABLE = [
    ("+X", "+Z", "-Y"),
    ("-X", "-Z", "-Y"),
    ("+Y", "+X", "-Z"),
    ("-Y", "+X", "+Z"),
    ("+Z", "+Y", "-X"),
    ("-Z", "+Y", "+X"),
]


def _axis(name):
    sign = 1.0 if name[0] == "+" else -1.0
    return tuple(sign if "XYZ"[axis] == name[1] else 0.0 for axis in range(3))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_box_faces_lay_the_picture_on_as_the_format_states():
    sizes = (0.2, 0.3, 0.4)
    faces = convert.box_faces(*sizes)
    assert len(faces) == len(BOX_FACE_TABLE)
    for corners, (face, top, left) in zip(faces, BOX_FACE_TABLE):
        normal, top, left = _axis(face), _axis(top), _axis(left)
        assert [uv for _, uv in corners] == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for position, (u, v) in corners:
            half = [size * 0.5 for size in sizes]
            # On the face, at the picture's top or bottom edge and its left or right edge
            assert _dot(position, normal) == pytest.approx(abs(_dot(half, normal)))
            assert _dot(position, top) == pytest.approx((1.0 if v == 1.0 else -1.0) * abs(_dot(half, top)))
            assert _dot(position, left) == pytest.approx((1.0 if u == 0.0 else -1.0) * abs(_dot(half, left)))


def test_box_faces_wind_outward_and_show_no_picture_mirrored():
    for corners in convert.box_faces(0.2, 0.3, 0.4):
        (p0, _), (p1, _), (p2, _), _ = corners
        right = tuple(b - a for a, b in zip(p0, p1))
        up = tuple(b - a for a, b in zip(p1, p2))
        normal = synthetic_shot._cross(right, up)
        # Counter-clockwise from outside: u to the right and v up, seen against the normal
        assert _dot(normal, p0) > 0.0


def test_the_plus_z_face_of_a_box_is_a_quad_of_its_size():
    face = convert.box_faces(0.4, 0.3, 0.2)[4]
    for (position, uv), (quad_position, quad_uv) in zip(face, convert.quad_corners(0.4, 0.3)):
        _assert_points_close(position, (quad_position[0], quad_position[1], 0.1))
        assert uv == quad_uv


def test_pixel_grid_centres_run_columns_along_plus_x_and_rows_along_minus_y():
    columns, rows, separation = 8, 4, (40.0, 30.0)
    for row in range(rows):
        for column in range(columns):
            # The format's formula, in millimeters
            expected = ((column - (columns - 1) / 2) * 40.0, -(row - (rows - 1) / 2) * 30.0, 0.0)
            found = convert.pixel_grid_pixel_center(column, row, columns, rows, separation)
            _assert_points_close(found, tuple(value / 1000.0 for value in expected))
    # Column 0 is at the left and row 0 at the top, seen from +Z
    first = convert.pixel_grid_pixel_center(0, 0, columns, rows, separation)
    assert first[0] == pytest.approx(-0.14) and first[1] == pytest.approx(0.045)


def test_pixel_grid_faces_are_in_image_order_at_the_pixel_size():
    columns, rows = 4, 3
    faces = convert.pixel_grid_faces(columns, rows, (30.0, 20.0, 10.0), (40.0, 35.0))
    assert len(faces) == columns * rows
    for index, (corners, u) in enumerate(faces):
        column, row = index % columns, index // columns
        centre = convert.pixel_grid_pixel_center(column, row, columns, rows, (40.0, 35.0))
        _assert_points_close(tuple(sum(c[axis] for c in corners) / 4.0 for axis in range(3)), centre)
        assert max(c[0] for c in corners) - min(c[0] for c in corners) == pytest.approx(0.03)
        assert max(c[1] for c in corners) - min(c[1] for c in corners) == pytest.approx(0.02)
        # The centre of image column index, of columns * rows
        assert u == pytest.approx((index + 0.5) / 12.0)
        assert int(u * 12) == index
        # Counter-clockwise seen from +Z
        (x0, y0, _), (x1, y1, _), (x2, y2, _) = corners[:3]
        assert (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1) > 0.0


def test_pixel_grid_row_v_reads_the_centre_of_the_plate_frames_row_from_the_top():
    image_rows = 103
    for plate_frame in (0, 1, 52, 60, 102):
        v = convert.pixel_grid_row_v(plate_frame, image_rows)
        # Blender's v runs up from the image's bottom row, and the first frame is the top row
        row_from_top = (1.0 - v) * image_rows
        assert row_from_top == pytest.approx(plate_frame + 0.5)
    assert convert.pixel_grid_row_v(0, image_rows) > convert.pixel_grid_row_v(1, image_rows)
    # A plate frame the image has no row for reads the last row
    assert convert.pixel_grid_row_v(500, image_rows) == convert.pixel_grid_row_v(102, image_rows)


def test_pixel_grid_emission_strength_spreads_one_leds_lumens_over_its_face():
    strength = convert.pixel_grid_emission_strength(0.3, 83.0, (30.0, 30.0, 10.0))
    assert strength == pytest.approx(0.3 * 83.0 / 683.0 * convert.LIGHT_STRENGTH_SCALE / (math.pi * 0.03 * 0.03))
    assert strength == pytest.approx(90.26, abs=0.01)
    # A quarter of the area is four times the strength, for the same lumens
    assert convert.pixel_grid_emission_strength(0.3, 83.0, (15.0, 15.0, 10.0)) == pytest.approx(4.0 * strength)


def test_a_pixel_and_a_spot_light_of_the_same_lumens_send_the_same_flux():
    strength = convert.pixel_grid_emission_strength(0.3, 83.0, (30.0, 30.0, 10.0))
    # A face of strength S and area A, emitting from one side, sends pi S A of Blender's watts
    face_watts = math.pi * strength * 0.03 * 0.03
    for cone_angle in (30.0, 90.0, 180.0):
        _, watts = convert.light_color_and_watts(255, 255, 255, 0.3, 83.0, cone_angle)
        # The cone keeps its share of the point light the spot is cut from
        in_the_cone = watts * (1.0 - math.cos(math.radians(cone_angle) / 2.0)) / 2.0
        assert face_watts == pytest.approx(in_the_cone)


def test_plate_frames_by_frame_holds_a_repeated_plate_frame(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    rate = shot_module.nominal_frame_rate(shot)
    assert shot_module.plate_frames_by_frame(shot, rate) == [0, 1, 2, 3, 4]
    # The plate holds its second frame for two frames more
    for frame in shot.frames[2:]:
        frame.time_us += round(2.0e6 / rate)
    assert shot_module.plate_frames_by_frame(shot, rate) == [0, 1, 1, 1, 2, 3, 4]
    records = shot_module.records_by_frame(shot, rate)
    assert [shot.frames.index(record) for record in records] == shot_module.plate_frames_by_frame(shot, rate)


def _matte_shot(tmp_path, change=None):
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_matte=True)
    if change is not None:
        _rewrite_manifest(folder, change)
    return folder


def test_a_shot_without_a_matte_member_has_no_matte(tmp_path):
    shot = shot_module.load_shot(synthetic_shot.write_synthetic_shot(tmp_path / "shot"))
    assert shot.matte is None and not shot.warnings


def test_loads_the_matte(tmp_path):
    folder = _matte_shot(tmp_path)
    shot = shot_module.load_shot(folder)
    matte = shot.matte
    assert not shot.warnings
    assert matte.folder == (folder / "matte").resolve()
    assert (matte.width, matte.height) == (synthetic_shot.MATTE_WIDTH, synthetic_shot.MATTE_HEIGHT)
    assert matte.frame_count == synthetic_shot.FRAME_COUNT
    assert matte.band_px == synthetic_shot.MATTE_BAND_PX
    assert matte.image_path(0).name == "label_000000.png"
    assert matte.image_path(4) == (folder / "matte" / "label_000004.png").resolve()
    assert all(matte.image_path(index).is_file() for index in range(matte.frame_count))


def _read_grey_png(path):
    """The rows of an 8-bit single channel PNG whose rows are not filtered, from the top."""
    data = path.read_bytes()
    width, height, depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert (depth, color_type) == (8, 0)
    position, packed = 8, b""
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        if data[position + 4 : position + 8] == b"IDAT":
            packed += data[position + 8 : position + 8 + length]
        position += 12 + length
    raw = zlib.decompress(packed)
    assert all(raw[row * (width + 1)] == 0 for row in range(height))
    return [raw[row * (width + 1) + 1 : (row + 1) * (width + 1)] for row in range(height)]


def test_the_synthetic_labels_hold_a_removed_and_an_added_rectangle_that_move(tmp_path):
    shot = shot_module.load_shot(_matte_shot(tmp_path))
    seen = []
    for index in range(shot.matte.frame_count):
        rows = _read_grey_png(shot.matte.image_path(index))
        removed, added = synthetic_shot.matte_rectangles(index)
        for rectangle, label in ((removed, shot_module.MATTE_LABEL_REMOVED), (added, shot_module.MATTE_LABEL_ADDED)):
            first_column, first_row, end_column, end_row = rectangle
            assert 0 <= first_column < end_column <= shot.matte.width and 0 <= first_row < end_row <= shot.matte.height
            found = {
                (column, row) for row, values in enumerate(rows) for column, value in enumerate(values) if value == label
            }
            assert found == {
                (column, row) for row in range(first_row, end_row) for column in range(first_column, end_column)
            }
        assert {value for values in rows for value in values} == {
            shot_module.MATTE_LABEL_REMOVED,
            shot_module.MATTE_LABEL_KEEP,
            shot_module.MATTE_LABEL_ADDED,
        }
        seen.append((removed, added))
    assert len(set(seen)) == len(seen)


def test_the_synthetic_image_point_is_the_convert_projection():
    frame = synthetic_shot.camera_frames()[3]
    world = synthetic_shot.mesh_point_to_world(synthetic_shot.matte_added_point(3))
    expected = convert.project_to_pixel(frame["matrix"], frame["fx"], frame["fy"], frame["cx"], frame["cy"], world)
    assert synthetic_shot.image_point(frame, world) == pytest.approx(expected, abs=1.0e-9)


def test_a_matte_with_a_missing_image_is_skipped_with_a_warning(tmp_path):
    folder = _matte_shot(tmp_path)
    (folder / "matte" / "label_000002.png").unlink()
    shot = shot_module.load_shot(folder)
    assert shot.matte is None
    assert any("matte is skipped" in w and "1 of its 5 images are missing" in w and "label_000002.png" in w for w in shot.warnings)


def test_a_matte_whose_folder_is_missing_is_skipped_with_a_warning(tmp_path):
    shot = shot_module.load_shot(_matte_shot(tmp_path, lambda m: m["matte"].update(folder="labels")))
    assert shot.matte is None
    assert any("matte is skipped" in w and "5 of its 5 images are missing" in w for w in shot.warnings)


def test_a_matte_image_of_another_size_is_skipped_with_a_warning(tmp_path):
    folder = _matte_shot(tmp_path)
    synthetic_shot.write_png(folder / "matte" / "label_000003.png", 48, 36, lambda x, y: (128,), grey=True)
    shot = shot_module.load_shot(folder)
    assert shot.matte is None
    assert any("matte is skipped" in w and "label_000003.png" in w and "48 by 36" in w and "96 by 72" in w for w in shot.warnings)


def test_a_matte_whose_member_gives_another_size_is_skipped_with_a_warning(tmp_path):
    shot = shot_module.load_shot(_matte_shot(tmp_path, lambda m: m["matte"].update(width=1920, height=1440)))
    assert shot.matte is None
    assert any("matte is skipped" in w and "1920 by 1440" in w for w in shot.warnings)


def test_a_matte_image_that_is_not_a_png_is_skipped_with_a_warning(tmp_path):
    folder = _matte_shot(tmp_path)
    (folder / "matte" / "label_000000.png").write_bytes(b"not a picture at all, however long it is")
    shot = shot_module.load_shot(folder)
    assert shot.matte is None
    assert any("matte is skipped" in w and "not a PNG" in w for w in shot.warnings)


def test_a_matte_of_fewer_images_than_frames_is_kept_with_a_warning(tmp_path):
    shot = shot_module.load_shot(_matte_shot(tmp_path, lambda m: m["matte"].update(frame_count=4)))
    assert shot.matte is not None and shot.matte.frame_count == 4
    assert any("4 images" in w and "5 frames" in w and "last image" in w for w in shot.warnings)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(matte="matte"), "malformed matte"),
        (lambda m: m["matte"].pop("pattern"), "'pattern' is not a file name"),
        (lambda m: m["matte"].update(pattern="label.png"), "'pattern' is not a file name"),
        (lambda m: m["matte"].update(pattern="%s_%06d.png"), "'pattern' is not a file name"),
        (lambda m: m["matte"].update(pattern="../label_%06d.png"), "'pattern' is not a file name"),
        (lambda m: m["matte"].update(folder="../elsewhere"), "outside the shot folder"),
        (lambda m: m["matte"].update(folder=""), "names an empty member"),
        (lambda m: m["matte"].update(width=0), "has no valid 'width'"),
        (lambda m: m["matte"].update(height=72.5), "has no valid 'height'"),
        (lambda m: m["matte"].update(frame_count=0), "has no valid 'frame_count'"),
        (lambda m: m["matte"].update(band_px=-1), "has no valid 'band_px'"),
    ],
)
def test_refuses_a_malformed_matte(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(_matte_shot(tmp_path, change))


def _motion_shot(tmp_path, change=None, change_lights=None, **flags):
    """A synthetic shot with motion and every kind of content. change edits shot.json and
    change_lights edits lights.json before the load."""
    options = dict(with_shapes=True, with_surfaces=True, with_lights=True, with_content=True, with_lens=True)
    options.update(flags)
    folder = synthetic_shot.write_synthetic_shot(tmp_path / "shot", with_motion=True, **options)
    if change is not None:
        _rewrite_manifest(folder, change)
    if change_lights is not None:
        path = folder / "lights.json"
        table = json.loads(path.read_text(encoding="utf-8"))
        change_lights(table)
        path.write_text(json.dumps(table), encoding="utf-8")
    return folder


def _as_float32(matrix):
    return [list(struct.unpack("<4f", struct.pack("<4f", *row))) for row in matrix]


def _moving_items(shot):
    """(item, variant, with scale) for every item of a shot that the fixture moves."""
    listed = [
        (shot.meshes, synthetic_shot.MOVING_MESHES),
        (shot.shapes + shot.surfaces + shot.boxes + shot.models, synthetic_shot.MOVING_SHAPES),
        (shot.stencils, synthetic_shot.MOVING_STENCILS),
        (shot.lights + shot.pixel_grids, synthetic_shot.MOVING_LIGHTS),
    ]
    return [(item, *moving[item.name]) for items, moving in listed for item in items if item.name in moving]


def test_loads_the_transform_tracks(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path))
    moving = _moving_items(shot)
    count = sum(
        len(names)
        for names in (
            synthetic_shot.MOVING_MESHES,
            synthetic_shot.MOVING_SHAPES,
            synthetic_shot.MOVING_STENCILS,
            synthetic_shot.MOVING_LIGHTS,
        )
    )
    assert len(moving) == count
    # One of each kind the import places
    kinds = {type(item) for item, _, _ in moving}
    assert kinds == {
        shot_module.ShotMesh,
        shot_module.ShotShape,
        shot_module.ShotSurface,
        shot_module.ShotBox,
        shot_module.ShotModelShape,
        shot_module.ShotStencil,
        shot_module.ShotLight,
        shot_module.ShotPixelGrid,
    }
    for item, variant, with_scale in moving:
        assert len(item.track) == synthetic_shot.FRAME_COUNT
        for index, matrix in enumerate(item.track):
            expected = synthetic_shot.moving_transform(item.local_to_world, index, variant, with_scale)
            assert matrix == _as_float32(expected), f"{item.name} frame {index}"
        # The transform is the track's first record, and the item moves after it
        assert item.track[0] == _as_float32(item.local_to_world)
        assert item.track[1] != item.track[0]
    assert not any("track" in warning for warning in shot.warnings)


def test_an_item_that_stood_still_has_no_track(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path))
    still = [item for item in shot.shapes + shot.boxes + shot.stencils + shot.lights + shot.pixel_grids if item.track is None]
    assert {item.name for item in still} >= {"SHP_TierListCopy", "SHP_Carton", "STN_Door", "LIGHT_gen_1", "GRID_Strip"}


def test_a_shot_without_motion_has_no_tracks(tmp_path):
    folder = synthetic_shot.write_synthetic_shot(
        tmp_path / "shot", with_shapes=True, with_surfaces=True, with_lights=True, with_content=True, with_lens=True
    )
    assert not (folder / synthetic_shot.TRACKS_FILE).exists()
    shot = shot_module.load_shot(folder)
    items = shot.meshes + shot.shapes + shot.surfaces + shot.boxes + shot.models + shot.stencils
    assert all(item.track is None for item in items + shot.lights + shot.pixel_grids)
    assert shot.lens.keys == []


def test_the_recording_carries_motion_on_its_first_shot_only(tmp_path):
    recording = synthetic_shot.write_synthetic_recording(tmp_path / "recording", with_shapes=True, with_lights=True)
    first, second = (shot_module.load_shot(recording / name) for name, *_ in synthetic_shot.RECORDING_SHOTS)
    assert first.meshes[0].track is not None and first.shapes[0].track is not None and first.lights[0].track is not None
    assert first.lens.keys == [tuple(key) for key in synthetic_shot.LENS_KEYS]
    assert second.meshes[0].track is None and second.shapes[0].track is None and second.lights[0].track is None
    assert second.lens.keys == []


def test_a_track_without_a_tracks_member_is_a_warning(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path, lambda m: m.pop("tracks")))
    moving = _moving_items(shot)
    assert moving and all(item.track is None for item, _, _ in moving)
    for item, _, _ in moving:
        said = [w for w in shot.warnings if f"'{item.name}' has a transform track" in w]
        assert len(said) == 1 and "names no tracks file" in said[0]
    # The item stays where its transform puts it
    assert shot.shapes[0].local_to_world == synthetic_shot.shape_local_to_world(0)


def test_tracks_of_another_length_than_the_shot_are_kept_with_a_warning(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path, lambda m: m["tracks"].update(frame_count=3)))
    assert len(shot.stencils[0].track) == 3
    assert any("3 records" in w and "5 frames" in w and "last record" in w for w in shot.warnings)


def _past_the_end(manifest):
    # The last whole record starts a record before the end of the file
    manifest["stencils"][0]["track"]["offset"] = 64 * synthetic_shot.FRAME_COUNT * 8 + 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.update(tracks="tracks.bin"), "malformed tracks member"),
        (lambda m: m["tracks"].pop("file"), "names an empty member"),
        (lambda m: m["tracks"].update(file="absent.bin"), "'absent.bin' is missing"),
        (lambda m: m["tracks"].update(file="../tracks.bin"), "outside the shot folder"),
        (lambda m: m["tracks"].pop("frame_count"), "tracks has no valid 'frame_count'"),
        (lambda m: m["tracks"].update(frame_count=0), "tracks has no valid 'frame_count'"),
        (lambda m: m["tracks"].update(frame_count=5.0), "tracks has no valid 'frame_count'"),
        (lambda m: m["tracks"].update(frame_count=6), "The file is short"),
        (_past_the_end, "The file is short"),
        (lambda m: m["meshes"][0].update(track=128), "mesh 0 has a malformed 'track'"),
        (lambda m: m["meshes"][0].update(track={}), "mesh 0 track has no valid 'offset'"),
        (lambda m: m["shapes"][0].update(track={"offset": -64}), "shape 0 track has no valid 'offset'"),
        (lambda m: m["shapes"][0].update(track={"offset": 64.0}), "shape 0 track has no valid 'offset'"),
        (lambda m: m["stencils"][0].update(track={"offset": "0"}), "stencil 0 track has no valid 'offset'"),
        (lambda m: m["stencils"][0].update(track=[0]), "stencil 0 has a malformed 'track'"),
    ],
)
def test_refuses_a_malformed_track(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(_motion_shot(tmp_path, change))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t["lights"][0].update(track=True), "light 0 has a malformed 'track'"),
        (lambda t: t["lights"][0].update(track={"offset": None}), "light 0 track has no valid 'offset'"),
        (lambda t: t["lights"][3].update(track={"offset": 1 << 20}), "The file is short"),
    ],
)
def test_refuses_a_malformed_light_track(tmp_path, change, message):
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(_motion_shot(tmp_path, change_lights=change))


def test_refuses_a_track_that_holds_no_number(tmp_path):
    folder = _motion_shot(tmp_path)
    path = folder / synthetic_shot.TRACKS_FILE
    data = bytearray(path.read_bytes())
    data[64 * 2 + 4 : 64 * 2 + 8] = struct.pack("<f", math.nan)
    path.write_bytes(bytes(data))
    with pytest.raises(shot_module.ShotError, match="not a number"):
        shot_module.load_shot(folder)


def test_the_track_of_a_skipped_entry_is_not_read(tmp_path):
    def change(manifest):
        pipe = next(entry for entry in manifest["stencils"] if entry["name"] == "STN_Pipe")
        pipe["track"] = {"offset": 1 << 20}

    shot = shot_module.load_shot(_motion_shot(tmp_path, change))
    assert any("'STN_Pipe' is skipped" in w for w in shot.warnings)


def test_loads_the_lens_keys(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path))
    assert shot.lens.keys == [tuple(key) for key in synthetic_shot.LENS_KEYS]
    assert all(isinstance(value, float) for key in shot.lens.keys for value in key[1:])
    # The member's own values are the first frame's
    assert (shot.lens.focus_distance, shot.lens.aperture_diameter_mm) == shot.lens.keys[0][1:]


def test_a_lens_with_an_empty_list_of_keys_has_none(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path, lambda m: m["lens"].update(keys=[])))
    assert shot.lens.keys == []


@pytest.mark.parametrize(
    "keys, message",
    [
        ({"0": [2.0, 10.0]}, "lens 'keys' is not a list"),
        ([[0, 2.0]], "'keys' holds an entry"),
        ([[0, 2.0, 10.0, 1.0]], "'keys' holds an entry"),
        ([[0.0, 2.0, 10.0]], "'keys' holds an entry"),
        ([[True, 2.0, 10.0]], "'keys' holds an entry"),
        ([[-1, 2.0, 10.0]], "'keys' holds an entry"),
        ([[0, 0.0, 10.0]], "'keys' holds an entry"),
        ([[0, -2.0, 10.0]], "'keys' holds an entry"),
        ([[0, "2", 10.0]], "'keys' holds an entry"),
        ([[0, math.inf, 10.0]], "'keys' holds an entry"),
        ([[0, 2.0, -0.5]], "'keys' holds an entry"),
        ([[0, 2.0, math.nan]], "'keys' holds an entry"),
        ([[0, 2.0, True]], "'keys' holds an entry"),
        ([[0, 2.0, 10.0], [0, 2.5, 10.0]], "lens has keys out of order"),
        ([[0, 2.0, 10.0], [3, 2.5, 10.0], [2, 2.5, 8.0]], "lens has keys out of order"),
        ([[1, 2.0, 10.0]], "first key on frame 1"),
    ],
)
def test_refuses_a_malformed_lens_key(tmp_path, keys, message):
    with pytest.raises(shot_module.ShotError, match=message):
        shot_module.load_shot(_motion_shot(tmp_path, lambda m: m["lens"].update(keys=keys)))


def test_a_lens_key_may_be_closed_and_take_whole_numbers(tmp_path):
    shot = shot_module.load_shot(_motion_shot(tmp_path, lambda m: m["lens"].update(keys=[[0, 3, 0], [2, 4, 16]])))
    assert shot.lens.keys == [(0, 3.0, 0.0), (2, 4.0, 16.0)]


def test_held_lens_values_are_those_of_the_latest_key():
    lens = shot_module.ShotLens(2.2, 12.5, keys=[(0, 2.2, 12.5), (2, 2.6, 0.0), (5, 3.1, 20.0)])
    plate_frames = [0, 1, 1, 2, 3, 4, 5, 6, 9]
    assert shot_module.held_lens_values(lens, plate_frames) == [
        (2.2, 12.5),
        (2.2, 12.5),
        (2.2, 12.5),
        (2.6, 0.0),
        (2.6, 0.0),
        (2.6, 0.0),
        (3.1, 20.0),
        (3.1, 20.0),
        (3.1, 20.0),
    ]


def test_a_lens_without_keys_holds_its_own_values():
    lens = shot_module.ShotLens(1.5, 8.0)
    assert shot_module.held_lens_values(lens, [0, 1, 2]) == [(1.5, 8.0)] * 3


def _held_plate(shot):
    """The shot with its plate holding the second frame for two scene frames more."""
    period = 1.0e6 / shot.frame_rate
    for index, frame in enumerate(shot.frames):
        if index >= 2:
            frame.time_us += round(2 * period)
    return shot


def test_the_lens_follows_the_plate_frame_in_view(tmp_path):
    shot = _held_plate(shot_module.load_shot(_motion_shot(tmp_path)))
    plate_frames = shot_module.plate_frames_by_frame(shot)
    assert plate_frames == [0, 1, 1, 1, 2, 3, 4]
    keys = synthetic_shot.LENS_KEYS
    # Key 1 is held with the plate frame it is on, and key 3 to the shot's end
    expected = [tuple(keys[index][1:]) for index in (0, 1, 1, 1, 2, 3, 3)]
    assert shot_module.lens_by_frame(shot) == expected


def test_a_track_follows_the_plate_frame_in_view(tmp_path):
    shot = _held_plate(shot_module.load_shot(_motion_shot(tmp_path)))
    track = shot.stencils[0].track
    by_frame = shot_module.track_by_frame(shot, track)
    assert [track.index(matrix) for matrix in by_frame] == [0, 1, 1, 1, 2, 3, 4]


def test_a_plate_frame_past_a_track_reads_its_last_record():
    track = [[[float(index)]] for index in range(3)]
    assert shot_module.track_records(track, [0, 1, 2, 3, 7]) == [track[0], track[1], track[2], track[2], track[2]]
