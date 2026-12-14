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
    assert shot_module.stem_offset_ms(stem, 60000000) == pytest.approx(0.0, abs=1.0e-9)


def test_a_slow_device_puts_its_sound_before_the_picture():
    # A second of the device's clock took 1.000021 seconds of plate time
    stem = _stem(96000, [(0, 0), (96000, 1000021), (192000, 2000042)])
    assert shot_module.stem_measured_rate(stem) == pytest.approx(96000.0 / 1.000021)
    # After a minute the device has made 21 parts in a million fewer frames than nominal
    assert shot_module.stem_offset_ms(stem, 60000000) == pytest.approx(-60000.0 * 21.0e-6 / 1.000021, abs=1.0e-6)


def test_a_fast_device_puts_its_sound_after_the_picture():
    stem = _stem(48000, [(0, 0), (48048, 1000000)])
    assert shot_module.stem_offset_ms(stem, 10000000) == pytest.approx(10.0)


def test_a_first_anchor_off_zero_carries_into_the_offset():
    # Stem frame 0 was captured 5 ms into the plate, on a device that keeps its nominal rate
    stem = _stem(48000, [(0, 5000), (48000, 1005000)])
    assert shot_module.stem_offset_ms(stem, 10000000) == pytest.approx(-5.0)


def test_a_stem_with_one_anchor_has_no_measured_rate():
    stem = _stem(48000, [(0, 0)])
    assert shot_module.stem_measured_rate(stem) is None
    assert shot_module.stem_offset_ms(stem, 1000000) is None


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
