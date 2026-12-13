"""Checks that need Blender. Run with:

    blender --background --factory-startup --python tests/blender_checks.py [-- <shot folder>]

With no folder the checks run on a synthetic shot, which also checks where the environment
lands. With a folder they run on that shot's own camera and meshes. Exits non-zero on a
failure.
"""

import dataclasses
import sys
import tempfile
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import synthetic_shot  # noqa: E402
from mikanxr_blender import build_scene, convert  # noqa: E402
from mikanxr_blender.shot import (  # noqa: E402
    ShotAudio,
    avatar_records_by_frame,
    first_frame_showing,
    frame_numbers,
    load_shot,
)

PIXEL_TOLERANCE = 0.5
AVATAR_TOLERANCE = 1.0e-4
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)
        print(f"FAIL {message}")


def mesh_world_points(report):
    """World positions of the imported mesh vertices, in Blender's world, thinned."""
    points = []
    for root in report.mesh_roots:
        for obj in root.children_recursive:
            if obj.type != "MESH":
                continue
            vertices = obj.data.vertices
            step = max(1, len(vertices) // 200)
            for index in range(0, len(vertices), step):
                points.append(obj.matrix_world @ vertices[index].co)
    return points


def check_reprojection(scene, shot, report):
    points = mesh_world_points(report)
    check(points, "the shot's meshes gave no vertices to project")
    width = shot.image_width
    height = shot.image_height
    count = shot.frame_count
    # The rate the import keyed the camera at is the one it gave the scene
    numbers = frame_numbers(shot, scene.render.fps / scene.render.fps_base)
    sample_frames = sorted({0, count // 4, count // 2, (3 * count) // 4, count - 1})

    worst = 0.0
    compared = 0
    for index in sample_frames:
        frame = shot.frames[index]
        scene.frame_set(numbers[index])
        bpy.context.view_layer.update()
        for blender_point in points:
            mikan_point = (blender_point.x, blender_point.z, -blender_point.y)
            expected = convert.project_to_pixel(
                frame.camera_to_world, frame.fx, frame.fy, frame.cx, frame.cy, mikan_point
            )
            if expected is None:
                continue
            # Only what the frame shows. A point beside the camera projects far outside the
            # image, where a rounding difference is magnified into pixels.
            if not (0.0 <= expected[0] <= width and 0.0 <= expected[1] <= height):
                continue
            view = world_to_camera_view(scene, report.camera, blender_point)
            found = (view.x * width, (1.0 - view.y) * height)
            error = max(abs(found[0] - expected[0]), abs(found[1] - expected[1]))
            worst = max(worst, error)
            compared += 1

    print(f"reprojection: {compared} points over {len(sample_frames)} frames, worst error {worst:.4f} px")
    check(compared > 0, "no point was in front of the camera")
    check(worst <= PIXEL_TOLERANCE, f"reprojection error {worst:.3f} px exceeds {PIXEL_TOLERANCE} px")


def check_synthetic_mesh_placement(report):
    transform = synthetic_shot.mesh_local_to_world()
    expected = []
    for local in synthetic_shot.QUAD_VERTICES:
        world = tuple(sum(transform[r][c] * (local + (1.0,))[c] for c in range(4)) for r in range(3))
        expected.append(Vector(convert.point_to_blender(world)))
    found = mesh_world_points(report)
    check(len(found) == len(expected), f"expected {len(expected)} quad vertices, found {len(found)}")
    for point in expected:
        nearest = min((point - other).length for other in found) if found else 1.0
        check(nearest < 1.0e-5, f"no imported vertex at {tuple(round(c, 4) for c in point)}")
    for root in report.mesh_roots:
        for obj in root.children_recursive:
            if obj.type == "MESH":
                check(obj.is_shadow_catcher, f"{obj.name} is not a shadow catcher")


def report_avatars(shot, report):
    for avatar in shot.avatars:
        print(f"avatar {avatar.name}: {len(avatar.records)} records, {len(avatar.joint_names)} joints")
    skipped = [a for a in shot.avatars if any(f"'{a.name}' is skipped" in w for w in report.warnings)]
    check(
        len(report.avatars) + len(skipped) == len(shot.avatars),
        "an avatar was neither imported nor skipped with a warning",
    )


def build_hand_armature(scene, avatar):
    """An armature standing in for the VRM add-on's import of the avatar: each bone at its
    joint's rest, in the space the import puts a model in, with bone axes of its own, under an
    object the import left turned and moved."""
    data = bpy.data.armatures.new("Hand Armature")
    armature = bpy.data.objects.new("Hand Armature", data)
    scene.collection.objects.link(armature)
    armature.matrix_world = Matrix.Translation((1.0, 2.0, 0.5)) @ Matrix.Rotation(0.4, 4, "Z")
    bpy.context.view_layer.update()

    model_to_armature = Matrix(convert.model_to_armature([list(row) for row in armature.matrix_world]))
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for joint, name in enumerate(avatar.joint_names):
        bone = data.edit_bones.new(name)
        bone.head = (0.0, 0.0, 0.0)
        bone.tail = (0.0, 0.1, 0.0)
        rest = Matrix(convert.matrix_from_joint_pose(avatar.rest_pose[joint]))
        # Bone axes unlike the joint's, as an importer's bone heuristic leaves them
        bone.matrix = model_to_armature @ rest @ Matrix.Rotation(0.3 + joint, 4, "X")
    for joint, parent in enumerate(avatar.joint_parents):
        if parent >= 0:
            data.edit_bones[avatar.joint_names[joint]].parent = data.edit_bones[avatar.joint_names[parent]]
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh_data = bpy.data.meshes.new("Hand Face")
    mesh_data.from_pydata([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)], [], [(0, 1, 2)])
    mesh = bpy.data.objects.new("Hand Face", mesh_data)
    scene.collection.objects.link(mesh)
    mesh.shape_key_add(name="Basis")
    # Only the first morph target has a shape key, so the other is counted unmatched
    mesh.shape_key_add(name=avatar.morph_target_names[0])
    return armature, model_to_armature, mesh


def check_avatar_keying(scene, shot):
    avatar = shot.avatars[0]
    armature, model_to_armature, mesh = build_hand_armature(scene, avatar)
    rests = {bone.name: bone.matrix_local.copy() for bone in armature.data.bones}
    plate_rate = scene.render.fps / scene.render.fps_base
    report = build_scene.ImportReport()
    build_scene.key_avatar(armature, [mesh], shot, avatar, plate_rate, report)
    for warning in report.warnings:
        print(f"avatar keying warning: {warning}")
    check(
        any("morph targets have no shape key" in w for w in report.warnings),
        "the morph target with no shape key was not counted",
    )

    worst = 0.0
    held = avatar_records_by_frame(shot, avatar, plate_rate)
    for number, record in held:
        scene.frame_set(number)
        bpy.context.view_layer.update()
        evaluated = armature.evaluated_get(bpy.context.evaluated_depsgraph_get())
        root = Matrix(record.root_to_world)
        for joint, name in enumerate(avatar.joint_names):
            pose = Matrix(convert.matrix_from_joint_pose(record.joint_poses[joint]))
            rest = Matrix(convert.matrix_from_joint_pose(avatar.rest_pose[joint]))
            posed = evaluated.matrix_world @ evaluated.pose.bones[name].matrix
            # The head, and a point fixed to the joint off its origin
            for joint_point in (Vector((0.0, 0.0, 0.0)), Vector((0.05, 0.1, -0.02))):
                bone_point = rests[name].inverted() @ (model_to_armature @ rest @ joint_point)
                expected = Vector(convert.point_to_blender(tuple(root @ pose @ joint_point)))
                worst = max(worst, (posed @ bone_point - expected).length)
        blink = mesh.data.shape_keys.key_blocks[avatar.morph_target_names[0]].value
        check(abs(blink - record.morph_weights[0]) < 1.0e-5, f"frame {number}: blink is {blink}, not {record.morph_weights[0]}")

    print(f"avatar keying: {len(avatar.joint_names)} joints over {len(held)} frames, worst error {worst:.2e} m")
    check(worst <= AVATAR_TOLERANCE, f"avatar joint error {worst:.2e} m exceeds {AVATAR_TOLERANCE} m")
    bpy.data.objects.remove(armature)
    bpy.data.objects.remove(mesh)


def check_sound_strips(scene, shot, report):
    """Each stem whose file the shot holds has a strip of its name, from the frame that shows
    the plate's first frame, on a channel of its own, as long as the stem."""
    stems = [stem for stem in shot.audio.stems if stem.path.is_file()] if shot.audio is not None else []
    editor = scene.sequence_editor
    strips = [strip for strip in editor.strips if strip.type == "SOUND"] if editor is not None else []
    check(len(strips) == len(stems), f"expected {len(stems)} sound strips, found {len(strips)}")
    check(len(report.sound_strips) == len(stems), "the report does not count the sound strips")
    plate_rate = scene.render.fps / scene.render.fps_base
    start_frame = first_frame_showing(0, plate_rate)
    channels = set()
    for stem in stems:
        strip = editor.strips.get(stem.label)
        if strip is None:
            check(False, f"no sound strip named '{stem.label}'")
            continue
        expected_duration = stem.frame_count * plate_rate / stem.sample_rate
        print(
            f"sound strip {strip.name}: channel {strip.channel}, frames {strip.left_handle} to {strip.right_handle}, "
            f"{strip.sound.samplerate} Hz, stem is {expected_duration:.2f} frames"
        )
        check(strip.type == "SOUND", f"the strip '{stem.label}' is not a sound strip")
        check(Path(bpy.path.abspath(strip.sound.filepath)) == stem.path, f"the strip '{stem.label}' plays another file")
        check(strip.left_handle == start_frame, f"the strip '{stem.label}' starts on {strip.left_handle}, not {start_frame}")
        check(
            abs(strip.duration - expected_duration) <= 1.0,
            f"the strip '{stem.label}' is {strip.duration} frames long, and its stem is {expected_duration:.2f}",
        )
        check(strip.sound.samplerate == stem.sample_rate, f"the strip '{stem.label}' has another sample rate")
        check(strip.channel not in channels, f"the strip '{stem.label}' shares channel {strip.channel}")
        channels.add(strip.channel)
        check(
            any(f"'{stem.label}' ran at" in info for info in report.infos),
            f"the drift of the stem '{stem.label}' was not reported",
        )


def check_unusable_stems_are_skipped(scene, shot, work_dir):
    """A stem with no file, and one whose file is not sound, each leave a warning and no strip."""
    garbage = Path(work_dir) / "shot" / "audio" / "garbage.wav"
    garbage.write_bytes(b"not a wav")
    stems = [
        dataclasses.replace(shot.audio.stems[0], label="absent", path=garbage.with_name("absent.wav")),
        dataclasses.replace(shot.audio.stems[0], label="garbage", path=garbage),
    ]
    before = len(scene.sequence_editor.strips)
    report = build_scene.ImportReport()
    build_scene.add_sound_strips(
        scene, dataclasses.replace(shot, audio=ShotAudio(stems=stems)), scene.render.fps / scene.render.fps_base, report
    )
    for warning in report.warnings:
        print(f"sound strip warning: {warning}")
    check(len(scene.sequence_editor.strips) == before and not report.sound_strips, "an unusable stem left a strip")
    check(any("'absent' is skipped" in w and "missing" in w for w in report.warnings), "the missing stem gave no warning")
    check(
        any("'garbage' is skipped" in w and "could not be read" in w for w in report.warnings),
        "the stem that is not sound gave no warning",
    )


def render_looking_along(scene, direction, path):
    """The colour of the world seen along a Blender world direction."""
    camera_data = bpy.data.cameras.new("probe")
    camera_data.lens = 100.0
    camera = bpy.data.objects.new("probe", camera_data)
    scene.collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = Vector(direction).to_track_quat("-Z", "Y")
    previous = scene.camera
    scene.camera = camera
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    scene.camera = previous
    bpy.data.objects.remove(camera)

    image = bpy.data.images.load(str(path))
    pixels = list(image.pixels)
    count = len(pixels) // 4
    mean = [sum(pixels[channel::4]) / count for channel in range(3)]
    bpy.data.images.remove(image)
    return mean


def check_environment_orientation(scene, work_dir):
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.resolution_x = 16
    scene.render.resolution_y = 16
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "OPEN_EXR"
    for obj in scene.objects:
        obj.hide_render = True

    # (Mikan direction, the channel the synthetic environment paints there)
    cases = [((1.0, 0.0, 0.0), 0, "+X red"), ((0.0, 1.0, 0.0), 1, "+Y green"), ((0.0, 0.0, -1.0), 2, "-Z blue")]
    for mikan_direction, channel, label in cases:
        mean = render_looking_along(
            scene, convert.direction_to_blender(mikan_direction), Path(work_dir) / f"probe_{channel}.exr"
        )
        others = [mean[c] for c in range(3) if c != channel]
        print(f"environment {label}: mean rgb {tuple(round(c, 3) for c in mean)}")
        check(mean[channel] > 0.5 and max(others) < 0.2, f"the environment's {label} is not where Mikan's world puts it")


def main():
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    scene = bpy.context.scene

    with tempfile.TemporaryDirectory(prefix="mikan_shot_checks_") as work_dir:
        synthetic = not arguments
        folder = synthetic_shot.write_synthetic_shot(Path(work_dir) / "shot") if synthetic else Path(arguments[0])
        shot = load_shot(folder)
        report = build_scene.build_scene(bpy.context, shot)
        for warning in report.warnings:
            print(f"warning: {warning}")
        for info in report.infos:
            print(f"info: {info}")

        check(scene.camera is report.camera, "the scene camera is not the imported one")
        plate_rate = scene.render.fps / scene.render.fps_base
        check(scene.frame_end == max(frame_numbers(shot, plate_rate)), "the frame range does not cover the track")
        check_reprojection(scene, shot, report)
        report_avatars(shot, report)
        check_sound_strips(scene, shot, report)
        if synthetic:
            check_unusable_stems_are_skipped(scene, shot, work_dir)
            check_synthetic_mesh_placement(report)
            check_avatar_keying(scene, shot)
            check_environment_orientation(scene, work_dir)

    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all checks passed")


main()
