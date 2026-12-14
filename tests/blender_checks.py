"""Checks that need Blender. Run with:

    blender --background --factory-startup --python tests/blender_checks.py [-- <shot folder or recording.json>]

With no argument the checks run on a synthetic shot, which also checks where the environment
lands, and on a synthetic recording of two shots. With a shot folder they run on that shot's
own camera and meshes. With a recording.json, or a folder that holds one, they import every
shot of the recording and check each scene. Exits non-zero on a failure.
"""

import dataclasses
import re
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
from mikanxr_blender import build_scene, convert, operators  # noqa: E402
from mikanxr_blender.shot import (  # noqa: E402
    RECORDING_MANIFEST_NAME,
    ShotAudio,
    avatar_records_by_frame,
    first_frame_showing,
    frame_numbers,
    load_recording,
    load_shot,
)

PIXEL_TOLERANCE = 0.5
AVATAR_TOLERANCE = 1.0e-4
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)
        print(f"FAIL {message}")


def evaluated_at(scene, number):
    """The scene's evaluated depsgraph on a frame. The scene need not be the context's."""
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        scene.frame_set(number)
        return bpy.context.evaluated_depsgraph_get()


def mesh_world_points(report, depsgraph=None):
    """World positions of the imported mesh vertices, in Blender's world, thinned."""
    points = []
    for root in report.mesh_roots:
        for obj in root.children_recursive:
            if obj.type != "MESH":
                continue
            matrix = (obj.evaluated_get(depsgraph) if depsgraph is not None else obj).matrix_world
            vertices = obj.data.vertices
            step = max(1, len(vertices) // 200)
            for index in range(0, len(vertices), step):
                points.append(matrix @ vertices[index].co)
    return points


def check_reprojection(scene, shot, report):
    points = mesh_world_points(report, evaluated_at(scene, 1))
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
        camera = report.camera.evaluated_get(evaluated_at(scene, numbers[index]))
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
            view = world_to_camera_view(scene, camera, blender_point)
            found = (view.x * width, (1.0 - view.y) * height)
            error = max(abs(found[0] - expected[0]), abs(found[1] - expected[1]))
            worst = max(worst, error)
            compared += 1

    print(f"reprojection {scene.name}: {compared} points over {len(sample_frames)} frames, worst error {worst:.4f} px")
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


def check_imported_shot(scene, shot, report):
    """What every import is checked for: the camera, the frame range, the reprojection, the
    avatars and the sound strips."""
    check(report.scene is scene, f"the report of {shot.folder.name} names another scene")
    check(scene.camera is report.camera, f"{scene.name}: the scene camera is not the imported one")
    plate_rate = scene.render.fps / scene.render.fps_base
    check(scene.frame_end == max(frame_numbers(shot, plate_rate)), f"{scene.name}: the frame range does not cover the track")
    check_reprojection(scene, shot, report)
    report_avatars(shot, report)
    check_sound_strips(scene, shot, report)


def print_report(report):
    for warning in report.warnings:
        print(f"warning: {warning}")
    for info in report.infos:
        print(f"info: {info}")


def check_recording_names(shots, reports):
    """Each shot has a scene named after its folder, and every object, world and action it
    made carries the folder's name, so no two shots' datablocks end in Blender's numbering."""
    for shot, report in zip(shots, reports):
        label = shot.folder.name
        scene = report.scene
        check(scene.name == label, f"the scene of {label} is named '{scene.name}'")
        check(bpy.data.scenes.get(label) is scene, f"no scene is named {label}")
        check(report.camera.name == f"Mikan Camera ({label})", f"the camera of {label} is '{report.camera.name}'")
        named = list(scene.objects)
        if scene.world is not None:
            named.append(scene.world)
        for obj in scene.objects:
            if obj.animation_data is not None and obj.animation_data.action is not None:
                named.append(obj.animation_data.action)
        for datablock in named:
            check(
                label in datablock.name and not re.search(r"\.\d{3}$", datablock.name),
                f"{label}: '{datablock.name}' is not named for its shot",
            )
        print(f"recording scene {scene.name}: {len(scene.objects)} objects, frames {scene.frame_start} to {scene.frame_end}")


def check_recording(path):
    recording = load_recording(path)
    for warning in recording.warnings:
        print(f"warning: {warning}")
    shots = [load_shot(entry.folder) for entry in recording.shots]
    check(shots, "the recording holds no shot")
    reports = build_scene.build_recording(bpy.context, shots)
    for shot, report in zip(shots, reports):
        print(f"shot {shot.folder.name}:")
        print_report(report)
        check_imported_shot(report.scene, shot, report)
    check_recording_names(shots, reports)
    if bpy.context.window is not None and reports:
        check(bpy.context.window.scene is reports[0].scene, "the window does not show the first shot's scene")
    return shots, reports


def check_synthetic_recording(work_dir):
    folder = synthetic_shot.write_synthetic_recording(Path(work_dir) / "recording")
    manifest = folder / RECORDING_MANIFEST_NAME
    names = [name for name, *_ in synthetic_shot.RECORDING_SHOTS]

    # The operator, with one shot chosen, makes that shot's scene alone
    window = bpy.context.window
    original_scene = window.scene if window is not None else None
    operators.register()
    try:
        before = set(bpy.data.scenes)
        result = bpy.ops.import_scene.mikan_recording(filepath=str(manifest), all_shots=False, shots={names[1]})
        made = [scene for scene in bpy.data.scenes if scene not in before]
        check(result == {"FINISHED"}, f"the recording operator returned {result}")
        check([scene.name for scene in made] == [names[1]], f"the operator made the scenes {[s.name for s in made]}")
        if window is not None and made:
            check(window.scene is made[0], "the operator left the window on another scene")
            window.scene = original_scene
        for scene in made:
            bpy.data.scenes.remove(scene)
        # What the removed scene held stays in the file until purged, and would take the names
        # the full import below is checked for
        bpy.data.orphans_purge(do_recursive=True)
    finally:
        operators.unregister()

    shots, reports = check_recording(manifest)
    check([shot.folder.name for shot in shots] == names, "the recording's shots are not in shot order")
    meshes = [shot.meshes[0].path for shot in shots]
    check(meshes[0] == meshes[1] and "shared" in meshes[0].parts, "the shots do not share the mesh in shared/meshes")
    for report in reports:
        check_synthetic_mesh_placement(report)
    check(
        reports[0].scene.frame_end != reports[1].scene.frame_end,
        "the two shots' scenes have the same frame range, so the check cannot tell them apart",
    )


def is_recording(path: Path) -> bool:
    return path.name == RECORDING_MANIFEST_NAME or (path.is_dir() and (path / RECORDING_MANIFEST_NAME).is_file())


def main():
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    scene = bpy.context.scene

    with tempfile.TemporaryDirectory(prefix="mikan_shot_checks_") as work_dir:
        synthetic = not arguments
        if not synthetic and is_recording(Path(arguments[0])):
            check_recording(Path(arguments[0]))
        else:
            folder = synthetic_shot.write_synthetic_shot(Path(work_dir) / "shot") if synthetic else Path(arguments[0])
            shot = load_shot(folder)
            report = build_scene.build_scene(bpy.context, shot)
            print_report(report)
            check_imported_shot(scene, shot, report)
            if synthetic:
                check_unusable_stems_are_skipped(scene, shot, work_dir)
                check_synthetic_mesh_placement(report)
                check_avatar_keying(scene, shot)
                check_environment_orientation(scene, work_dir)
                check_synthetic_recording(work_dir)

    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all checks passed")


main()
