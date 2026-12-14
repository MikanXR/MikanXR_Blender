"""Checks that need Blender. Run with:

    blender --background --factory-startup --python tests/blender_checks.py [-- <shot folder or recording.json> [--surface-test-card [--frame=<plate frame>] [--blank=<shape name>]...]]

With no argument the checks run on a synthetic shot, which also checks where the environment
lands, and on a synthetic recording of two shots. With a shot folder they run on that shot's
own camera and meshes. With a recording.json, or a folder that holds one, they import every
shot of the recording and check each scene. Exits non-zero on a failure.

--surface-test-card is for a take whose surfaces all show MikanXR's surface test sender, and
renders each scene to read that picture and its shadow back (check_surface_test_card). It
reads the middle plate frame, or the one --frame gives, counted from 0. Each --blank names a
shape whose movie holds no picture on that frame, which must then show and shade nothing.
"""

import dataclasses
import json
import math
import struct
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import synthetic_shot  # noqa: E402
from mikanxr_blender import build_scene, convert, operators  # noqa: E402
from mikanxr_blender.shot import (  # noqa: E402
    MANIFEST_NAME,
    RECORDING_MANIFEST_NAME,
    TEXTURE_LAYOUT_COLOR_ALPHA,
    ShotAudio,
    avatar_records_by_frame,
    first_frame_showing,
    frame_numbers,
    light_keys_by_frame,
    load_recording,
    load_shot,
    records_by_frame,
)

PIXEL_TOLERANCE = 0.5
AVATAR_TOLERANCE = 1.0e-4
# Between two unit directions. Blender holds an object's matrix in 32 bit floats and rebuilds
# it from a location, a rotation and a scale, so each component is a few float steps of
# 1.2e-7 off, which this is ten times.
AIM_TOLERANCE = 2.0e-6


def same_power(found, expected):
    """Whether two light powers in watts agree to what a 32 bit float holds of them."""
    # Blender stores a light's power as a 32 bit float, which above 1000 W steps by 1.2e-4
    return abs(found - expected) <= 1.0e-7 + 1.0e-6 * abs(expected)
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


def mesh_world_points(report, depsgraph=None, with_surfaces=False):
    """World positions of the imported mesh vertices, in Blender's world, thinned. With
    surfaces, of the surfaces' vertices too, for a shot that has no mesh of its own."""
    points = []
    roots = report.mesh_roots + ([obj.parent for obj in report.surfaces] if with_surfaces else [])
    for root in roots:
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
    points = mesh_world_points(report, evaluated_at(scene, 1), with_surfaces=True)
    check(points, "the shot's meshes and surfaces gave no vertices to project")
    width = shot.image_width
    height = shot.image_height
    count = shot.frame_count
    # The rate the import keyed at. The scene's fps over fps_base is that rate rounded, and on
    # a real plate the two put a few plate frames on different scene frames.
    numbers = frame_numbers(shot, report.plate_rate)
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


def check_depth_of_field(scene, shot, report):
    """The camera's depth of field is the shot's lens: off with a closed aperture, and with an
    open one on, at the shot's focus distance, with an f-stop on every frame that is that
    frame's lens over the pupil's diameter."""
    lens = shot.lens
    camera_data = report.camera.data
    said = [info for info in report.infos if info.startswith("Depth of field is on")]
    if lens.aperture_diameter_mm <= 0.0:
        check(not camera_data.dof.use_dof, f"{scene.name}: depth of field is on for a shot whose aperture is closed")
        check(not said, f"{scene.name}: the report says depth of field is on for a shot whose aperture is closed")
        return
    check(camera_data.dof.use_dof, f"{scene.name}: depth of field is off for a shot whose aperture is open")
    check(len(said) == 1, f"{scene.name}: the report does not say once that depth of field is on")
    # Blender holds both in 32 bit floats
    focus = camera_data.dof.focus_distance
    check(abs(focus - lens.focus_distance) <= 1.0e-6 * lens.focus_distance, f"{scene.name}: the focus distance is {focus}, not {lens.focus_distance}")
    worst = 0.0
    for number, record in enumerate(records_by_frame(shot, report.plate_rate), start=1):
        evaluated = camera_data.evaluated_get(evaluated_at(scene, number))
        expected = convert.lens_from_intrinsics(record.fx, shot.image_width) / lens.aperture_diameter_mm
        worst = max(worst, abs(evaluated.dof.aperture_fstop - expected) / expected)
        check(evaluated.dof.focus_distance == focus, f"{scene.name}: the focus distance changes on frame {number}")
    print(f"depth of field {scene.name}: focus {focus:.4f} m, worst f-stop error {worst:.2e} of the f-stop")
    check(worst <= 1.0e-6, f"{scene.name}: the f-stop is {worst:.2e} of itself off the lens over the pupil")


# The lens of the shot the blur is rendered through, and the depths of the card it renders.
# The pupil is wide and the card well in front of the focus, so its edge blurs over many
# pixels at the small render size. The second card is on the focus plane and stays sharp.
DOF_RENDER_LENS = {"focus_distance": 4.0, "aperture_diameter_mm": 60.0}
DOF_CARD_DEPTHS = (0.8, 4.0)
DOF_RENDER_PERCENTAGE = 25
DOF_RENDER_SAMPLES = 64
# How far the blurred edge's 10 to 90 percent width may be from the disc's. The 64 samples
# of a pixel, averaged over every row of the render, leave about 0.002 of noise on the
# profile, a few hundredths of a pixel on a crossing, and the linear reading between pixel
# centres is as close on a curve 15 pixels wide. Measured, the width was 0.03 px off.
DOF_WIDTH_TOLERANCE_PX = 0.25
# A sharp edge between two pixel centres reads 0.8 px wide, its 10 and 90 percent points
# interpolated a tenth of a pixel from each centre
DOF_SHARP_WIDTH_PX = 0.8


def disc_edge_width(diameter):
    """The 10 to 90 percent width of an edge blurred by a uniform disc of the diameter.

    The share of a disc of radius 1 left of t is (acos(-t) + t sqrt(1 - t^2)) / pi. It is 0.9
    at t90, so the width between the 10 and 90 percent points is t90 times the diameter.
    """
    low, high = 0.0, 1.0
    for _ in range(60):
        t = 0.5 * (low + high)
        if (math.acos(-t) + t * math.sqrt(1.0 - t * t)) / math.pi < 0.9:
            low = t
        else:
            high = t
    return 0.5 * (low + high) * diameter


def crossing(profile, level):
    """Where a falling profile, one value per pixel centre, first crosses a level, in pixels."""
    for x in range(len(profile) - 1):
        a, b = profile[x], profile[x + 1]
        if a >= level > b:
            return x + 0.5 + (a - level) / (a - b)
    return None


def check_depth_of_field_render(work_dir):
    """Renders the edge of a white card through the camera of a shot with an open aperture,
    and holds the edge's blur to what MikanXR draws: a disc fx * aperture * |1/focus - 1/depth|
    pixels across.

    The card faces the camera at a known depth, its edge on the principal point's column,
    white to the left over a black world, so each row across the edge is the share of the
    blur disc that covers the card. The rows are averaged to take the noise out. The pixel
    filter is all but turned off, so a pixel reads the profile at its centre and adds no blur
    of its own.
    """
    folder = synthetic_shot.write_synthetic_shot(
        Path(work_dir) / "dof shot", with_lighting=False, with_avatars=False, with_audio=False, with_lens=True
    )
    manifest_path = folder / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["lens"] = dict(DOF_RENDER_LENS)
    # Nothing but the camera and the card
    manifest.pop("meshes")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    shot = load_shot(folder)

    scene = bpy.data.scenes.new("dof check")
    window = bpy.context.window
    shown = window.scene
    try:
        report = build_scene.build_scene(bpy.context, shot, with_compositor=False, scene=scene, label="dof check")
        window.scene = scene
        camera = report.camera
        render = scene.render
        render.resolution_percentage = DOF_RENDER_PERCENTAGE
        render.film_transparent = False
        render.use_compositing = False
        scene.cycles.filter_width = 0.01
        render.image_settings.file_format = "OPEN_EXR"
        scene.cycles.samples = DOF_RENDER_SAMPLES
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 0
        scene.world = None

        material = bpy.data.materials.new("dof check card")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        emission.inputs["Strength"].default_value = 1.0
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

        record = shot.frames[0]
        scale = DOF_RENDER_PERCENTAGE / 100.0
        fx = record.fx * scale
        edge_column = record.cx * scale
        aperture_m = DOF_RENDER_LENS["aperture_diameter_mm"] / 1000.0
        focus = DOF_RENDER_LENS["focus_distance"]
        scene.frame_set(1)

        for depth in DOF_CARD_DEPTHS:
            mesh = bpy.data.meshes.new(f"dof check card {depth}")
            # In the camera's space: left of its axis, facing it, depth meters ahead
            mesh.from_pydata([(-5.0, -5.0, -depth), (0.0, -5.0, -depth), (0.0, 5.0, -depth), (-5.0, 5.0, -depth)], [], [(0, 1, 2, 3)])
            mesh.materials.append(material)
            card = bpy.data.objects.new(f"dof check card {depth}", mesh)
            scene.collection.objects.link(card)
            card.parent = camera
            bpy.context.view_layer.update()

            width, height, pixels = render_pixels(scene, Path(work_dir) / "dof.exr")
            profile = [sum(pixels[4 * (row * width + column)] for row in range(height)) / height for column in range(width)]
            bright, dark = crossing(profile, 0.9), crossing(profile, 0.1)
            diameter = fx * aperture_m * abs(1.0 / focus - 1.0 / depth)
            expected = disc_edge_width(diameter)
            found = None if bright is None or dark is None else dark - bright
            print(
                f"depth of field render, card at {depth} m: edge 10-90 width {found if found is None else round(found, 3)} px, "
                f"expected {expected:.3f} px from a blur disc of {diameter:.3f} px, "
                f"plateaus {profile[0]:.3f} and {profile[-1]:.3f}, edge centre {crossing(profile, 0.5)} px against {edge_column:.3f} px"
            )
            check(found is not None, f"depth of field render, card at {depth} m: the edge was not found")
            if found is not None and diameter > 0.0:
                check(
                    abs(found - expected) <= DOF_WIDTH_TOLERANCE_PX,
                    f"depth of field render, card at {depth} m: the edge is {found:.3f} px wide, not {expected:.3f} px",
                )
            elif found is not None:
                check(
                    found <= DOF_SHARP_WIDTH_PX + 1.0e-3,
                    f"depth of field render, card at {depth} m: the edge on the focus plane is {found:.3f} px wide, not sharp",
                )
            bpy.data.objects.remove(card)
    finally:
        window.scene = shown
        bpy.data.scenes.remove(scene)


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
    plate_rate = report.plate_rate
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


# The texture movie the synthetic shot's first texture plays. The picture's top half is red on
# its first frame and magenta after, its bottom half green, and a band down its left is blue.
TEXTURE_TOP_COLORS = [(1.0, 0.0, 0.0), (1.0, 0.0, 1.0)]
TEXTURE_BOTTOM_COLOR = (0.0, 1.0, 0.0)
TEXTURE_LEFT_COLOR = (0.0, 0.0, 1.0)
TEXTURE_LEFT_BAND = 0.25


def texture_color(frame_index, u, v):
    """The synthetic texture movie's colour at an image (u, v), v up from the bottom row."""
    if u < TEXTURE_LEFT_BAND:
        return TEXTURE_LEFT_COLOR
    if v >= 0.5:
        return TEXTURE_TOP_COLORS[min(frame_index, 1)]
    return TEXTURE_BOTTOM_COLOR


def color_alpha_color(frame_index, u, v):
    """The synthetic colour and alpha movie's colour at a movie (u, v), v up from the bottom
    row: the synthetic texture in its left half, and the surface's alpha as grey in its right."""
    if u < 0.5:
        return texture_color(frame_index, u * 2.0, v)
    alpha = synthetic_shot.surface_alpha(u * 2.0 - 1.0)
    return (alpha, alpha, alpha)


def make_texture_movie(path, frame_count, rate, width=synthetic_shot.TEXTURE_WIDTH, color_at=texture_color):
    """Writes an H.264 movie of a synthetic picture through Blender's own sequencer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height = synthetic_shot.TEXTURE_HEIGHT
    frames_dir = path.parent / f"{path.stem}_frames"
    frames_dir.mkdir(exist_ok=True)
    names = []
    for index in range(frame_count):
        image = bpy.data.images.new(f"texture frame {index}", width, height)
        pixels = []
        for row in range(height):
            for column in range(width):
                pixels.extend(color_at(index, (column + 0.5) / width, (row + 0.5) / height) + (1.0,))
        image.pixels = pixels
        name = f"frame_{index:04d}.png"
        image.filepath_raw = str(frames_dir / name)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        names.append(name)

    scene = bpy.data.scenes.new("texture movie writer")
    try:
        render = scene.render
        render.resolution_x, render.resolution_y, render.resolution_percentage = width, height, 100
        render.fps, render.fps_base = convert.blender_frame_rate(rate)
        scene.frame_start, scene.frame_end = 1, frame_count
        scene.view_settings.view_transform = "Standard"
        render.image_settings.media_type = "VIDEO"
        render.image_settings.file_format = "FFMPEG"
        render.ffmpeg.format = "MPEG4"
        render.ffmpeg.codec = "H264"
        render.ffmpeg.constant_rate_factor = "LOSSLESS"
        render.use_file_extension = False
        render.filepath = str(path)
        strip = scene.sequence_editor_create().strips.new_image("frames", str(frames_dir / names[0]), 1, 1)
        for name in names[1:]:
            strip.elements.append(name)
        bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        bpy.data.scenes.remove(scene)
    shutil.rmtree(frames_dir)
    check(path.is_file(), f"the texture movie {path.name} was not written")


def write_texture_movies(folder, frame_count):
    """The synthetic shot's first texture movie, and its colour and alpha movie, twice as wide.
    The second texture's movie stays missing."""
    rate = 1.0e6 / synthetic_shot.FRAME_PERIOD_US
    name, relative = synthetic_shot.TEXTURES[0]
    make_texture_movie(Path(folder) / relative, frame_count, rate)
    surface_name, surface_relative, _ = synthetic_shot.SURFACE_TEXTURES[0]
    make_texture_movie(
        Path(folder) / surface_relative, frame_count, rate, 2 * synthetic_shot.TEXTURE_WIDTH, color_alpha_color
    )
    return {name, surface_name}


def material_picture(material):
    """(emission, image texture) when the material is an emission fed by an image texture."""
    output = next((n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if output is None or not output.inputs["Surface"].links:
        return None, None
    emission = output.inputs["Surface"].links[0].from_node
    if emission.type != "EMISSION" or not emission.inputs["Color"].links:
        return emission, None
    picture = emission.inputs["Color"].links[0].from_node
    return emission, picture if picture.type == "TEX_IMAGE" else None


def check_shapes(scene, shot, report):
    """Each quad is a plane of its size whose corners project where the shot's camera puts
    them, carrying the UVs that put the picture's top at local +Y, and showing its texture
    movie as an emission timed to the plate, or a dark surface without a picture."""
    check(len(report.shapes) == len(shot.shapes), f"{scene.name}: expected {len(shot.shapes)} shapes, found {len(report.shapes)}")
    for warning in shot.warnings:
        check(warning in report.warnings, f"{scene.name}: the loader's warning '{warning}' was not reported")
    mesh_objects = {obj for root in report.mesh_roots for obj in root.children_recursive}
    textures = {texture.name: texture for texture in shot.textures}
    with_movies = {texture.name for texture in shot.textures if texture.path.is_file()}
    materials = {}
    numbers = frame_numbers(shot, report.plate_rate)
    sample_frames = sorted({0, shot.frame_count // 2, shot.frame_count - 1})
    worst_world = 0.0
    worst_pixel = 0.0
    compared = 0

    for shape, obj in zip(shot.shapes, report.shapes):
        check(obj.type == "MESH" and scene.objects.get(obj.name) is obj, f"{scene.name}: {obj.name} is not a mesh of the scene")
        check(any(c.name.startswith(build_scene.COLLECTION_NAME) for c in obj.users_collection), f"{obj.name} is not in the shot's collection")
        check(not obj.is_shadow_catcher, f"{obj.name} is a shadow catcher")
        check(obj not in mesh_objects and obj.parent is None, f"{obj.name} sits among the shot's meshes")
        check(obj.visible_camera and not obj.visible_shadow and not obj.visible_diffuse, f"{obj.name} is not seen by the camera alone")

        # The mesh: four corners at the size, each with its picture UV
        corners = convert.quad_corners(shape.width, shape.height)
        mesh = obj.data
        check(len(mesh.vertices) == 4 and len(mesh.polygons) == 1, f"{obj.name} is not one quad")
        uv_layer = mesh.uv_layers.active
        for loop in mesh.loops:
            position, uv = corners[loop.vertex_index]
            check((mesh.vertices[loop.vertex_index].co - Vector(position)).length < 1.0e-6, f"{obj.name} has a corner off its size")
            check((Vector(uv_layer.data[loop.index].uv) - Vector(uv)).length < 1.0e-6, f"{obj.name} has a corner with the wrong UV")

        # Each corner lands at MIKAN_TO_BLENDER (transform corner), and projects through the
        # Blender camera where the shot's pinhole camera puts it
        transform = Matrix(shape.local_to_world)
        world_points = []
        for position, _ in corners:
            world = obj.matrix_world @ Vector(position)
            mikan = tuple(transform @ Vector(position))
            worst_world = max(worst_world, (world - Vector(convert.point_to_blender(mikan))).length)
            world_points.append((world, mikan))
        for index in sample_frames:
            frame = shot.frames[index]
            camera = report.camera.evaluated_get(evaluated_at(scene, numbers[index]))
            for world, mikan in world_points:
                expected = convert.project_to_pixel(frame.camera_to_world, frame.fx, frame.fy, frame.cx, frame.cy, mikan)
                if expected is None or not (0.0 <= expected[0] <= shot.image_width and 0.0 <= expected[1] <= shot.image_height):
                    continue
                view = world_to_camera_view(scene, camera, world)
                found = (view.x * shot.image_width, (1.0 - view.y) * shot.image_height)
                worst_pixel = max(worst_pixel, abs(found[0] - expected[0]), abs(found[1] - expected[1]))
                compared += 1

        # The material
        check(len(mesh.materials) == 1, f"{obj.name} has {len(mesh.materials)} materials")
        material = mesh.materials[0] if mesh.materials else None
        if material is None:
            continue
        check(material.name != build_scene.CATCHER_MATERIAL_NAME, f"{obj.name} has the shadow catcher material")
        check(not material.use_backface_culling, f"{obj.name} culls its back face")
        texture = textures.get(shape.texture) if shape.texture is not None else None
        if texture is not None and texture.name in with_movies:
            emission, picture = material_picture(material)
            check(picture is not None, f"{obj.name}: the material is not an emission fed by an image texture")
            if picture is None:
                continue
            check(abs(emission.inputs["Strength"].default_value - 1.0) < 1.0e-6, f"{obj.name}: the emission strength is not 1")
            image = picture.image
            check(Path(bpy.path.abspath(image.filepath)).resolve() == texture.path, f"{obj.name} shows another movie")
            check(image.source == "MOVIE", f"{obj.name}: the image is not a movie")
            check(image.colorspace_settings.name == "sRGB", f"{obj.name}: the movie is not read as sRGB")
            user = picture.image_user
            check(user.frame_start == build_scene.PLATE_FIRST_FRAME, f"{obj.name}: the movie starts on frame {user.frame_start}")
            check(user.frame_offset == 0 and not user.use_cyclic, f"{obj.name}: the movie is offset or cycles")
            check(user.frame_duration == image.frame_duration, f"{obj.name}: the movie plays {user.frame_duration} of its {image.frame_duration} frames")
            if image.frame_duration != texture.frame_count:
                check(any(texture.path.name in w and "the shot says" in w for w in report.warnings), f"{obj.name}: the movie's length against the shot's was not reported")
            check(user.use_auto_refresh, f"{obj.name}: the movie does not refresh with the frame")
            uv_input = picture.inputs["Vector"].links
            check(uv_input and uv_input[0].from_socket.name == "UV", f"{obj.name}: the picture is not read through the UVs")
            # One material per texture, shared by the shapes that show it
            check(materials.setdefault(texture.name, material) is material, f"{obj.name} does not share its texture's material")
            print(f"shape {obj.name}: plays {image.name} from frame {user.frame_start} for {user.frame_duration} frames")
        else:
            check(material.name.startswith(build_scene.NO_PICTURE_MATERIAL_NAME), f"{obj.name} has a picture it should not")
            if texture is None:
                check(any(f"'{shape.name}' has no picture" in info for info in report.infos), f"{obj.name}: no info says it has no picture")
            else:
                check(any(f"'{shape.name}' is dark" in w and "missing" in w for w in report.warnings), f"{obj.name}: no warning says its movie is missing")

    print(
        f"shapes {scene.name}: {len(report.shapes)} planes, worst corner {worst_world:.2e} m, "
        f"{compared} corner projections, worst error {worst_pixel:.4f} px"
    )
    check(compared > 0, f"{scene.name}: no shape corner was in the frame")
    check(worst_world < 1.0e-5, f"{scene.name}: a shape corner is {worst_world:.2e} m off")
    check(worst_pixel <= PIXEL_TOLERANCE, f"{scene.name}: shape corner reprojection error {worst_pixel:.3f} px exceeds {PIXEL_TOLERANCE} px")
    return materials


def check_shape_render(scene, shot, report, work_dir):
    """Renders the first shape alone on two frames and reads its picture back: opaque, its top
    at local +Y, its left band at local -X, and the movie's second frame on the scene's second."""
    shape, obj = shot.shapes[0], report.shapes[0]
    hidden = {other: other.hide_render for other in scene.objects}
    for other in scene.objects:
        other.hide_render = other is not obj and other is not scene.camera
    render = scene.render
    saved = (render.resolution_percentage, render.use_compositing, render.film_transparent, scene.cycles.samples)
    render.resolution_percentage = 25
    render.use_compositing = False
    render.film_transparent = True
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "OPEN_EXR"

    # (local point as fractions of the size, image u, image v)
    probes = [(0.15, 0.3, 0.65, 0.8), (0.15, -0.3, 0.65, 0.2), (-0.4, 0.0, 0.1, 0.5)]
    try:
        for frame_index in (0, 1):
            number = build_scene.PLATE_FIRST_FRAME + frame_index
            scene.frame_set(number)
            path = Path(work_dir) / f"shape_{number}.exr"
            render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(str(path))
            width, height = image.size
            pixels = image.pixels[:]
            bpy.data.images.remove(image)
            camera = scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
            for fx, fy, u, v in probes:
                world = obj.matrix_world @ Vector((fx * shape.width, fy * shape.height, 0.0))
                view = world_to_camera_view(scene, camera, world)
                column, row = int(view.x * width), int(view.y * height)
                offset = 4 * (row * width + column)
                rgba = pixels[offset : offset + 4]
                expected = texture_color(frame_index, u, v)
                error = max(abs(a - b) for a, b in zip(rgba[:3], expected))
                print(f"shape render frame {number} at uv ({u}, {v}): rgba {tuple(round(c, 3) for c in rgba)}, expected {expected}")
                check(rgba[3] > 0.99, f"frame {number}: the shape is not opaque at uv ({u}, {v})")
                check(error < 0.15, f"frame {number}: the shape shows {tuple(round(c, 3) for c in rgba[:3])} at uv ({u}, {v}), not {expected}")
    finally:
        for other, value in hidden.items():
            other.hide_render = value
        render.resolution_percentage, render.use_compositing, render.film_transparent, scene.cycles.samples = saved
        scene.frame_set(1)


def linked_node(socket):
    """The node that feeds an input socket, or None."""
    return socket.links[0].from_node if socket.links else None


def surface_material_parts(material):
    """What a surface's material is wired as, read back from its output: the emission, the
    picture and alpha Image Textures, the Less Than that cuts, and whether the back is cut
    for camera rays. A part that is not there is None."""
    parts = dict(emission=None, picture=None, alpha=None, below=None, single_sided=False, clear=True)
    output = next((n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    node = linked_node(output.inputs["Surface"]) if output is not None else None

    def mixed_with_transparent(mix, factor_type):
        factor = linked_node(mix.inputs[0])
        shaders = [socket for socket in mix.inputs if socket.type == "SHADER"]
        if factor is None or factor.type != factor_type:
            return None
        # The surface is the first shader and the transparent one the second, so a factor of 1 is clear
        second = linked_node(shaders[1])
        if second is None or second.type != "BSDF_TRANSPARENT":
            parts["clear"] = False
        return factor

    if node is not None and node.type == "MIX_SHADER":
        behind = mixed_with_transparent(node, "MATH")
        if behind is not None and behind.operation == "MULTIPLY":
            # The back face is cut for camera rays alone: Backfacing times Is Camera Ray
            sources = {(link.from_node.type, link.from_socket.name) for socket in behind.inputs for link in socket.links}
            parts["single_sided"] = sources == {("NEW_GEOMETRY", "Backfacing"), ("LIGHT_PATH", "Is Camera Ray")}
            node = linked_node([socket for socket in node.inputs if socket.type == "SHADER"][0])
    if node is not None and node.type == "MIX_SHADER":
        below = mixed_with_transparent(node, "MATH")
        if below is not None and below.operation == "LESS_THAN":
            parts["below"] = below
            alpha = linked_node(below.inputs[0])
            parts["alpha"] = alpha if alpha is not None and alpha.type == "TEX_IMAGE" else None
            node = linked_node([socket for socket in node.inputs if socket.type == "SHADER"][0])
    if node is not None and node.type == "EMISSION":
        parts["emission"] = node
        picture = linked_node(node.inputs["Color"])
        parts["picture"] = picture if picture is not None and picture.type == "TEX_IMAGE" else None
    return parts


def half_of_the_movie(picture, width):
    """The offset of the half of a colour and alpha movie an Image Texture reads, 0.0 for the
    left and 0.5 for the right, when its vector is the UV with u kept within the picture's
    pixel centres, halved and offset. None for any other wiring."""
    combine = linked_node(picture.inputs["Vector"])
    if combine is None or combine.type != "COMBXYZ":
        return None
    scale = linked_node(combine.inputs["X"])
    separate = linked_node(combine.inputs["Y"])
    if scale is None or scale.type != "MATH" or scale.operation != "MULTIPLY_ADD" or separate is None or separate.type != "SEPXYZ":
        return None
    if combine.inputs["Y"].links[0].from_socket.name != "Y" or abs(scale.inputs[1].default_value - 0.5) > 1.0e-6:
        return None
    clamp = linked_node(scale.inputs[0])
    if clamp is None or clamp.type != "CLAMP" or linked_node(clamp.inputs["Value"]) != separate:
        return None
    if clamp.inputs["Value"].links[0].from_socket.name != "X":
        return None
    low, high = convert.picture_u_range(width)
    if abs(clamp.inputs["Min"].default_value - low) > 1.0e-6 or abs(clamp.inputs["Max"].default_value - high) > 1.0e-6:
        return None
    source = separate.inputs["Vector"].links
    if not source or source[0].from_node.type != "TEX_COORD" or source[0].from_socket.name != "UV":
        return None
    return scale.inputs[2].default_value


def check_movie_node(name, picture, texture):
    """An Image Texture plays the texture's movie, read as sRGB, in time with the plate."""
    image = picture.image
    check(Path(bpy.path.abspath(image.filepath)).resolve() == texture.path, f"{name} shows another movie")
    check(image.source == "MOVIE", f"{name}: the image is not a movie")
    check(image.colorspace_settings.name == "sRGB", f"{name}: the movie is not read as sRGB")
    user = picture.image_user
    check(user.frame_start == build_scene.PLATE_FIRST_FRAME, f"{name}: the movie starts on frame {user.frame_start}")
    check(user.frame_offset == 0 and not user.use_cyclic, f"{name}: the movie is offset or cycles")
    check(user.frame_duration == image.frame_duration, f"{name}: the movie plays {user.frame_duration} of its {image.frame_duration} frames")
    check(user.use_auto_refresh, f"{name}: the movie does not refresh with the frame")


def check_surface_material(obj, surface, texture, material):
    """A surface's material is an emission of the picture that only camera rays see, cut by a
    Less Than of the alpha half against the linearised cutoff when the movie has one, and by
    the back face when the surface is single sided. Returns the movie's image."""
    name = obj.name
    parts = surface_material_parts(material)
    emission, picture = parts["emission"], parts["picture"]
    check(picture is not None, f"{name}: the material is not an emission fed by an image texture")
    if picture is None:
        return None
    strength = emission.inputs["Strength"].links
    check(
        strength and strength[0].from_node.type == "LIGHT_PATH" and strength[0].from_socket.name == "Is Camera Ray",
        f"{name}: the emission's strength is not the light path's Is Camera Ray",
    )
    check(material.cycles.emission_sampling == "NONE", f"{name}: the emission is sampled as a light")
    check(parts["clear"], f"{name}: a mix's second shader is not the transparent one")
    check(parts["single_sided"] == (not surface.double_sided), f"{name}: the back face cut does not follow double sided")
    check(material.use_backface_culling == (not surface.double_sided), f"{name}: backface culling does not follow double sided")
    check_movie_node(name, picture, texture)

    cut = texture.layout == TEXTURE_LAYOUT_COLOR_ALPHA
    check((parts["below"] is not None) == cut, f"{name}: the material is cut or not against its texture's layout")
    if cut and parts["below"] is not None:
        alpha = parts["alpha"]
        check(alpha is not None, f"{name}: the cut does not read an image texture")
        threshold = parts["below"].inputs[1].default_value
        wanted = convert.srgb_to_linear(surface.alpha_cutoff)
        check(abs(threshold - wanted) < 1.0e-6, f"{name}: the cut is at {threshold:.5f}, not the linearised cutoff {wanted:.5f}")
        check(half_of_the_movie(picture, texture.width) == 0.0, f"{name}: the colour is not read from the movie's left half")
        if alpha is not None:
            check(alpha.image is picture.image, f"{name}: the colour and the alpha come from two images")
            check_movie_node(name, alpha, texture)
            check(half_of_the_movie(alpha, texture.width) == 0.5, f"{name}: the alpha is not read from the movie's right half")
            check(picture.image.size[0] == 2 * texture.width, f"{name}: the movie is {picture.image.size[0]} wide, not twice {texture.width}")
    else:
        source = picture.inputs["Vector"].links
        check(source and source[0].from_node.type == "TEX_COORD" and source[0].from_socket.name == "UV", f"{name}: the picture is not read through the UVs")
    return picture.image


GLB_COMPONENTS = {"VEC2": 2, "VEC3": 3}


def read_glb_mesh(path):
    """(positions, uvs) of the first primitive of a GLB's first mesh, read here from the file's
    own bytes: one (x, y, z) and one glTF (u, v) per vertex, both float."""
    data = Path(path).read_bytes()
    json_length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + json_length])
    binary = data[20 + json_length + 8 :]
    attributes = document["meshes"][0]["primitives"][0]["attributes"]

    def values(name):
        accessor = document["accessors"][attributes[name]]
        view = document["bufferViews"][accessor["bufferView"]]
        count = GLB_COMPONENTS[accessor["type"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", 4 * count)
        return [struct.unpack_from(f"<{count}f", binary, start + index * stride) for index in range(accessor["count"])]

    return values("POSITION"), values("TEXCOORD_0")


def check_surface_meshes(scene, shot, report, built):
    """Each surface's vertices stand where the shot's transform puts the vertices of its mesh
    file, read here apart from the importer, and carry the file's UVs with v turned up."""
    depsgraph = evaluated_at(scene, 1)
    worst = 0.0
    worst_uv = 0.0
    for surface, obj in zip(built, report.surfaces):
        positions, uvs = read_glb_mesh(surface.mesh_path)
        transform = Matrix(surface.local_to_world)
        matrix = obj.evaluated_get(depsgraph).matrix_world
        mesh = obj.data
        # The shot's value of each vertex, through the conversion the mesh checks use
        expected = [Vector(convert.point_to_blender(tuple(transform @ Vector(position)))) for position in positions]
        found = [matrix @ vertex.co for vertex in mesh.vertices]
        check(len(found) == len(expected), f"{obj.name} has {len(found)} vertices, and its file {len(expected)}")
        if not found:
            continue
        nearest = {}
        for index, point in enumerate(expected):
            distances = [(point - other).length for other in found]
            worst = max(worst, min(distances))
            nearest[distances.index(min(distances))] = index
        check(len(nearest) == len(expected), f"{obj.name}: two of the file's vertices land on one imported vertex")
        # The importer turns glTF's v, down from the top, into Blender's, up from the bottom
        uv_layer = mesh.uv_layers.active
        check(uv_layer is not None, f"{obj.name} has no UVs")
        if uv_layer is not None:
            for loop in mesh.loops:
                u, v = uvs[nearest.get(loop.vertex_index, 0)]
                worst_uv = max(worst_uv, (Vector(uv_layer.data[loop.index].uv) - Vector((u, 1.0 - v))).length)
    print(f"surface placement {scene.name}: {len(report.surfaces)} meshes, worst vertex {worst:.2e} m, worst UV {worst_uv:.2e}")
    check(worst < 1.0e-5, f"{scene.name}: a surface vertex is {worst:.2e} m off the shot's value")
    check(worst_uv < 1.0e-5, f"{scene.name}: a surface UV is {worst_uv:.2e} off its file's")


def check_surfaces_against_the_manifest(shot, report, built):
    """Every surface the manifest lists is built, or skipped with a warning that says why: it
    has no mesh, or its mesh file is missing."""
    manifest = json.loads((shot.folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    listed = [entry for entry in manifest.get("shapes", []) if isinstance(entry, dict) and entry.get("kind") == "surface"]
    names = {surface.name for surface in built}
    skipped = 0
    for entry in listed:
        name = entry.get("name")
        if name in names:
            continue
        skipped += 1
        warnings = [w for w in report.warnings if f"'{name}' is skipped" in w]
        check(warnings, f"the surface '{name}' is neither built nor skipped with a warning")
        if "mesh" not in entry:
            check(any("no mesh" in w for w in warnings), f"the surface '{name}' has no mesh, and its warning does not say so")
        else:
            check(any("missing" in w for w in warnings), f"the surface '{name}' names a mesh file the shot does not hold, and its warning does not say so")
        for warning in warnings:
            print(f"surface skipped: {warning}")
    check(len(listed) == len(built) + skipped, "the manifest lists one surface twice")
    print(f"surfaces of {shot.folder.name}: {len(listed)} listed, {len(built)} built, {skipped} skipped with a warning")


def check_surfaces(scene, shot, report, quad_materials):
    """Each surface whose mesh the shot holds is a mesh named after it, under an empty placed
    as the shot's meshes are, seen by every ray when it casts a shadow and by the camera alone
    when not, with a material that shows its picture cut out by its alpha, or a dark one
    without a picture. Returns the images its materials and the quads' play."""
    built = [surface for surface in shot.surfaces if surface.mesh_path.is_file()]
    check(len(report.surfaces) == len(built), f"{scene.name}: expected {len(built)} surfaces, found {len(report.surfaces)}")
    for warning in shot.warnings:
        check(warning in report.warnings, f"{scene.name}: the loader's warning '{warning}' was not reported")
    textures = {texture.name: texture for texture in shot.textures}
    catchers = {obj for root in report.mesh_roots for obj in root.children_recursive}
    images = {name: material_picture(material)[1].image for name, material in quad_materials.items()}
    depsgraph = evaluated_at(scene, 1)
    worst_root = 0.0

    for surface, obj in zip(built, report.surfaces):
        check(obj.type == "MESH" and scene.objects.get(obj.name) is obj, f"{scene.name}: {obj.name} is not a mesh of the scene")
        check(obj.name.startswith(surface.name), f"the surface '{surface.name}' is named '{obj.name}'")
        check(any(c.name.startswith(build_scene.COLLECTION_NAME) for c in obj.users_collection), f"{obj.name} is not in the shot's collection")
        check(not obj.is_shadow_catcher and obj not in catchers, f"{obj.name} is a shadow catcher or among the shot's meshes")
        seen = [getattr(obj, ray) for ray in build_scene.SHAPE_HIDDEN_FROM_RAYS]
        check(obj.visible_camera and not obj.hide_render, f"{obj.name} is not seen by the camera")
        if surface.casts_shadow:
            check(all(seen), f"{obj.name} casts a shadow and is hidden from some rays")
        else:
            check(not any(seen), f"{obj.name} casts no shadow and is seen by more than the camera")

        # The empty that places it holds the shot's transform as a mesh's does
        root = obj.parent
        check(root is not None and root.type == "EMPTY" and root.name.startswith(f"{surface.name} Root"), f"{obj.name} is not under its placing empty")
        if root is not None:
            found = root.evaluated_get(depsgraph).matrix_world
            wanted = Matrix(convert.mesh_matrix_to_blender(surface.local_to_world))
            worst_root = max(worst_root, max(abs(found[r][c] - wanted[r][c]) for r in range(4) for c in range(4)))

        check(len(obj.data.materials) == 1, f"{obj.name} has {len(obj.data.materials)} materials")
        material = obj.data.materials[0] if obj.data.materials else None
        if material is None:
            continue
        texture = textures.get(surface.texture) if surface.texture is not None else None
        if texture is not None and texture.path.is_file():
            check(material.name.startswith(surface.name), f"{obj.name}: the material is named '{material.name}'")
            image = check_surface_material(obj, surface, texture, material)
            if image is not None:
                # One image per texture in a scene, whichever shapes show it
                check(images.setdefault(texture.name, image) is image, f"{obj.name} plays an image of its own of the texture '{texture.name}'")
            if texture.layout != TEXTURE_LAYOUT_COLOR_ALPHA:
                check(any(f"'{surface.name}'" in info and "has no alpha" in info for info in report.infos), f"{obj.name}: no info says its picture is not cut")
            print(f"surface {obj.name}: plays {texture.name}, cutoff {surface.alpha_cutoff}, casts shadow {surface.casts_shadow}, double sided {surface.double_sided}")
        else:
            check(material.name.startswith(build_scene.NO_PICTURE_MATERIAL_NAME), f"{obj.name} has a picture it should not")
            if texture is None:
                check(any(f"'{surface.name}' has no picture" in info for info in report.infos), f"{obj.name}: no info says it has no picture")
            else:
                check(any(f"'{surface.name}' is dark" in w and "missing" in w for w in report.warnings), f"{obj.name}: no warning says its movie is missing")

    print(f"surfaces {scene.name}: {len(report.surfaces)} meshes, worst placing matrix entry {worst_root:.2e}")
    check(worst_root < 1.0e-5, f"{scene.name}: a surface's placing empty is {worst_root:.2e} off its transform")
    if len(report.surfaces) == len(built):
        check_surface_meshes(scene, shot, report, built)
    check_surfaces_against_the_manifest(shot, report, built)
    return set(images.values())


def check_synthetic_surfaces(scene, shot, report):
    """The synthetic shot's surfaces are the cases the check is meant to see, and each mesh's
    vertices stand where the shot's transform puts the strip's, with the picture's UVs."""
    wanted = ["SHP_Character", "SHP_Poster", "SHP_Ghost", "SHP_Mannequin", "SHP_Hologram"]
    check([obj.name.split(" (")[0] for obj in report.surfaces] == wanted, f"{scene.name}: the synthetic surfaces are not all made, in order")
    check(any("'SHP_Hologram' names the texture" in w and "layout" in w for w in report.warnings), "the surface whose texture has an unknown layout gave no warning")
    hologram = report.surfaces[wanted.index("SHP_Hologram")] if len(report.surfaces) == len(wanted) else None
    check(
        hologram is not None and hologram.data.materials[0].name.startswith(build_scene.NO_PICTURE_MATERIAL_NAME),
        "the surface whose texture has an unknown layout is not dark",
    )
    absent = synthetic_shot.SURFACE_WITHOUT_MESH_FILE
    check(any(f"'{absent}' is skipped" in w and "missing" in w for w in report.warnings), "the surface whose mesh file is missing gave no warning")
    check(not any(obj.name.startswith(absent) for obj in scene.objects), "the surface whose mesh file is missing left an object in the scene")
    check(any("'SHP_Cloud' is skipped" in w for w in report.warnings), "the shape of an unknown kind beside the surfaces gave no warning")

    # The strip is the mesh the generator wrote, bent, and the picture faces the surface's +Z
    depsgraph = evaluated_at(scene, 1)
    strip = synthetic_shot.surface_vertices()
    for surface, obj in zip([s for s in shot.surfaces if s.mesh_path.is_file()], report.surfaces):
        positions, uvs = read_glb_mesh(surface.mesh_path)
        check(len(positions) == len(strip), f"{obj.name}: the file holds {len(positions)} vertices, not the strip's {len(strip)}")
        for (position, uv), found_position, found_uv in zip(strip, positions, uvs):
            check((Vector(position) - Vector(found_position)).length < 1.0e-6 and (Vector(uv) - Vector(found_uv)).length < 1.0e-6, f"{obj.name}: the file's mesh is not the strip")
        mesh = obj.data
        check(len(mesh.polygons) == 2 * (len(synthetic_shot.SURFACE_ROWS) - 1), f"{obj.name} does not have the strip's triangles")
        transform = Matrix(surface.local_to_world)
        matrix = obj.evaluated_get(depsgraph).matrix_world
        facing = Vector(convert.direction_to_blender(tuple(transform.to_3x3() @ Vector((0.0, 0.0, 1.0)))))
        normal = (matrix.to_3x3() @ mesh.polygons[0].normal).normalized()
        check(normal.dot(facing) > 0.9, f"{obj.name}: its first face looks along {tuple(round(c, 3) for c in normal)}, not the surface's +Z")


# The picture (u, v down from the top) the surface render is read at: where the alpha is
# nothing, whole (above and below the picture's middle), half, and nothing again
SURFACE_PROBE_CUT = (0.2, 0.75)
SURFACE_PROBE_OPAQUE_TOP = (0.45, 0.25)
SURFACE_PROBE_OPAQUE_BOTTOM = (0.45, 0.75)
SURFACE_PROBE_HALF = (0.675, 0.75)
SURFACE_PROBE_CUT_RIGHT = (0.83, 0.25)
# The catcher plane's place behind the surface, on the surface's local Z
SURFACE_CATCHER_Z = -0.5


def check_surface_render(shot, work_dir):
    """Renders the cut out surface alone before a shadow catcher under one sun, and reads the
    picture and the shadow back.

    Everything is laid out in the surface's own space: the camera looks down the surface's -Z
    from in front, the catcher is the plane at SURFACE_CATCHER_Z behind it, and the sun shines
    along (1, 0, -1), so the shadow of a point lands on the catcher beside the surface, at
    (x + z - SURFACE_CATCHER_Z, y), where the camera sees it. The film is transparent and the
    world black, so a catcher pixel's alpha is its shadow and nothing else.
    """
    surface = shot.surfaces[0]
    check(surface.texture is not None and surface.casts_shadow and surface.double_sided, "the first synthetic surface is not the cut out one")
    place = Matrix(convert.shape_matrix_to_blender(surface.local_to_world))

    scene = bpy.data.scenes.new("surface check")
    # A render of a scene that is not the window's does not follow the frame the scene is set
    # to, and the check reads the movie's second frame
    window = bpy.context.window
    shown = window.scene
    window.scene = scene
    render = scene.render
    render.engine = "CYCLES"
    render.film_transparent = True
    render.use_compositing = False
    render.resolution_x, render.resolution_y, render.resolution_percentage = 160, 120, 100
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    render.image_settings.file_format = "OPEN_EXR"
    scene.world = None
    collection = bpy.data.collections.new("surface check")
    scene.collection.children.link(collection)

    camera_data = bpy.data.cameras.new("surface check")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 1.6
    camera = bpy.data.objects.new("surface check camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    in_front = place @ Matrix.Translation((0.25, 0.0, 2.0))
    behind = place @ Matrix.Translation((0.0, 0.0, -2.0)) @ Matrix.Rotation(math.pi, 4, "Y")

    sun_data = bpy.data.lights.new("surface check sun", "SUN")
    sun_data.energy = 3.0
    sun_data.angle = 0.0
    sun = bpy.data.objects.new("surface check sun", sun_data)
    scene.collection.objects.link(sun)
    # A sun shines down its own -Z, which this turn sends along the surface's (1, 0, -1)
    sun.matrix_world = place @ Matrix.Rotation(math.radians(-45.0), 4, "Y")

    catcher_mesh = bpy.data.meshes.new("surface check catcher")
    z = SURFACE_CATCHER_Z
    catcher_mesh.from_pydata([(-3.0, -3.0, z), (3.0, -3.0, z), (3.0, 3.0, z), (-3.0, 3.0, z)], [], [(0, 1, 2, 3)])
    catcher_mesh.materials.append(build_scene._catcher_material())
    catcher = bpy.data.objects.new("surface check catcher", catcher_mesh)
    scene.collection.objects.link(catcher)
    catcher.matrix_world = place
    catcher.is_shadow_catcher = True

    # (name, what the surface is built with)
    variants = [
        ("cutoff 0.25", dict()),
        ("cutoff 0.75", dict(alpha_cutoff=0.75)),
        ("cutoff 0", dict(alpha_cutoff=0.0)),
        ("no shadow", dict(casts_shadow=False)),
        ("single sided", dict(double_sided=False)),
    ]
    built = [dataclasses.replace(surface, name=f"surface check {name}", **members) for name, members in variants]
    report = build_scene.ImportReport()
    build_scene.add_surfaces(bpy.context, collection, dataclasses.replace(shot, surfaces=built), 0, report)
    check(len(report.surfaces) == len(variants), "the surface check's variants were not all built")
    objects = dict(zip((name for name, _ in variants), report.surfaces))
    played = {surface_material_parts(obj.data.materials[0])["picture"].image for obj in objects.values()}
    check(len(played) == 1, "the surfaces of one call do not share the movie's image")

    def read(pixels, width, height, local):
        """The mean rgba of the 3 by 3 pixels that show a point of the surface's space."""
        view = world_to_camera_view(scene, camera, place @ Vector(local))
        column, row = int(view.x * width), int(view.y * height)
        total = [0.0, 0.0, 0.0, 0.0]
        for y in range(row - 1, row + 2):
            for x in range(column - 1, column + 2):
                offset = 4 * (y * width + x)
                for channel in range(4):
                    total[channel] += pixels[offset + channel] / 9.0
        return total

    def shadow_of(local):
        x, y, z = local
        return (x + z - SURFACE_CATCHER_Z, y, SURFACE_CATCHER_Z)

    def shoot(name, frame_index=0, from_behind=False):
        """Renders one variant alone. Returns a reader of the picture at a probe, and of its shadow."""
        for obj in objects.values():
            obj.hide_render = obj is not objects[name]
        catcher.hide_render = from_behind
        camera.matrix_world = behind if from_behind else in_front
        scene.frame_set(build_scene.PLATE_FIRST_FRAME + frame_index)
        bpy.context.view_layer.update()
        width, height, pixels = render_pixels(scene, Path(work_dir) / "surface.exr")

        def seen(probe):
            return read(pixels, width, height, synthetic_shot.surface_point(*probe))

        def shadow(probe):
            return read(pixels, width, height, shadow_of(synthetic_shot.surface_point(*probe)))[3]

        return seen, shadow

    def expect_picture(label, rgba, frame_index, probe):
        expected = texture_color(frame_index, probe[0], 1.0 - probe[1])
        print(f"surface render, {label} at uv {probe}: rgba {tuple(round(c, 3) for c in rgba)}, expected {expected}")
        check(rgba[3] > 0.98, f"surface render, {label}: the surface is not opaque at uv {probe}")
        check(max(abs(a - b) for a, b in zip(rgba[:3], expected)) < 0.15, f"surface render, {label}: uv {probe} shows {tuple(round(c, 3) for c in rgba[:3])}, not {expected}")

    def expect_clear(label, rgba, probe):
        print(f"surface render, {label} at uv {probe}: rgba {tuple(round(c, 3) for c in rgba)}, expected nothing")
        check(rgba[3] < 0.02 and max(rgba[:3]) < 0.02, f"surface render, {label}: the background does not show at uv {probe}")

    def expect_shadow(label, alpha, probe, cast):
        print(f"surface render, {label}: the catcher's alpha under uv {probe} is {alpha:.3f}, expected {'a shadow' if cast else 'none'}")
        check(alpha > 0.9 if cast else alpha < 0.02, f"surface render, {label}: the catcher under uv {probe} has alpha {alpha:.3f}")

    opaque = (SURFACE_PROBE_OPAQUE_TOP, SURFACE_PROBE_OPAQUE_BOTTOM)
    cut = (SURFACE_PROBE_CUT, SURFACE_PROBE_CUT_RIGHT)
    try:
        # A cutoff under the band's alpha: the band is there and casts a shadow. The movie's
        # second frame is on the scene's second.
        for frame_index in (0, 1):
            label = f"cutoff 0.25, frame {build_scene.PLATE_FIRST_FRAME + frame_index}"
            seen, shadow = shoot("cutoff 0.25", frame_index)
            for probe in opaque + (SURFACE_PROBE_HALF,):
                expect_picture(label, seen(probe), frame_index, probe)
                expect_shadow(label, shadow(probe), probe, True)
            for probe in cut:
                expect_clear(label, seen(probe), probe)
                expect_shadow(label, shadow(probe), probe, False)

        # A cutoff over the band's alpha: the band is gone, and so is its shadow
        seen, shadow = shoot("cutoff 0.75")
        for probe in opaque:
            expect_picture("cutoff 0.75", seen(probe), 0, probe)
            expect_shadow("cutoff 0.75", shadow(probe), probe, True)
        for probe in cut + (SURFACE_PROBE_HALF,):
            expect_clear("cutoff 0.75", seen(probe), probe)
            expect_shadow("cutoff 0.75", shadow(probe), probe, False)

        # A cutoff of 0 cuts nothing: the colour shows where the alpha is 0, and shadows too
        seen, shadow = shoot("cutoff 0")
        for probe in opaque + cut + (SURFACE_PROBE_HALF,):
            expect_picture("cutoff 0", seen(probe), 0, probe)
            expect_shadow("cutoff 0", shadow(probe), probe, True)

        # A surface that casts no shadow shows the same picture and leaves the catcher alone
        seen, shadow = shoot("no shadow")
        for probe in opaque + (SURFACE_PROBE_HALF,):
            expect_picture("no shadow", seen(probe), 0, probe)
            expect_shadow("no shadow", shadow(probe), probe, False)
        expect_clear("no shadow", seen(SURFACE_PROBE_CUT), SURFACE_PROBE_CUT)

        # From behind, a double sided surface shows its picture and a single sided one nothing
        seen, _ = shoot("cutoff 0.25", from_behind=True)
        expect_picture("double sided from behind", seen(SURFACE_PROBE_OPAQUE_TOP), 0, SURFACE_PROBE_OPAQUE_TOP)
        expect_clear("double sided from behind", seen(SURFACE_PROBE_CUT), SURFACE_PROBE_CUT)
        seen, _ = shoot("single sided", from_behind=True)
        expect_clear("single sided from behind", seen(SURFACE_PROBE_OPAQUE_TOP), SURFACE_PROBE_OPAQUE_TOP)
        seen, shadow = shoot("single sided")
        expect_picture("single sided from in front", seen(SURFACE_PROBE_OPAQUE_TOP), 0, SURFACE_PROBE_OPAQUE_TOP)
        # The sun is in front too, so its shadow rays meet the surface from behind
        expect_shadow("single sided from in front", shadow(SURFACE_PROBE_OPAQUE_TOP), SURFACE_PROBE_OPAQUE_TOP, True)

        check_surface_gives_no_light(scene, place, objects["cutoff 0"], catcher, sun, read, work_dir)
        check_surface_edge_columns(scene, collection, shot, surface, camera, in_front, objects, read, work_dir)
    finally:
        window.scene = shown
        bpy.data.scenes.remove(scene)


# The point of the plane behind the surface, in the surface's space, whose light is read: at
# the surface's side, where the camera in front sees it past the surface's edge
SURFACE_LIGHT_PROBE = (0.45, 0.0, SURFACE_CATCHER_Z)


def check_surface_gives_no_light(scene, place, obj, plane, sun, read, work_dir):
    """A surface lights nothing: under a uniform world alone, a white diffuse plane behind it
    is as bright with the surface's picture as with the picture black.

    The surface is the one that cuts nothing, so it hides the same of the world from the plane
    in every render, and only what it emits can differ. A third render, of the same surface
    emitting to every ray, must differ, or the point would not show a surface that gave light.
    """
    material = obj.data.materials[0]
    parts = surface_material_parts(material)
    emission = parts["emission"]
    tree = material.node_tree
    color_link = emission.inputs["Color"].links[0]
    color_from = color_link.from_socket
    strength_from = emission.inputs["Strength"].links[0].from_socket

    world = bpy.data.worlds.new("surface check world")
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = 1.0
    diffuse = bpy.data.materials.new("surface check diffuse")
    shader = next(node for node in diffuse.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    shader.inputs["Roughness"].default_value = 1.0
    catcher_material = plane.data.materials[0]
    samples = scene.cycles.samples

    def shoot(label):
        width, height, pixels = render_pixels(scene, Path(work_dir) / "surface_light.exr")
        rgb = read(pixels, width, height, SURFACE_LIGHT_PROBE)[:3]
        print(f"surface render, no light: the plane beside the surface reads {tuple(round(c, 4) for c in rgb)} {label}")
        return rgb

    try:
        for other in scene.objects:
            if other.type == "MESH" and other is not plane:
                other.hide_render = other is not obj
        plane.hide_render = False
        plane.is_shadow_catcher = False
        plane.data.materials[0] = diffuse
        sun.hide_render = True
        scene.world = world
        # The same seed in each render, so a surface that gives no light leaves the noise alone
        scene.cycles.samples = 64
        scene.frame_set(build_scene.PLATE_FIRST_FRAME)
        bpy.context.view_layer.update()
        bright = shoot("with the picture")
        tree.links.remove(emission.inputs["Color"].links[0])
        emission.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        dark = shoot("with the picture black")
        tree.links.new(color_from, emission.inputs["Color"])
        tree.links.remove(emission.inputs["Strength"].links[0])
        emission.inputs["Strength"].default_value = 1.0
        lighting = shoot("with the picture lighting every ray")
        worst = max(abs(a - b) for a, b in zip(bright, dark))
        control = max(abs(a - b) for a, b in zip(lighting, dark))
        check(min(dark) > 0.1, "surface render, no light: the world does not light the plane beside the surface")
        check(worst < 1.0e-3, f"surface render, no light: the picture changes the plane beside the surface by {worst:.4f}")
        check(control > 20.0 * max(worst, 1.0e-4), f"surface render, no light: a surface that lights every ray changes the plane by {control:.4f} only, so the point would not show one")
    finally:
        if not emission.inputs["Color"].links:
            tree.links.new(color_from, emission.inputs["Color"])
        if not emission.inputs["Strength"].links:
            tree.links.new(strength_from, emission.inputs["Strength"])
        plane.data.materials[0] = catcher_material
        plane.is_shadow_catcher = True
        sun.hide_render = False
        scene.world = None
        scene.cycles.samples = samples
        bpy.data.worlds.remove(world)
        bpy.data.materials.remove(diffuse)


# How far inside the picture's edge its edge columns are read, in pixels of the picture
SURFACE_EDGE_INSET = 0.1
# The local half width and half height of the flat mesh that shows the whole picture
SURFACE_EDGE_HALF_SIZE = (0.5, 0.3)


def check_surface_edge_columns(scene, collection, shot, surface, camera, in_front, objects, read, work_dir):
    """A mesh that spans the picture from u 0 to 1 reads its edge columns clean of the movie's
    other half.

    The movie holds the colour's last column against the alpha's first. Read without the
    clamp to the picture's pixel centres, the colour at u 1 would take in the alpha's black,
    and the alpha at u 0 the colour's last column. So a tenth of a pixel inside the right edge,
    a surface that cuts nothing must show the last column's colour whole, and as far inside
    the left edge, where the alpha is nothing, a surface with a low cutoff must show nothing.
    """
    half_x, half_y = SURFACE_EDGE_HALF_SIZE
    path = Path(work_dir) / "surface_edges.glb"
    synthetic_shot._write_glb(
        path,
        [(-half_x, -half_y, 0.0), (half_x, -half_y, 0.0), (-half_x, half_y, 0.0), (half_x, half_y, 0.0)],
        [0, 1, 3, 0, 3, 2],
        [(0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)],
        name="edges",
    )
    # (name, cutoff): one that cuts nothing, and one that cuts all but a trace of alpha
    variants = [("edge cutoff 0", 0.0), ("edge cutoff 0.1", 0.1)]
    built = [
        dataclasses.replace(surface, name=f"surface check {name}", mesh_path=path, alpha_cutoff=cutoff)
        for name, cutoff in variants
    ]
    report = build_scene.ImportReport()
    build_scene.add_surfaces(bpy.context, collection, dataclasses.replace(shot, surfaces=built), 0, report)
    check(len(report.surfaces) == len(variants), "the edge check's surfaces were not both built")
    if len(report.surfaces) != len(variants):
        return
    edges = dict(zip((name for name, _ in variants), report.surfaces))
    texture = next(texture for texture in shot.textures if texture.name == surface.texture)
    inset = SURFACE_EDGE_INSET / texture.width
    ortho_scale = camera.data.ortho_scale
    place = Matrix(convert.shape_matrix_to_blender(surface.local_to_world))
    # The picture's upper half, where the synthetic picture's right edge is its top colour
    y = 0.5 * half_y

    def shoot(name, u):
        for obj in scene.objects:
            if obj.type == "MESH":
                obj.hide_render = obj is not edges[name]
        x = -half_x + 2.0 * half_x * u
        # Close on the edge: a picture pixel is some forty render pixels wide
        camera.data.ortho_scale = 4.0 * 2.0 * half_x / texture.width
        camera.matrix_world = place @ Matrix.Translation((x, y, 2.0))
        scene.frame_set(build_scene.PLATE_FIRST_FRAME)
        bpy.context.view_layer.update()
        width, height, pixels = render_pixels(scene, Path(work_dir) / "surface_edges.exr")
        rgba = read(pixels, width, height, (x, y, 0.0))
        print(f"surface render, {name} at u {u:.5f}: rgba {tuple(round(c, 3) for c in rgba)}")
        return rgba

    try:
        expected = texture_color(0, 1.0 - inset, 0.75)
        rgba = shoot("edge cutoff 0", 1.0 - inset)
        check(rgba[3] > 0.98, "surface render, last column: the surface that cuts nothing is not opaque")
        check(
            max(abs(a - b) for a, b in zip(rgba[:3], expected)) < 0.05,
            f"surface render, last column: the colour is {tuple(round(c, 3) for c in rgba[:3])}, not {expected}, so the alpha half bleeds into it",
        )
        check(synthetic_shot.surface_alpha(inset) == 0.0, "the synthetic picture's alpha is not nothing at its first column")
        rgba = shoot("edge cutoff 0.1", inset)
        check(
            rgba[3] < 0.02 and max(rgba[:3]) < 0.02,
            f"surface render, first column: the surface shows {tuple(round(c, 3) for c in rgba)} where its alpha is nothing, so the colour half bleeds into the alpha",
        )
    finally:
        camera.data.ortho_scale = ortho_scale
        camera.matrix_world = in_front
        for obj in objects.values():
            obj.hide_render = False


def check_surface_without_a_mesh_object(shot, work_dir):
    """A surface whose glTF file holds no mesh is skipped with a warning, and nothing the file
    brought in stays behind."""
    path = Path(work_dir) / "surface_without_mesh.glb"
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "lens", "camera": 0}],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 0.8, "znear": 0.1}}],
    }
    text = json.dumps(document).encode("utf-8")
    text += b" " * ((4 - len(text) % 4) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text)) + struct.pack("<II", len(text), 0x4E4F534A) + text)

    collection = bpy.data.collections.new("surface without mesh check")
    bpy.context.scene.collection.children.link(collection)
    kinds = ("objects", "meshes", "materials", "cameras")
    before = {kind: set(getattr(bpy.data, kind)) for kind in kinds}
    surface = dataclasses.replace(shot.surfaces[0], name="SHP_Lens", mesh_path=path)
    report = build_scene.ImportReport()
    build_scene.add_surfaces(bpy.context, collection, dataclasses.replace(shot, surfaces=[surface]), 0, report)
    check(not report.surfaces, "a surface whose file holds no mesh was built")
    check(any("'SHP_Lens' is skipped" in w and "holds no mesh" in w for w in report.warnings), "a surface whose file holds no mesh gave no warning")
    for kind in kinds:
        left = [datablock.name for datablock in getattr(bpy.data, kind) if datablock not in before[kind]]
        check(not left, f"a surface whose file holds no mesh left the {kind} {left} behind")
    bpy.data.collections.remove(collection)


# MikanXR's surface test sender: eight bands of equal height down the picture, in the central
# half of its width, with nothing at the sides. The top band is white at an alpha byte of 128,
# and the rest are opaque.
TEST_CARD_BANDS = [
    (1.0, 1.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
]
TEST_CARD_TOP_ALPHA = 128.0 / 255.0
# The picture u the bands lie between
TEST_CARD_BANDS_U = (0.25, 0.75)
# Where a band is read across the banded part a mesh shows, tried in order, and where a side
# is read across the part of it a mesh shows, from the picture's edge inward
TEST_CARD_BAND_FRACTIONS = (0.5, 0.3, 0.7, 0.2, 0.8)
TEST_CARD_SIDE_FRACTION = 0.4
# The pixels across the render of the floor from above
FLOOR_RENDER_SIZE = 256


def surface_point_at(obj, positions, uvs, u, v_down):
    """The world point of a surface that shows the picture at (u, v), v down from the top,
    taken from its mesh file's own vertices. The mesh must be a flat strip whose UVs run
    with its local X and Y."""
    low = min(range(len(uvs)), key=lambda index: (uvs[index][0], -uvs[index][1]))
    high = max(range(len(uvs)), key=lambda index: (uvs[index][0], -uvs[index][1]))
    (u0, v0), (u1, v1) = uvs[low], uvs[high]
    a, b = Vector(positions[low]), Vector(positions[high])
    local = Vector((a.x + (b.x - a.x) * (u - u0) / (u1 - u0), a.y + (b.y - a.y) * (v_down - v0) / (v1 - v0), a.z))
    # The importer has moved the file's vertices into Blender's axes under the object
    return obj.matrix_world @ Vector(convert.point_to_blender(tuple(local)))


def picture_u_at(obj, positions, uvs, world):
    """The picture u a world point of a flat surface shows, the inverse of surface_point_at."""
    low = min(range(len(uvs)), key=lambda index: uvs[index][0])
    high = max(range(len(uvs)), key=lambda index: uvs[index][0])
    local = obj.matrix_world.inverted() @ world
    return uvs[low][0] + (uvs[high][0] - uvs[low][0]) * (local.x - positions[low][0]) / (positions[high][0] - positions[low][0])


def test_card_regions(uvs):
    """What of the test card a mesh shows, from its file's UVs: the picture u its bands are
    read at, the u its sides are read at, and the bands its v range holds the middle of."""
    us = [uv[0] for uv in uvs]
    vs = [uv[1] for uv in uvs]
    low, high = max(min(us), TEST_CARD_BANDS_U[0]), min(max(us), TEST_CARD_BANDS_U[1])
    band_us = [low + (high - low) * fraction for fraction in TEST_CARD_BAND_FRACTIONS] if high - low > 1.0e-3 else []
    side_us = []
    if TEST_CARD_BANDS_U[0] - min(us) > 1.0e-3:
        side_us.append(min(us) + (min(max(us), TEST_CARD_BANDS_U[0]) - min(us)) * TEST_CARD_SIDE_FRACTION)
    if max(us) - TEST_CARD_BANDS_U[1] > 1.0e-3:
        side_us.append(max(us) - (max(us) - max(min(us), TEST_CARD_BANDS_U[1])) * TEST_CARD_SIDE_FRACTION)
    bands = [band for band in range(len(TEST_CARD_BANDS)) if min(vs) < (band + 0.5) / len(TEST_CARD_BANDS) < max(vs)]
    return band_us, side_us, bands


def check_surface_test_card(scene, shot, report, work_dir, frame_index=None, blank=()):
    """For a take whose surfaces show the surface test sender: renders the scene on one frame
    through the shot's camera and reads each surface's bands back, then renders a shadow
    catcher on the stage floor from above, under the first lit spot light alone, and reads
    its shadow, with the shot's other lights hidden. When every spot light is dark on that
    frame, a light of the check's own stands where the first one is. A shot with no spot
    light has no shadow read, and the check says so.

    frame_index is the plate frame to read, the middle one when None. blank names the shapes
    whose movie holds no picture on that frame, a sender that had not started yet: such a
    surface must show nothing anywhere and shade nothing.

    The picture must show each band's colour between a quarter and three quarters of the
    picture's width, top band first, so it is not upside down, with the top band kept or cut
    as the live rule has it (alpha under the cutoff is cut, on the byte's own value), and
    nothing at the sides. The floor must be in shadow under the bands and not under the sides.
    Where the bands and the sides lie on a surface comes from its mesh file's UVs, so a mesh
    cropped to a part of the picture is held to that part. The sender's picture is the same
    mirrored, so a mesh of the whole picture cannot tell a mirrored one. A mesh cropped to one
    side can: mirrored, its bands and its side change places.
    """
    surfaces = [(surface, obj) for surface, obj in zip([s for s in shot.surfaces if s.mesh_path.is_file()], report.surfaces)]
    check(surfaces, f"{scene.name}: the take has no surface to read the test card from")
    if not surfaces:
        return
    unknown = set(blank) - {surface.name for surface, _ in surfaces}
    check(not unknown, f"{scene.name}: no built surface is named {sorted(unknown)}")
    frame_index = shot.frame_count // 2 if frame_index is None else frame_index
    check(0 <= frame_index < shot.frame_count, f"{scene.name}: the shot has no plate frame {frame_index}")
    if not 0 <= frame_index < shot.frame_count:
        return
    window = bpy.context.window
    shown = window.scene
    window.scene = scene
    render = scene.render
    saved = (
        render.resolution_x, render.resolution_y, render.resolution_percentage, render.pixel_aspect_x,
        render.pixel_aspect_y, render.use_compositing, render.film_transparent, scene.cycles.samples, scene.camera,
        scene.view_layers[0].cycles.use_pass_shadow_catcher,
    )
    # Only what the import made is in the picture
    others = [obj for obj in scene.objects if not any(c.name.startswith(build_scene.COLLECTION_NAME) for c in obj.users_collection)]
    hidden = {obj: (obj.hide_render, obj.hide_viewport) for obj in others}
    for obj in others:
        obj.hide_render = obj.hide_viewport = True
    world = scene.world
    render.use_compositing = False
    render.film_transparent = True
    scene.view_layers[0].cycles.use_pass_shadow_catcher = False
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "OPEN_EXR"
    made = []

    def read(pixels, width, height, view):
        column, row = int(view.x * width), int(view.y * height)
        if not (1 <= column < width - 1 and 1 <= row < height - 1):
            return None
        total = [0.0, 0.0, 0.0, 0.0]
        for y in range(row - 1, row + 2):
            for x in range(column - 1, column + 2):
                offset = 4 * (y * width + x)
                for channel in range(4):
                    total[channel] += pixels[offset + channel] / 9.0
        return total

    try:
        number = frame_numbers(shot, report.plate_rate)[frame_index]
        scene.frame_set(number)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(depsgraph)
        eye = camera.matrix_world.translation
        files = {obj: read_glb_mesh(surface.mesh_path) for surface, obj in surfaces}
        regions = {obj: test_card_regions(files[obj][1]) for _, obj in surfaces}
        shows = {obj: surface.name not in blank for surface, obj in surfaces}

        def pixel_of(view, width, height):
            """The pixel a view point is read at, counted from the picture's top left."""
            return int(view.x * width), height - 1 - int(view.y * height)

        def alone_in_view(obj, point, clear_behind):
            """Whether the camera's ray to the point meets this surface first and, for a side,
            nothing after it."""
            direction = (point - eye).normalized()
            hit, location, _, _, first, _ = scene.ray_cast(depsgraph, eye, direction)
            if not hit or first.original is not obj:
                return False
            if not clear_behind:
                return True
            return not scene.ray_cast(depsgraph, location + direction * 1.0e-3, direction)[0]

        # The picture, through the shot's camera
        width, height, pixels = render_pixels(scene, Path(work_dir) / "test_card.exr")
        for surface, obj in surfaces:
            positions, uvs = files[obj]
            band_us, side_us, bands = regions[obj]
            bands_read = 0
            sides_read = 0
            for band in bands:
                color = TEST_CARD_BANDS[band]
                v = (band + 0.5) / len(TEST_CARD_BANDS)
                # The live rule cuts an alpha under the cutoff, on the byte's own value
                kept = shows[obj] and (band > 0 or TEST_CARD_TOP_ALPHA >= surface.alpha_cutoff)
                for u in band_us:
                    point = surface_point_at(obj, positions, uvs, u, v)
                    view = world_to_camera_view(scene, camera, point)
                    rgba = read(pixels, width, height, view)
                    if rgba is None or not alone_in_view(obj, point, clear_behind=not kept):
                        continue
                    bands_read += 1
                    print(f"test card {obj.name} plate frame {frame_index}, band {band} at u {u:.3f}, pixel {pixel_of(view, width, height)}: rgba {tuple(round(c, 3) for c in rgba)}, expected {color if kept else 'nothing'}")
                    if kept:
                        check(rgba[3] > 0.98, f"test card {obj.name}: band {band} is not opaque")
                        check(max(abs(a - b) for a, b in zip(rgba[:3], color)) < 0.15, f"test card {obj.name}: band {band} shows {tuple(round(c, 3) for c in rgba[:3])}, not {color}")
                    else:
                        check(rgba[3] < 0.02 and max(rgba[:3]) < 0.02, f"test card {obj.name}: band {band} shows {tuple(round(c, 3) for c in rgba)}, and should show nothing")
                    break
                for u in side_us:
                    point = surface_point_at(obj, positions, uvs, u, v)
                    view = world_to_camera_view(scene, camera, point)
                    rgba = read(pixels, width, height, view)
                    if rgba is None or not alone_in_view(obj, point, clear_behind=True):
                        continue
                    sides_read += 1
                    print(f"test card {obj.name} plate frame {frame_index}, side of band {band} at u {u:.3f}, pixel {pixel_of(view, width, height)}: rgba {tuple(round(c, 3) for c in rgba)}, expected nothing")
                    check(rgba[3] < 0.02 and max(rgba[:3]) < 0.02, f"test card {obj.name}: the side at u {u:.3f} of band {band} shows {tuple(round(c, 3) for c in rgba)}")
            us = [uv[0] for uv in uvs]
            print(
                f"test card {obj.name}: mesh u {min(us):.3f} to {max(us):.3f}, {'no picture yet, ' if not shows[obj] else ''}"
                f"{bands_read} bands and {sides_read} side points read, cutoff {surface.alpha_cutoff}, top band alpha {TEST_CARD_TOP_ALPHA:.4f}"
            )
            if not shows[obj]:
                # A point of it is read only where nothing stands behind it, which may leave few
                check(bands_read + sides_read > 0, f"test card {obj.name}: no point of it is in the camera's view with nothing behind")
            elif band_us:
                check(bands_read >= len(bands) - 1, f"test card {obj.name}: only {bands_read} of its {len(bands)} bands are in the camera's view")
            if side_us and shows[obj]:
                check(sides_read > 0, f"test card {obj.name}: no side point is in the camera's view")
            check(band_us or side_us, f"test card {obj.name}: its mesh shows no part of the picture")

        # The shadow, on a catcher on the stage floor, Blender's z = 0, seen from above
        lit = [obj for obj in report.lights if obj.evaluated_get(depsgraph).data.energy > 0.0]
        if not report.lights:
            print(f"test card shadows {scene.name}: the shot has no spot light, so no shadow is read")
            return
        chosen = (lit or report.lights)[0]
        source = chosen.matrix_world.translation.copy()
        # The chosen light alone: the shot's others would light the floor under its shadow
        for obj in report.lights:
            if obj is not chosen:
                hidden.setdefault(obj, (obj.hide_render, obj.hide_viewport))
                obj.hide_render = True
        if not lit:
            # The take's lights are all dark on this frame, so the check's own light stands
            # where the first one is
            lamp_data = bpy.data.lights.new("test card lamp", "POINT")
            lamp_data.energy = 1000.0
            lamp_data.shadow_soft_size = 0.0
            lamp = bpy.data.objects.new("test card lamp", lamp_data)
            scene.collection.objects.link(lamp)
            lamp.location = source
            made.append(lamp)
            print(f"test card shadows {scene.name}: no spot light is lit on plate frame {frame_index}, so the check's own light stands at {report.lights[0].name}")

        def under_a_band(landing):
            """Whether the light's way to a floor point goes through the banded half of a surface."""
            direction = (source - landing).normalized()
            start = landing + direction * 1.0e-3
            for _ in range(8):
                hit, location, _, _, first, _ = scene.ray_cast(depsgraph, start, direction)
                if not hit or (location - landing).length > (source - landing).length:
                    return False
                found = first.original
                if shows.get(found) and TEST_CARD_BANDS_U[0] <= picture_u_at(found, *files[found], location) <= TEST_CARD_BANDS_U[1]:
                    return True
                start = location + direction * 1.0e-3
            return False

        probes = []
        for surface, obj in surfaces:
            positions, uvs = files[obj]
            band_us, side_us, bands = regions[obj]
            for band in set(bands) & {1, 4, 6}:
                for u, opaque in [(u, shows[obj]) for u in band_us[:1]] + [(side, False) for side in side_us]:
                    point = surface_point_at(obj, positions, uvs, u, (band + 0.5) / len(TEST_CARD_BANDS))
                    if source.z - point.z <= 1.0e-3:
                        continue
                    landing = source + (point - source) * (source.z / (source.z - point.z))
                    probes.append((obj, band, u, opaque, landing))
        check(probes, f"{scene.name}: the light is under the surfaces, so no shadow lands on the floor")
        if not probes:
            return
        reach = max(max(abs(landing.x), abs(landing.y)) for *_, landing in probes) + 1.0
        # A side's floor point in the shadow of another surface's bands says nothing, and
        # neither does one whose 3 by 3 pixels reach into it
        pixel = 2.0 * reach / FLOOR_RENDER_SIZE
        around = [Vector((x * 2.0 * pixel, y * 2.0 * pixel, 0.0)) for x in (-1, 0, 1) for y in (-1, 0, 1)]
        probes = [
            probe for probe in probes if probe[3] or not any(under_a_band(probe[4] + offset) for offset in around)
        ]
        floor_mesh = bpy.data.meshes.new("test card floor")
        size = reach + 2.0
        floor_mesh.from_pydata([(-size, -size, 0.0), (size, -size, 0.0), (size, size, 0.0), (-size, size, 0.0)], [], [(0, 1, 2, 3)])
        floor_mesh.materials.append(build_scene._catcher_material())
        floor = bpy.data.objects.new("test card floor", floor_mesh)
        scene.collection.objects.link(floor)
        floor.is_shadow_catcher = True
        above_data = bpy.data.cameras.new("test card above")
        above_data.type = "ORTHO"
        above_data.ortho_scale = 2.0 * reach
        above = bpy.data.objects.new("test card above", above_data)
        scene.collection.objects.link(above)
        above.location = (0.0, 0.0, source.z + 10.0)
        made.extend([floor, above])
        scene.camera = above
        # The light alone, so the shadow is its own: the world's light would soften it, and
        # spread the bands' shadow under the sides
        scene.world = None
        render.resolution_x = render.resolution_y = FLOOR_RENDER_SIZE
        render.resolution_percentage = 100
        render.pixel_aspect_x = render.pixel_aspect_y = 1.0
        bpy.context.view_layer.update()
        width, height, pixels = render_pixels(scene, Path(work_dir) / "test_card_floor.exr")
        shadows = {True: [], False: []}
        for obj, band, u, opaque, landing in probes:
            alpha = read(pixels, width, height, world_to_camera_view(scene, above, landing))[3]
            shadows[opaque].append(alpha)
            print(f"test card {obj.name}: the floor's alpha under band {band} at u {u:.3f} is {alpha:.3f}, expected {'a shadow' if opaque else 'none'}")
        check(shadows[True], f"{scene.name}: no band's shadow lands on the floor")
        check(shadows[False], f"{scene.name}: no floor point that should be lit is clear of the bands' shadows")
        if not (shadows[True] and shadows[False]):
            return
        check(min(shadows[True]) > 0.9, f"{scene.name}: the floor under a band has alpha {min(shadows[True]):.3f}")
        check(max(shadows[False]) < 0.05, f"{scene.name}: the floor under a side or a surface with no picture has alpha {max(shadows[False]):.3f}")
        print(
            f"test card shadows {scene.name} plate frame {frame_index}: under the bands {min(shadows[True]):.3f} to {max(shadows[True]):.3f}, "
            f"under the sides and the surfaces with no picture {min(shadows[False]):.3f} to {max(shadows[False]):.3f}"
        )
    finally:
        for obj in made:
            data = obj.data
            bpy.data.objects.remove(obj)
            bpy.data.batch_remove([data])
        for obj, (hide_render, hide_viewport) in hidden.items():
            obj.hide_render, obj.hide_viewport = hide_render, hide_viewport
        (
            render.resolution_x, render.resolution_y, render.resolution_percentage, render.pixel_aspect_x,
            render.pixel_aspect_y, render.use_compositing, render.film_transparent, scene.cycles.samples, scene.camera,
            scene.view_layers[0].cycles.use_pass_shadow_catcher,
        ) = saved
        scene.world = world
        scene.frame_set(1)
        window.scene = shown


def check_quad_of_a_color_alpha_movie(scene, shot):
    """A quad that shows a colour and alpha movie reads the colour half alone, uncut."""
    texture = next(texture for texture in shot.textures if texture.layout == TEXTURE_LAYOUT_COLOR_ALPHA)
    collection = bpy.data.collections.new("colour half check")
    scene.collection.children.link(collection)
    quad = dataclasses.replace(shot.shapes[0], name="colour half check", texture=texture.name)
    report = build_scene.ImportReport()
    build_scene.add_shapes(collection, dataclasses.replace(shot, shapes=[quad]), 0, report)
    material = report.shapes[0].data.materials[0]
    emission, picture = material_picture(material)
    check(picture is not None, "a quad of a colour and alpha movie is not an emission of an image texture")
    if picture is not None:
        check(half_of_the_movie(picture, texture.width) == 0.0, "a quad of a colour and alpha movie does not read the movie's left half")
        check(not any(node.type == "BSDF_TRANSPARENT" for node in material.node_tree.nodes), "a quad of a colour and alpha movie is cut")
    for obj in list(collection.objects):
        bpy.data.objects.remove(obj)
    bpy.data.materials.remove(material)
    bpy.data.collections.remove(collection)


def check_texture_frame_count_warnings(scene, shot):
    """A movie whose frame count is not the shot's, nor the plate's, is reported."""
    collection = bpy.data.collections.new("frame count check")
    scene.collection.children.link(collection)
    texture = dataclasses.replace(shot.textures[0], frame_count=shot.textures[0].frame_count + 3)
    quad = dataclasses.replace(shot.shapes[0], name="frame count check")
    report = build_scene.ImportReport()
    build_scene.add_shapes(collection, dataclasses.replace(shot, textures=[texture], shapes=[quad]), 99, report)
    for warning in report.warnings:
        print(f"texture warning: {warning}")
    check(any("the shot says it has" in w for w in report.warnings), "a movie of another length than the shot says gave no warning")
    check(any("the plate has 99" in w for w in report.warnings), "a movie of another length than the plate gave no warning")
    for obj in list(collection.objects):
        material = obj.data.materials[0]
        bpy.data.objects.remove(obj)
        bpy.data.materials.remove(material)
    bpy.data.collections.remove(collection)


def light_at(scene, obj, number, subframe=0.0):
    """The light's evaluated (colour, power) on a scene frame. The scene need not be the context's."""
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        scene.frame_set(number, subframe=subframe)
        data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return tuple(data.color), data.energy


def light_values(light, rgb):
    return convert.light_color_and_watts(*rgb, light.max_wattage, light.lumens_per_watt, light.cone_angle_degrees)


def check_light_cone(obj, light):
    """The spot's cone is the light's, within what a Blender spot takes, full inside 0.8 of it,
    and EEVEE's distance is the light's range, or off for a light with no range."""
    data = obj.data
    cone_angle = min(max(light.cone_angle_degrees, convert.SPOT_MIN_ANGLE_DEGREES), convert.SPOT_MAX_ANGLE_DEGREES)
    check(abs(math.degrees(data.spot_size) - cone_angle) < 1.0e-3, f"{obj.name}: the cone is {math.degrees(data.spot_size):.3f} degrees, not {cone_angle}")
    cos_half = math.cos(data.spot_size / 2.0)
    inner = math.degrees(math.acos(cos_half + (1.0 - cos_half) * data.spot_blend)) * 2.0
    check(abs(inner - 0.8 * cone_angle) < 1.0e-2, f"{obj.name}: the inner cone is {inner:.3f} degrees, not 0.8 of {cone_angle}")
    if light.cone_range_meters > 0.0:
        check(data.use_custom_distance and abs(data.cutoff_distance - light.cone_range_meters) < 1.0e-6, f"{obj.name}: the custom distance is not the cone's range")
    else:
        check(not data.use_custom_distance, f"{obj.name} has no range and a custom distance")


def check_lights(scene, shot, report):
    """Each spot light stands at its transform's origin and shines along the transform's -Z,
    with its cone, and shows on every scene frame the colour and power of the latest key
    whose plate frame the camera is keyed on by then, held and never eased."""
    check(len(report.lights) == len(shot.lights), f"{scene.name}: expected {len(shot.lights)} lights, found {len(report.lights)}")
    for warning in shot.warnings:
        check(warning in report.warnings, f"{scene.name}: the loader's warning '{warning}' was not reported")
    worst_place = 0.0
    worst_aim = 0.0
    frames_checked = 0
    # The frame the camera is keyed on for each plate frame, at the rate the import keyed at
    numbers = frame_numbers(shot, report.plate_rate)

    for light, obj in zip(shot.lights, report.lights):
        check(obj.type == "LIGHT" and obj.data.type == "SPOT", f"{obj.name} is not a spot light")
        check(scene.objects.get(obj.name) is obj, f"{scene.name}: {obj.name} is not in the scene")
        check(any(c.name.startswith(build_scene.COLLECTION_NAME) for c in obj.users_collection), f"{obj.name} is not in the shot's collection")
        check(obj.name.startswith(light.name), f"the light '{light.name}' is named '{obj.name}'")
        check(not obj.hide_render, f"{obj.name} is hidden from the render")

        # The place and the aim. A Blender spot shines down its own -Z.
        transform = light.local_to_world
        mikan_origin = tuple(transform[row][3] for row in range(3))
        mikan_direction = Vector(tuple(-transform[row][2] for row in range(3))).normalized()
        matrix = obj.evaluated_get(evaluated_at(scene, 1)).matrix_world
        worst_place = max(worst_place, (matrix.translation - Vector(convert.point_to_blender(mikan_origin))).length)
        # A direction, so its length is taken out, as the shot's is: a file's rotation column
        # can be off unit length (by 1.0e-5 in one real take), and that is not an aim error
        aim = -Vector((matrix[0][2], matrix[1][2], matrix[2][2])).normalized()
        worst_aim = max(worst_aim, (aim - Vector(convert.direction_to_blender(tuple(mikan_direction)))).length)

        # The cone
        data = obj.data
        check_light_cone(obj, light)
        check(data.use_shadow, f"{obj.name} casts no shadow")

        # The colour and the power, on every frame of the scene: under the latest key whose
        # plate frame the camera has reached
        expected = None
        by_frame = {numbers[min(frame, len(numbers) - 1)]: (red, green, blue) for frame, red, green, blue in light.keys}
        if min(by_frame) != scene.frame_start:
            # With no key on the first frame there is nothing to hold the frames before it to
            check(False, f"{obj.name}: the first key is not on the scene's first frame")
            return
        for number in range(scene.frame_start, scene.frame_end + 1):
            if number in by_frame:
                expected = light_values(light, by_frame[number])
                if number > scene.frame_start:
                    # Half a frame before a key the light still shows the key before it
                    color, energy = light_at(scene, obj, number - 1, subframe=0.5)
                    check(
                        max(abs(a - b) for a, b in zip(color, held[0])) < 1.0e-5 and same_power(energy, held[1]),
                        f"{obj.name}: the light eases into its key on frame {number}",
                    )
            held = expected
            color, energy = light_at(scene, obj, number)
            check(
                max(abs(a - b) for a, b in zip(color, expected[0])) < 1.0e-5,
                f"{obj.name} frame {number}: the colour is {tuple(round(c, 4) for c in color)}, not {tuple(round(c, 4) for c in expected[0])}",
            )
            check(same_power(energy, expected[1]), f"{obj.name} frame {number}: the power is {energy:.6f} W, not {expected[1]:.6f} W")
            frames_checked += 1
        first_color, first_watts = light_values(light, light.keys[0][1:])
        dark = all(max(key[1:]) == 0 for key in light.keys)
        if dark:
            check(data.energy == 0.0, f"{obj.name} is dark for the whole shot and has power")
        print(
            f"light {obj.name}: cone {math.degrees(data.spot_size):.1f} degrees, blend {data.spot_blend:.4f}, "
            f"{len(light.keys)} keys, first {tuple(round(c, 3) for c in first_color)} at {first_watts:.5f} W"
            + (", dark for the whole shot" if dark else "")
        )

    scene.frame_set(1)
    print(
        f"lights {scene.name}: {len(report.lights)} spot lights, worst place {worst_place:.2e} m, "
        f"worst aim {worst_aim:.2e}, {frames_checked} keyed frames compared"
    )
    check(worst_place < 1.0e-5, f"{scene.name}: a light is {worst_place:.2e} m off its place")
    check(worst_aim < AIM_TOLERANCE, f"{scene.name}: a light's -Z is {worst_aim:.2e} off its direction")


def check_light_keys_follow_the_camera(scene, shot):
    """On a take whose plate holds a frame, a light's key is on the frame the camera is keyed
    on for the key's plate frame, not on the plate frame's own number. A key past the shot's
    last plate frame is put on the last frame and reported once."""
    rate = scene.render.fps / scene.render.fps_base
    period = 1.0e6 / rate
    # The plate holds its second frame for two frames more
    frames = [
        dataclasses.replace(frame, time_us=frame.time_us + (round(2 * period) if index >= 2 else 0))
        for index, frame in enumerate(shot.frames)
    ]
    count = len(frames)
    light = dataclasses.replace(
        shot.lights[0],
        name="held plate check",
        keys=[(0, 255, 0, 0), (2, 0, 255, 0), (3, 0, 0, 255), (count + 4, 255, 255, 255), (count + 9, 0, 128, 128)],
    )
    held_shot = dataclasses.replace(shot, frames=frames, lights=[light])
    numbers = frame_numbers(held_shot, rate)
    check(numbers[2] == 5 and numbers[3] == 6, f"the held plate's frames are {numbers}, so the check cannot tell the two rules apart")

    collection = bpy.data.collections.new("held plate check")
    scene.collection.children.link(collection)
    report = build_scene.ImportReport()
    build_scene.add_lights(collection, held_shot, rate, report)
    for warning in report.warnings:
        print(f"light warning: {warning}")
    past = [w for w in report.warnings if "'held plate check'" in w and "past the shot's" in w]
    check(len(past) == 1 and "2 key(s)" in past[0], "the keys past the last plate frame were not reported once")
    obj = report.lights[0]

    # (scene frame, the key in view). Frames 3 and 4 show the held plate frame, so the light
    # still shows its first key, which the plate frame's own number would have ended on frame 3.
    cases = [(1, 0), (2, 0), (3, 0), (4, 0), (numbers[2], 1), (numbers[3], 2), (numbers[-1] - 1, 2), (numbers[-1], 4)]
    for number, key in cases:
        expected = light_values(light, light.keys[key][1:])
        color, energy = light_at(scene, obj, number)
        check(
            max(abs(a - b) for a, b in zip(color, expected[0])) < 1.0e-5 and abs(energy - expected[1]) < 1.0e-7,
            f"held plate, frame {number}: the light shows {tuple(round(c, 3) for c in color)} at {energy:.5f} W, not key {key}",
        )
    print(f"light keys on a held plate: plate frames on {numbers}, keys on {[k[0] for k in light_keys_by_frame(held_shot, light, rate)[0]]}")

    data, action = obj.data, obj.data.animation_data.action
    bpy.data.objects.remove(obj)
    bpy.data.lights.remove(data)
    bpy.data.actions.remove(action)
    bpy.data.collections.remove(collection)
    scene.frame_set(1)


def check_light_without_cone_or_range(scene, shot):
    """The editor clamps neither the cone angle nor the range, so a light can carry 0 for both:
    it gets Blender's narrowest cone, and no distance for EEVEE to stop it at."""
    light = dataclasses.replace(shot.lights[0], name="no cone check", cone_angle_degrees=0.0, cone_range_meters=0.0)
    collection = bpy.data.collections.new("no cone check")
    scene.collection.children.link(collection)
    report = build_scene.ImportReport()
    build_scene.add_lights(collection, dataclasses.replace(shot, lights=[light]), scene.render.fps / scene.render.fps_base, report)
    obj = report.lights[0]
    check_light_cone(obj, light)
    check(abs(math.degrees(obj.data.spot_size) - 1.0) < 1.0e-3, "a light with no cone angle did not get Blender's narrowest cone")
    print(f"light with no cone angle or range: cone {math.degrees(obj.data.spot_size):.1f} degrees, custom distance {obj.data.use_custom_distance}")
    data, action = obj.data, obj.data.animation_data.action
    bpy.data.objects.remove(obj)
    bpy.data.lights.remove(data)
    bpy.data.actions.remove(action)
    bpy.data.collections.remove(collection)


def check_synthetic_lights(shot, report):
    """The synthetic shot's lights are the cases the check is meant to see."""
    check([obj.name.split(" (")[0] for obj in report.lights] == ["LIGHT_gen_0", "LIGHT_gen_1"], "the synthetic spot lights are not both made, in order")
    check(any("'LIGHT_grid_0' is skipped" in w for w in report.warnings), "the light of an unknown kind gave no warning")
    check(len(shot.lights[0].keys) > 1 and shot.lights[0].keys[1][0] > 0, "the synthetic light has no key after the first frame")
    check(all(max(key[1:]) == 0 for key in shot.lights[1].keys), "the synthetic shot has no light that stays dark")


def toon_check_scene(name, film_transparent):
    """A scene of its own for a toon material render, with a white world whose strength the caller sets."""
    scene = bpy.data.scenes.new(name)
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = film_transparent
    scene.render.use_compositing = False
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "OPEN_EXR"
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    scene.world = world
    camera_data = bpy.data.cameras.new(name)
    camera_data.type = "ORTHO"
    camera = bpy.data.objects.new(name, camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, background.inputs["Strength"]


def render_pixels(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    image = bpy.data.images.load(str(path), check_existing=False)
    width, height = image.size
    pixels = image.pixels[:]
    bpy.data.images.remove(image)
    return width, height, pixels


def uniform_image(name, rgba):
    """An image of one colour whose values the shader reads as they are."""
    image = bpy.data.images.new(name, 4, 4, alpha=True)
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "STRAIGHT"
    image.pixels = list(rgba) * 16
    return image


def check_toon_material_render(work_dir):
    """A sphere with a toon material under one spot light. Where the light is inside the ramp
    the sphere shows the base colour, past the ramp the shade colour, each at half of the
    light's E / pi, the value a Toon BSDF of size 1 returns. With the light off and a uniform
    world both places show the same colour, between the shade and the base colour."""
    base = (0.8, 0.5, 0.2)
    shade = (0.4, 0.2, 0.1)
    # Whole while N.L >= 0.7, 45.6 degrees, and the shade colour from N.L <= 0.3, 72.5 degrees
    description = build_scene.ToonMaterial(
        name="Toon Check",
        base_color=(0.8, 0.8, 0.8),
        base_image=uniform_image("toon check base", (1.0, 0.625, 0.25, 1.0)),
        shade_color=shade,
        shading_shift=-0.5,
        shading_toony=0.8,
    )
    material = build_scene._toon_material(description)
    check(material.name == "Toon Check Toon", f"the toon material is named '{material.name}'")
    lobes = [node for node in material.node_tree.nodes if node.type == "BSDF_TOON"]
    check(len(lobes) == 2 and all(node.component == "DIFFUSE" for node in lobes), "the toon material is not two diffuse Toon BSDFs")
    size, smooth = convert.toon_size_and_smooth(-0.5, 0.8)
    check(
        sorted((round(n.inputs["Size"].default_value, 4), round(n.inputs["Smooth"].default_value, 4)) for n in lobes)
        == sorted([(1.0, 0.0), (round(size, 4), round(smooth, 4))]),
        "the Toon BSDFs do not have the shade lobe's and the ramp's size and smooth",
    )

    scene, world_strength = toon_check_scene("toon check", film_transparent=False)
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.cycles.samples = 64
    radius = 0.5
    mesh = bpy.data.meshes.new("toon check sphere")
    builder = bmesh.new()
    bmesh.ops.create_uvsphere(builder, u_segments=96, v_segments=48, radius=radius)
    builder.to_mesh(mesh)
    builder.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(material)
    sphere = bpy.data.objects.new("toon check sphere", mesh)
    scene.collection.objects.link(sphere)

    # The light shines down -Z from far above, so the incidence at a point is its angle off +Z.
    # A spot of 4 pi^2 W gives E / pi = 1 at one meter.
    light_data = bpy.data.lights.new("toon check light", "SPOT")
    light_data.spot_size = math.radians(20.0)
    light_data.spot_blend = 0.0
    light_data.shadow_soft_size = 0.0
    light_data.energy = 4.0 * math.pi**2 * 100.0
    light = bpy.data.objects.new("toon check light", light_data)
    scene.collection.objects.link(light)
    light.location = (0.0, 0.0, 10.0)

    # The camera looks from 60 degrees off the light, so it sees both the lit and the shade side
    toward_camera = Vector((math.sin(math.radians(60.0)), 0.0, math.cos(math.radians(60.0))))
    camera = scene.camera
    camera.data.ortho_scale = 1.2
    camera.location = toward_camera * 5.0
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = toward_camera.to_track_quat("Z", "Y")

    def read(pixels, width, height, incidence_degrees):
        """The mean colour of the 3 by 3 pixels at the sphere point this far off the light, and the point."""
        angle = math.radians(incidence_degrees)
        point = Vector((math.sin(angle), 0.0, math.cos(angle))) * radius
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            bpy.context.view_layer.update()
            view = world_to_camera_view(scene, camera, point)
        column, row = int(view.x * width), int(view.y * height)
        total = [0.0, 0.0, 0.0, 0.0]
        for y in range(row - 1, row + 2):
            for x in range(column - 1, column + 2):
                offset = 4 * (y * width + x)
                for channel in range(4):
                    total[channel] += pixels[offset + channel] / 9.0
        return total, point

    try:
        # Under the light alone
        world_strength.default_value = 0.0
        width, height, pixels = render_pixels(scene, Path(work_dir) / "toon_lit.exr")
        lit, lit_point = read(pixels, width, height, 20.0)
        dark, dark_point = read(pixels, width, height, 81.0)
        e_over_pis = []
        for name, found, point, color in (("lit", lit, lit_point, base), ("shade", dark, dark_point, shade)):
            e_over_pi = light_data.energy / (4.0 * math.pi**2 * (light.location - point).length_squared)
            e_over_pis.append(e_over_pi)
            expected = tuple(0.5 * e_over_pi * channel for channel in color)
            print(f"toon sphere {name}: rgb {tuple(round(c, 4) for c in found[:3])}, expected {tuple(round(c, 4) for c in expected)}")
            check(found[3] > 0.99, f"the toon sphere is not opaque on its {name} side")
            check(
                all(abs(a - b) <= 0.05 * b for a, b in zip(found[:3], expected)),
                f"the toon sphere's {name} side shows {tuple(round(c, 4) for c in found[:3])}, not {tuple(round(c, 4) for c in expected)}",
            )
        for channel in range(3):
            # The lit point is nearer the light, so each side is taken per unit of its own light
            ratio = (lit[channel] / e_over_pis[0]) / (dark[channel] / e_over_pis[1]) if dark[channel] > 0.0 else 0.0
            wanted = base[channel] / shade[channel]
            check(abs(ratio - wanted) <= 0.03 * wanted, f"the lit side is {ratio:.3f} times the shade side in channel {channel}, not {wanted:.3f}")

        # Under a uniform world alone, of radiance 1
        light.hide_render = True
        world_strength.default_value = 1.0
        width, height, pixels = render_pixels(scene, Path(work_dir) / "toon_world.exr")
        lit, _ = read(pixels, width, height, 20.0)
        dark, _ = read(pixels, width, height, 81.0)
        print(f"toon sphere under the world alone: rgb {tuple(round(c, 4) for c in lit[:3])} and {tuple(round(c, 4) for c in dark[:3])}")
        for channel in range(3):
            check(abs(lit[channel] - dark[channel]) <= 0.05 * dark[channel], f"under the world alone the two sides differ in channel {channel}")
            check(
                shade[channel] * 0.97 <= lit[channel] <= base[channel] * 1.03,
                f"under the world alone channel {channel} is {lit[channel]:.4f}, outside the shade and the base colour",
            )
    finally:
        bpy.data.scenes.remove(scene)


def check_toon_alpha(work_dir):
    """A plane seen from in front and from behind: BLEND lets the base alpha through, MASK
    cuts at the cutoff, and a material that is not double sided is not there from behind."""
    scene, world_strength = toon_check_scene("toon alpha check", film_transparent=True)
    world_strength.default_value = 1.0
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.cycles.samples = 64
    mesh = bpy.data.meshes.new("toon alpha plane")
    mesh.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
    plane = bpy.data.objects.new("toon alpha plane", mesh)
    scene.collection.objects.link(plane)
    camera = scene.camera
    camera.data.ortho_scale = 1.0
    camera.location = (0.0, 0.0, 2.0)

    half_clear = uniform_image("toon alpha half", (1.0, 1.0, 1.0, 0.5))
    values = dict(name="Toon Alpha", base_color=(0.8, 0.8, 0.8), shade_color=(0.5, 0.5, 0.5), shading_shift=0.0, shading_toony=0.9)
    # (what it is, the description's other members, whether the plane is turned over, the alpha to find)
    cases = [
        ("opaque", dict(base_alpha=0.25, base_image=half_clear), False, 1.0),
        ("blend, image alpha 0.5 by factor 0.5", dict(alpha_mode="BLEND", base_alpha=0.5, base_image=half_clear), False, 0.25),
        ("blend, factor 0.75 alone", dict(alpha_mode="BLEND", base_alpha=0.75), False, 0.75),
        ("mask, alpha 0.25 under the cutoff", dict(alpha_mode="MASK", base_alpha=0.5, base_image=half_clear), False, 0.0),
        ("mask, alpha 0.5 over a cutoff of 0.4", dict(alpha_mode="MASK", base_image=half_clear, alpha_cutoff=0.4), False, 1.0),
        ("mask, alpha 0.5 at a cutoff of 0.5", dict(alpha_mode="MASK", base_alpha=0.5, alpha_cutoff=0.5), False, 1.0),
        ("double sided from behind", dict(), True, 1.0),
        ("single sided from in front", dict(double_sided=False), False, 1.0),
        ("single sided from behind", dict(double_sided=False), True, 0.0),
    ]
    try:
        for label, members, turned, expected in cases:
            material = build_scene._toon_material(build_scene.ToonMaterial(**values, **members))
            check(material.use_backface_culling == (not members.get("double_sided", True)), f"toon alpha, {label}: backface culling does not follow double sided")
            mesh.materials.clear()
            mesh.materials.append(material)
            plane.rotation_euler = (math.pi if turned else 0.0, 0.0, 0.0)
            width, height, pixels = render_pixels(scene, Path(work_dir) / "toon_alpha.exr")
            alpha = sum(pixels[3::4]) / (width * height)
            print(f"toon alpha, {label}: {alpha:.3f}")
            check(abs(alpha - expected) < 0.04, f"toon alpha, {label}: the render's alpha is {alpha:.3f}, not {expected}")
            bpy.data.materials.remove(material)
    finally:
        bpy.data.scenes.remove(scene)


def check_toon_emission(work_dir):
    """An emissive colour shows with no light at all, and a material without one is black there."""
    scene, world_strength = toon_check_scene("toon emission check", film_transparent=False)
    world_strength.default_value = 0.0
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.cycles.samples = 4
    mesh = bpy.data.meshes.new("toon emission plane")
    mesh.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
    scene.collection.objects.link(bpy.data.objects.new("toon emission plane", mesh))
    scene.camera.data.ortho_scale = 1.0
    scene.camera.location = (0.0, 0.0, 2.0)
    values = dict(name="Toon Emission", base_color=(0.8, 0.8, 0.8), shade_color=(0.5, 0.5, 0.5), shading_shift=0.0, shading_toony=0.9)
    glow = uniform_image("toon emission", (0.5, 1.0, 0.25, 1.0))
    cases = [
        (dict(), (0.0, 0.0, 0.0)),
        (dict(emissive_color=(0.2, 0.4, 0.6)), (0.2, 0.4, 0.6)),
        (dict(emissive_color=(2.0, 0.5, 2.0), emissive_image=glow), (1.0, 0.5, 0.5)),
    ]
    try:
        for members, expected in cases:
            material = build_scene._toon_material(build_scene.ToonMaterial(**values, **members))
            mesh.materials.clear()
            mesh.materials.append(material)
            width, height, pixels = render_pixels(scene, Path(work_dir) / "toon_emission.exr")
            found = tuple(sum(pixels[channel::4]) / (width * height) for channel in range(3))
            print(f"toon emission {members.get('emissive_color', 'none')}: rgb {tuple(round(c, 4) for c in found)}")
            check(max(abs(a - b) for a, b in zip(found, expected)) < 0.01, f"toon emission: the render shows {found}, not {expected}")
            bpy.data.materials.remove(material)
    finally:
        bpy.data.scenes.remove(scene)


def check_toon_variants(work_dir):
    """An MToon material gets a toon sibling, named without Blender's numbering. A material that
    is not MToon takes the sibling of the MToon material of its name, the numbering aside, whose
    base image it shows. Any other is left and named in a warning with why. Each replaced
    material is kept through a save. The MToon reader is stood in for, so no VRM add-on is needed."""

    def plain(name, image=None):
        material = bpy.data.materials.new(name)
        if image is not None:
            material.node_tree.nodes.new("ShaderNodeTexImage").image = image
        return material

    cloth_image = uniform_image("variant cloth", (1.0, 1.0, 1.0, 1.0))
    skin_image = uniform_image("variant skin", (1.0, 1.0, 1.0, 1.0))
    twin_image = uniform_image("variant twin", (1.0, 1.0, 1.0, 1.0))
    materials = {
        # The importer's first copy, and the copy the VRM add-on made MToon
        "copy": plain("Variant Cloth", cloth_image),
        "cloth": plain("Variant Cloth.001", cloth_image),
        # Two MToon materials whose names differ by the numbering alone
        "skin": plain("Variant Skin", skin_image),
        "twin": plain("Variant Skin.001", twin_image),
        # The name of an MToon material with another picture, a picture with another name, and no picture
        "other picture": plain("Variant Skin.002", cloth_image),
        "other name": plain("Variant Wing", skin_image),
        "no picture": plain("Variant Cloth.003"),
        # An MToon material whose values the reader cannot get
        "unreadable": plain("Variant Broken", cloth_image),
    }
    names = {key: material.name for key, material in materials.items()}
    check(names["cloth"] == "Variant Cloth.001" and names["twin"] == "Variant Skin.001", "the variant check's materials were renamed")
    mtoon = {names["cloth"]: cloth_image, names["skin"]: skin_image, names["twin"]: twin_image}

    def describe(material):
        if material.name == names["unreadable"]:
            return None, "the VRM add-on's MToon values could not be read (stood in)"
        if material.name not in mtoon:
            return None, ""
        description = build_scene.ToonMaterial(
            name=material.name, base_color=(0.8, 0.8, 0.8), base_image=mtoon[material.name],
            shade_color=(0.5, 0.5, 0.5), shading_shift=0.0, shading_toony=0.9,
        )
        return description, ""

    objects = []
    slot_keys = (
        ("variant body", ("skin", "cloth", "other name", "twin")),
        ("variant coat", ("copy", "other picture", "no picture", "unreadable")),
    )
    for name, keys in slot_keys:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
        for key in keys:
            mesh.materials.append(materials[key])
        objects.append(bpy.data.objects.new(name, mesh))
    # An object that is not a mesh is passed over
    objects.append(bpy.data.objects.new("variant empty", None))

    reader = build_scene._mtoon_description
    build_scene._mtoon_description = describe
    report = build_scene.ImportReport()
    try:
        build_scene.apply_toon_shading(objects, report, "variant shot", "Variant")
    finally:
        build_scene._mtoon_description = reader
    print_report(report)

    found = [[slot.material.name for slot in obj.material_slots] for obj in objects[:2]]
    skin_toon, twin_toon, cloth_toon = (
        "Variant Skin Toon (variant shot)", "Variant Skin 2 Toon (variant shot)", "Variant Cloth Toon (variant shot)"
    )
    expected = [
        [skin_toon, cloth_toon, "Variant Wing", twin_toon],
        [cloth_toon, "Variant Skin.002", "Variant Cloth.003", "Variant Broken"],
    ]
    check(found == expected, f"the slots hold {found}, not {expected}")
    check([m.name for m in report.toon_materials] == [skin_toon, cloth_toon, twin_toon], f"the report holds the toon materials {[m.name for m in report.toon_materials]}")
    check(len(set(report.toon_materials)) == 3, "two MToon materials of one name share a toon material")
    check(report.toon_originals == [materials["skin"], materials["cloth"], materials["twin"]], "the report does not hold each toon material's original")
    check(any("4 material(s)" in info and "3 toon material(s)" in info for info in report.infos), "the replaced materials were not counted")
    left = [w for w in report.warnings if "stay as imported" in w]
    check(
        len(left) == 1
        and all(f"'{name}' (not MToon)" in left[0] for name in ("Variant Wing", "Variant Skin.002", "Variant Cloth.003"))
        and "'Variant Broken' (the VRM add-on's MToon values could not be read" in left[0],
        "the materials left alone were not named in one warning, each with why",
    )

    # A replaced material is in no slot, and only its fake user keeps it through a save
    replaced = ("copy", "cloth", "skin", "twin")
    for key, material in materials.items():
        check(material.use_fake_user == (key in replaced), f"'{material.name}' has the wrong fake user setting")
        check(key not in replaced or material.users == 1, f"'{material.name}' is replaced and has {material.users} users")
    saved = Path(work_dir) / "toon_originals.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(saved), copy=True)
    with bpy.data.libraries.load(str(saved)) as (data_from, _):
        in_file = set(data_from.materials)
    print(f"toon originals in the saved file: {sorted(name for name in in_file if name.startswith('Variant'))}")
    for key in replaced:
        check(names[key] in in_file, f"the replaced material '{names[key]}' is not in the saved file")

    for obj in objects:
        data = obj.data
        bpy.data.objects.remove(obj)
        if data is not None:
            bpy.data.meshes.remove(data)
    for material in list(materials.values()) + report.toon_materials:
        bpy.data.materials.remove(material)


def check_mtoon_reader():
    """The MToon reader gives nothing and no reason for a material that is not MToon, and
    nothing with a reason, not an error, for an MToon material whose values are not where it
    looks for them."""
    material = bpy.data.materials.new("reader check")
    check(build_scene._mtoon_description(material) == (None, ""), "a material that is not MToon was described")
    bpy.data.materials.remove(material)
    renamed = types.SimpleNamespace(
        name="reader check", vrm_addon_extension=types.SimpleNamespace(mtoon1=types.SimpleNamespace(enabled=True))
    )
    description, reason = build_scene._mtoon_description(renamed)
    print(f"mtoon reader on an add-on it does not know: {reason}")
    check(description is None and "could not be read" in reason, "an MToon material with other property names was not left with a reason")


def avatar_slots(scene, armature):
    return [
        slot
        for obj in scene.objects
        if obj.type == "MESH" and obj.find_armature() == armature
        for slot in obj.material_slots
        if slot.material is not None
    ]


def has_toon_lobes(material):
    return material.node_tree is not None and any(node.type == "BSDF_TOON" for node in material.node_tree.nodes)


def check_toon_against_mtoon(toon, original):
    """A toon material holds what its original's MToon properties say, read here a second time:
    the images, the colour factors, and the ramp as size and smooth. The original is kept."""
    mtoon = original.vrm_addon_extension.mtoon1
    extension = mtoon.extensions.vrmc_materials_mtoon
    check(original.use_fake_user, f"'{original.name}' is replaced and has no fake user")

    nodes = toon.node_tree.nodes
    base_image = mtoon.pbr_metallic_roughness.base_color_texture.index.source
    shade_image = extension.shade_multiply_texture.index.source
    emissive = mtoon.extensions.khr_materials_emissive_strength.emissive_strength * max(mtoon.emissive_factor)
    wanted = {image for image in (base_image, shade_image) if image is not None}
    if emissive > 0.0 and mtoon.emissive_texture.index.source is not None:
        wanted.add(mtoon.emissive_texture.index.source)
    images = {node.image for node in nodes if node.type == "TEX_IMAGE"}
    check(images == wanted, f"'{toon.name}' reads the images {sorted(i.name for i in images)}, not {sorted(i.name for i in wanted)}")

    size, smooth = convert.toon_size_and_smooth(extension.shading_shift_factor, extension.shading_toony_factor)
    lobes = sorted(
        (node.inputs["Size"].default_value, node.inputs["Smooth"].default_value) for node in nodes if node.type == "BSDF_TOON"
    )
    check(
        len(lobes) == 2 and all(abs(a - b) < 1.0e-5 for found, lobe in zip(lobes, sorted([(1.0, 0.0), (size, smooth)])) for a, b in zip(found, lobe)),
        f"'{toon.name}' has the lobes {lobes}, not size {size:.4f} and smooth {smooth:.4f} beside the shade lobe",
    )

    # The colours the texture colours are multiplied by: the base, the shade, and the band factor
    factors = [
        tuple(next(s for s in node.inputs if s.identifier == "B_Color").default_value)[:3]
        for node in nodes
        if node.type == "MIX" and node.blend_type == "MULTIPLY"
    ]
    band = convert.toon_band_factor(size, smooth)
    for name, color in (
        ("base colour", tuple(mtoon.pbr_metallic_roughness.base_color_factor)[:3]),
        ("shade colour", tuple(extension.shade_color_factor)),
        ("band factor", (band, band, band)),
    ):
        check(
            any(max(abs(a - b) for a, b in zip(factor, color)) < 1.0e-5 for factor in factors),
            f"'{toon.name}' multiplies by {factors}, with no {name} {tuple(round(c, 4) for c in color)}",
        )
    check(toon.use_backface_culling == (not mtoon.double_sided), f"'{toon.name}' does not follow its original's double sided")
    transparent = any(node.type == "BSDF_TRANSPARENT" for node in nodes)
    check(transparent == (mtoon.alpha_mode != "OPAQUE" or not mtoon.double_sided), f"'{toon.name}' is transparent or not against its original's alpha mode {mtoon.alpha_mode}")
    print(f"toon material {toon.name}: from {original.name}, size {size:.4f}, smooth {smooth:.4f}, {len(images)} image(s)")


def check_avatar_toon_shading(scene, report):
    """With the VRM add-on's import: no slot of an avatar holds an MToon material, each toon
    material is in a slot, and a slot holds a toon material or one a warning names."""
    check(report.toon_materials, f"{scene.name}: the avatars got no toon material")
    for material in report.toon_materials:
        check(has_toon_lobes(material) and build_scene._mtoon_description(material)[0] is None, f"'{material.name}' is not a toon material of the import's own")
    left = " ".join(w for w in report.warnings if "stay as imported" in w)
    used = set()
    for armature in report.avatars:
        slots = avatar_slots(scene, armature)
        check(slots, f"{armature.name} has no mesh with a material")
        for slot in slots:
            material = slot.material
            used.add(material)
            check(build_scene._mtoon_description(material)[0] is None, f"{armature.name}: a slot still holds the MToon material '{material.name}'")
            check(material in report.toon_materials or f"'{material.name}'" in left, f"{armature.name}: '{material.name}' is neither a toon material nor reported")
    check(all(material in used for material in report.toon_materials), f"{scene.name}: a toon material is in no slot")
    check(len(report.toon_originals) == len(report.toon_materials), f"{scene.name}: the toon materials and their originals do not pair up")
    for toon, original in zip(report.toon_materials, report.toon_originals):
        check_toon_against_mtoon(toon, original)
    print(f"avatar shading {scene.name}: {len(report.toon_materials)} toon materials in the slots of {len(report.avatars)} avatar(s)")


def check_avatar_shading_as_imported(shot):
    """The same shot built with the avatar's shading as imported keeps every slot's material."""
    scene = bpy.data.scenes.new("as imported check")
    report = build_scene.build_scene(
        bpy.context, shot, with_compositor=False, scene=scene, label="as imported check",
        avatar_shading=build_scene.AVATAR_SHADING_IMPORTED,
    )
    check(not report.toon_materials, "as imported: the report holds toon materials")
    slots = [slot for armature in report.avatars for slot in avatar_slots(scene, armature)]
    check(slots, "as imported: the avatar has no mesh with a material")
    check(not any(has_toon_lobes(slot.material) for slot in slots), "as imported: a slot holds a toon material")
    check(any(build_scene._mtoon_description(slot.material)[0] is not None for slot in slots), "as imported: no slot holds an MToon material")
    print(f"avatar shading as imported: {len(slots)} slots keep the VRM add-on's materials")
    bpy.data.scenes.remove(scene)


def check_real_avatar_shading(shots, reports):
    """Runs where the import made avatars, which takes the VRM add-on and so a session
    started without --factory-startup."""
    with_avatars = [(shot, report) for shot, report in zip(shots, reports) if report.avatars]
    for shot, report in with_avatars:
        check_avatar_toon_shading(report.scene, report)
    if with_avatars:
        check_avatar_shading_as_imported(with_avatars[0][0])


def check_imported_shot(scene, shot, report):
    """What every import is checked for: the camera, the frame range, the reprojection, the
    avatars, the sound strips, the lights, the shapes and the surfaces. Returns the texture
    movie images the scene's shapes and surfaces play."""
    check(report.scene is scene, f"the report of {shot.folder.name} names another scene")
    check(scene.camera is report.camera, f"{scene.name}: the scene camera is not the imported one")
    check(report.plate_rate > 0.0, f"{scene.name}: the report does not hold the rate the import keyed at")
    scene_rate = scene.render.fps / scene.render.fps_base
    check(abs(scene_rate - report.plate_rate) <= 1.0e-6 * report.plate_rate, f"{scene.name}: the scene runs at {scene_rate}, not the plate's {report.plate_rate}")
    check(scene.frame_end == max(frame_numbers(shot, report.plate_rate)), f"{scene.name}: the frame range does not cover the track")
    check_reprojection(scene, shot, report)
    check_depth_of_field(scene, shot, report)
    report_avatars(shot, report)
    check_sound_strips(scene, shot, report)
    check_lights(scene, shot, report)
    materials = check_shapes(scene, shot, report) if shot.shapes else {}
    if shot.surfaces:
        return check_surfaces(scene, shot, report, materials)
    return {material_picture(material)[1].image for material in materials.values()}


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
        for obj in report.lights:
            named.extend([obj.data, obj.data.animation_data.action])
        named.extend(report.toon_materials)
        for obj in report.surfaces:
            named.extend([obj.parent, obj.data, obj.data.materials[0]])
        for datablock in named:
            check(
                label in datablock.name and not re.search(r"\.\d{3}$", datablock.name),
                f"{label}: '{datablock.name}' is not named for its shot",
            )
        print(f"recording scene {scene.name}: {len(scene.objects)} objects, frames {scene.frame_start} to {scene.frame_end}")


def check_recording(path, test_card=False, work_dir=None, frame_index=None, blank=()):
    recording = load_recording(path)
    for warning in recording.warnings:
        print(f"warning: {warning}")
    shots = [load_shot(entry.folder) for entry in recording.shots]
    check(shots, "the recording holds no shot")
    reports = build_scene.build_recording(bpy.context, shots)
    images = []
    for shot, report in zip(shots, reports):
        print(f"shot {shot.folder.name}:")
        print_report(report)
        images.extend(check_imported_shot(report.scene, shot, report))
    check(len(set(images)) == len(images), "two scenes share a texture movie's image, so they share its timing")
    check_recording_names(shots, reports)
    if bpy.context.window is not None and reports:
        check(bpy.context.window.scene is reports[0].scene, "the window does not show the first shot's scene")
    check_real_avatar_shading(shots, reports)
    if test_card:
        for shot, report in zip(shots, reports):
            check_surface_test_card(report.scene, shot, report, work_dir, frame_index, blank)
    return shots, reports


def check_synthetic_recording(work_dir):
    folder = synthetic_shot.write_synthetic_recording(
        Path(work_dir) / "recording", with_shapes=True, with_lights=True, with_surfaces=True
    )
    for name, _, _, frame_count, _ in synthetic_shot.RECORDING_SHOTS:
        write_texture_movies(folder / name, frame_count)
    manifest = folder / RECORDING_MANIFEST_NAME
    names = [name for name, *_ in synthetic_shot.RECORDING_SHOTS]

    # The operator, with one shot chosen, makes that shot's scene alone
    window = bpy.context.window
    original_scene = window.scene if window is not None else None
    operators.register()
    try:
        before = set(bpy.data.scenes)
        result = bpy.ops.import_scene.mikan_recording(
            filepath=str(manifest), all_shots=False, shots={names[1]}, avatar_shading=build_scene.AVATAR_SHADING_IMPORTED
        )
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
    for shot, report in zip(shots, reports):
        check_synthetic_mesh_placement(report)
        check_synthetic_lights(shot, report)
        check_synthetic_surfaces(report.scene, shot, report)
    check(shots[0].surfaces[0].mesh_path == shots[1].surfaces[0].mesh_path, "the shots do not share the surface's mesh")
    check(
        reports[0].scene.frame_end != reports[1].scene.frame_end,
        "the two shots' scenes have the same frame range, so the check cannot tell them apart",
    )


def is_recording(path: Path) -> bool:
    return path.name == RECORDING_MANIFEST_NAME or (path.is_dir() and (path / RECORDING_MANIFEST_NAME).is_file())


def read_arguments(arguments):
    """(paths, test_card, frame_index, blank) of the command line after Blender's own "--".
    Exits with a line that says why on an argument the checks do not know, so a mistyped one
    cannot pass for a run of the check it meant."""

    def refuse(reason):
        print(f"blender_checks: {reason}")
        sys.exit(2)

    paths = []
    test_card = False
    frame_index = None
    blank = []
    for argument in arguments:
        if not argument.startswith("--"):
            paths.append(argument)
        elif argument == "--surface-test-card":
            test_card = True
        elif argument.startswith("--frame=") and argument[len("--frame=") :].isdigit():
            if frame_index is not None:
                refuse("--frame is given twice")
            frame_index = int(argument[len("--frame=") :])
        elif argument.startswith("--blank=") and argument[len("--blank=") :]:
            blank.append(argument[len("--blank=") :])
        else:
            refuse(f"'{argument}' is not an argument of these checks. They are --surface-test-card, --frame=<plate frame> and --blank=<shape name>.")
    if len(paths) > 1:
        refuse(f"more than one path is given: {paths}. A value follows its argument after '=', with no space.")
    if test_card and not paths:
        refuse("--surface-test-card needs a shot folder or a recording.json")
    if (frame_index is not None or blank) and not test_card:
        refuse("--frame and --blank go with --surface-test-card")
    return paths, test_card, frame_index, tuple(blank)


def main():
    arguments, test_card, frame_index, blank = read_arguments(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    scene = bpy.context.scene

    # Blender keeps the texture movies open, so the folder may outlive the run
    with tempfile.TemporaryDirectory(prefix="mikan_shot_checks_", ignore_cleanup_errors=True) as work_dir:
        synthetic = not arguments
        if not synthetic and is_recording(Path(arguments[0])):
            check_recording(Path(arguments[0]), test_card, work_dir, frame_index, blank)
        else:
            if synthetic:
                folder = synthetic_shot.write_synthetic_shot(
                    Path(work_dir) / "shot", with_shapes=True, with_lights=True, with_surfaces=True
                )
                write_texture_movies(folder, synthetic_shot.FRAME_COUNT)
            else:
                folder = Path(arguments[0])
            shot = load_shot(folder)
            report = build_scene.build_scene(bpy.context, shot)
            print_report(report)
            check_imported_shot(scene, shot, report)
            if not synthetic:
                check_real_avatar_shading([shot], [report])
                if test_card:
                    check_surface_test_card(scene, shot, report, work_dir, frame_index, blank)
            if synthetic:
                check_synthetic_lights(shot, report)
                check_light_keys_follow_the_camera(scene, shot)
                check_light_without_cone_or_range(scene, shot)
                check_shape_render(scene, shot, report, work_dir)
                check_synthetic_surfaces(scene, shot, report)
                check_surface_render(shot, work_dir)
                check_surface_without_a_mesh_object(shot, work_dir)
                check_quad_of_a_color_alpha_movie(scene, shot)
                check_texture_frame_count_warnings(scene, shot)
                check_unusable_stems_are_skipped(scene, shot, work_dir)
                check_synthetic_mesh_placement(report)
                check_avatar_keying(scene, shot)
                check_toon_material_render(work_dir)
                check_toon_alpha(work_dir)
                check_toon_emission(work_dir)
                check_toon_variants(work_dir)
                check_mtoon_reader()
                check_environment_orientation(scene, work_dir)
                check_synthetic_recording(work_dir)
                check_depth_of_field_render(work_dir)

    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all checks passed")


main()
