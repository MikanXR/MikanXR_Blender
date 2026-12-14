"""Builds a Blender scene from a loaded Mikan shot."""

from __future__ import annotations

import math
import re

import bpy
from mathutils import Matrix, Vector

from . import compositor, convert
from .shot import (
    Shot,
    ShotAvatar,
    ShotLight,
    ShotShape,
    ShotTexture,
    avatar_records_by_frame,
    first_frame_showing,
    frame_numbers,
    light_keys_by_frame,
    nominal_frame_rate,
    records_by_frame,
    stem_measured_rate,
    stem_offset_ms,
)

COLLECTION_NAME = "Mikan Shot"
CAMERA_NAME = "Mikan Camera"
WORLD_NAME = "Mikan Environment"
CATCHER_MATERIAL_NAME = "Mikan Shadow Catcher"
KEY_LIGHT_NAME = "Mikan Key Light"
NO_PICTURE_MATERIAL_NAME = "Mikan Shape Without Picture"

# The scene frame that shows the plate's first frame. A texture movie is timed from it too.
PLATE_FIRST_FRAME = 1

# A shape's plane is seen by the camera alone. Seen by other rays it would shadow and light the
# catchers, and the Shadow Catcher pass would carry both onto the plate.
SHAPE_HIDDEN_FROM_RAYS = ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow")

# Below this the estimate is close to uniform ambient and its key light direction means
# nothing, so no lamp is made from it
MIN_KEY_LIGHT_DIRECTIONALITY = 0.25


class ImportReport:
    """What the import made and what the user should know about it."""

    def __init__(self):
        self.scene = None
        # The plate's rate every key of the import was put on its frame by
        self.plate_rate = 0.0
        self.camera = None
        self.mesh_roots = []
        self.avatars = []
        self.sound_strips = []
        self.shapes = []
        self.lights = []
        self.warnings = []
        self.infos = []

    def warn(self, message: str):
        self.warnings.append(message)

    def info(self, message: str):
        self.infos.append(message)


# The ".001" Blender appends to a name already taken
_DUPLICATE_SUFFIX = re.compile(r"\.\d{3,}$")


def _name(base: str, label: str) -> str:
    """A datablock name, tied to its shot when the import builds several."""
    return f"{base} ({label})" if label else base


def _relabel(datablock, label: str):
    """Ties a name an importer or a file gave to the shot's, in place of Blender's numbering."""
    if label:
        datablock.name = _name(_DUPLICATE_SUFFIX.sub("", datablock.name), label)


def _ensure_collection(scene, name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def _set_fcurve(action, datablock, data_path, index, frames, values, group_name="", interpolation="LINEAR"):
    fcurve = action.fcurve_ensure_for_datablock(datablock, data_path, index=index, group_name=group_name)
    points = fcurve.keyframe_points
    points.clear()
    points.add(len(frames))
    flat = [0.0] * (2 * len(frames))
    flat[0::2] = frames
    flat[1::2] = values
    points.foreach_set("co", flat)
    # Linear by default, since every frame is a measured key and nothing should ease between them
    mode = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[interpolation].value
    points.foreach_set("interpolation", [mode] * len(frames))
    fcurve.update()


def _configure_scene(scene, shot: Shot, plate_rate: float):
    render = scene.render
    render.resolution_x = shot.image_width
    render.resolution_y = shot.image_height
    render.resolution_percentage = 100

    # The plate plays at the rate Blender reads from it, one plate frame per scene frame, so
    # the scene takes that rate and not the one the take's frame times imply
    render.fps, render.fps_base = convert.blender_frame_rate(plate_rate)

    scene.frame_start = 1
    scene.frame_end = max(frame_numbers(shot, plate_rate))
    scene.frame_set(1)

    median = shot.frames[len(shot.frames) // 2]
    render.pixel_aspect_x, render.pixel_aspect_y = convert.pixel_aspect_from_intrinsics(median.fx, median.fy)

    # The plate is display referred video. Any view transform but Standard would grade it on
    # the way out, and the composite would no longer match the footage.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    scene.render.engine = "CYCLES"
    scene.render.film_transparent = True


def _build_camera(scene, collection, shot: Shot, plate_rate: float, report: ImportReport, label: str):
    camera_name = _name(CAMERA_NAME, label)
    camera_data = bpy.data.cameras.new(camera_name)
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = convert.SENSOR_WIDTH_MM
    camera_data.clip_start = 0.05
    camera_data.clip_end = 1000.0

    camera = bpy.data.objects.new(camera_name, camera_data)
    camera.rotation_mode = "QUATERNION"
    collection.objects.link(camera)
    scene.camera = camera

    # One key per scene frame, from the record whose plate frame that scene frame shows. A
    # frame on which the plate repeats gets the same pose again and never an interpolated one.
    frames = records_by_frame(shot, plate_rate)
    key_frames = [float(number) for number in range(1, len(frames) + 1)]
    matrices = [convert.camera_matrix_to_blender(frame.camera_to_world) for frame in frames]
    quaternions = convert.continuous_quaternions([convert.quaternion_from_matrix(m) for m in matrices])

    pixel_aspect = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
    lenses = []
    shifts_x = []
    shifts_y = []
    for frame in frames:
        lenses.append(convert.lens_from_intrinsics(frame.fx, shot.image_width))
        shift_x, shift_y = convert.shift_from_intrinsics(
            frame.cx, frame.cy, shot.image_width, shot.image_height, pixel_aspect
        )
        shifts_x.append(shift_x)
        shifts_y.append(shift_y)

    object_action = bpy.data.actions.new(_name(f"{CAMERA_NAME} Track", label))
    camera.animation_data_create().action = object_action
    for axis in range(3):
        _set_fcurve(object_action, camera, "location", axis, key_frames, [m[axis][3] for m in matrices])
    for component in range(4):
        _set_fcurve(
            object_action, camera, "rotation_quaternion", component, key_frames, [q[component] for q in quaternions]
        )

    data_action = bpy.data.actions.new(_name(f"{CAMERA_NAME} Lens", label))
    camera_data.animation_data_create().action = data_action
    _set_fcurve(data_action, camera_data, "lens", 0, key_frames, lenses)
    _set_fcurve(data_action, camera_data, "shift_x", 0, key_frames, shifts_x)
    _set_fcurve(data_action, camera_data, "shift_y", 0, key_frames, shifts_y)

    report.camera = camera
    return camera


def _load_plate(shot: Shot, report: ImportReport, label: str):
    try:
        clip = bpy.data.movieclips.load(str(shot.plate_path))
    except RuntimeError as error:
        report.warn(f"The plate '{shot.plate_path.name}' could not be loaded: {error}")
        return None
    _relabel(clip, label)
    clip.frame_start = PLATE_FIRST_FRAME
    clip.frame_offset = 0
    return clip


def _plate_rate(shot: Shot, clip) -> float:
    """The rate Blender plays the plate at, or the shot's own when there is no plate."""
    if clip is not None and clip.fps > 0.0:
        return clip.fps
    return nominal_frame_rate(shot)


def _show_plate(camera, shot: Shot, clip, plate_rate: float, report: ImportReport):
    last_frame = max(frame_numbers(shot, plate_rate))
    if clip.frame_duration and abs(clip.frame_duration - last_frame) > 1:
        report.warn(
            f"The plate has {clip.frame_duration} frames and the camera track ends on frame {last_frame}. "
            "Check that late frames line up."
        )

    camera_data = camera.data
    camera_data.show_background_images = True
    background = camera_data.background_images.new()
    background.source = "MOVIE_CLIP"
    background.clip = clip
    background.frame_method = "STRETCH"
    background.alpha = 1.0
    background.display_depth = "BACK"


def _catcher_material():
    material = bpy.data.materials.get(CATCHER_MATERIAL_NAME)
    if material is None:
        material = bpy.data.materials.new(CATCHER_MATERIAL_NAME)
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        if shader is not None:
            shader.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1.0)
            shader.inputs["Roughness"].default_value = 1.0
    return material


def _import_meshes(context, collection, shot: Shot, report: ImportReport, label: str):
    material = None
    for mesh in shot.meshes:
        before = set(bpy.data.objects)
        try:
            bpy.ops.import_scene.gltf(filepath=str(mesh.path))
        except RuntimeError as error:
            report.warn(f"The mesh '{mesh.name}' could not be imported: {error}")
            continue
        imported = [obj for obj in bpy.data.objects if obj not in before]
        if not imported:
            report.warn(f"The mesh '{mesh.name}' holds nothing to import.")
            continue

        # The file's own node is often named as the shot names the mesh, so the empty that
        # places it takes a name of its own
        root = bpy.data.objects.new(_name(f"{mesh.name} Root", label), None)
        root.empty_display_size = 0.1
        collection.objects.link(root)
        root.matrix_world = Matrix(convert.mesh_matrix_to_blender(mesh.local_to_world))

        if material is None:
            material = _catcher_material()

        for obj in imported:
            _relabel(obj, label)
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            collection.objects.link(obj)
            if obj.parent is None or obj.parent not in imported:
                obj.parent = root
            if obj.type == "MESH":
                # The stand-in for the real surface: it takes the shadows the character
                # casts, and it hides what stands behind it
                obj.is_shadow_catcher = True
                obj.data.materials.clear()
                obj.data.materials.append(material)

        report.mesh_roots.append(root)

    context.view_layer.update()


def _vrm_addon_present() -> bool:
    # The VRM add-on registers this operator when it is enabled. Asking for it imports nothing.
    return "vrm" in dir(bpy.ops.import_scene)


def _import_vrm(avatar: ShotAvatar, report: ImportReport):
    """The objects the VRM add-on made from the avatar's model, or None when it made none."""
    operator = bpy.ops.import_scene.vrm
    known = operator.get_rna_type().properties.keys()
    # Ask the add-on to leave the scene's settings alone and to make no outline preview
    wanted = {
        "use_addon_preferences": False,
        "set_view_transform_to_standard_on_import": False,
        "set_shading_type_to_material_on_import": False,
        "enable_mtoon_outline_preview": False,
    }
    options = {key: value for key, value in wanted.items() if key in known}

    before = set(bpy.data.objects)
    try:
        result = operator(filepath=str(avatar.model_path), **options)
    except RuntimeError as error:
        result = None
        # The operator's error carries the add-on's traceback, whose exception line says why
        lines = [line.strip() for line in str(error).splitlines() if line.strip()]
        lines = [line for line in lines if not line.startswith("Location:")]
        reason = lines[-1] if lines else "the import failed"
    else:
        reason = (
            "the VRM add-on imported no armature from it. A VRM whose license asks for confirmation "
            "imports only through File > Import > VRM"
        )
    imported = [obj for obj in bpy.data.objects if obj not in before]

    if result == {"FINISHED"} and any(obj.type == "ARMATURE" for obj in imported):
        return imported
    for obj in imported:
        bpy.data.objects.remove(obj)
    report.warn(
        f"The avatar '{avatar.name}' is skipped: its model '{avatar.model_path.name}' could not be imported: {reason}."
    )
    return None


def _disable_vrm_extras(armature, objects):
    """Turns off what the VRM add-on adds that would fight the track or the render."""
    # Spring bones would move the bones the track keys
    extension = getattr(armature.data, "vrm_addon_extension", None)
    spring_bones = getattr(extension, "spring_bone1", None)
    if spring_bones is not None and hasattr(spring_bones, "enable_animation"):
        spring_bones.enable_animation = False

    # The MToon outline is a geometry nodes modifier on each mesh
    for obj in objects:
        for modifier in obj.modifiers:
            group = getattr(modifier, "node_group", None)
            group_name = group.name if group is not None else ""
            if modifier.type == "NODES" and (
                modifier.name.startswith("MToon Outline") or group_name.startswith("VRM Add-on MToon 1.0 Outline")
            ):
                modifier.show_viewport = False
                modifier.show_render = False


def _bones_parent_first(armature_data):
    order = []
    pending = [bone for bone in armature_data.bones if bone.parent is None]
    while pending:
        bone = pending.pop(0)
        order.append(bone)
        pending.extend(bone.children)
    return order


def key_avatar(
    armature, meshes, shot: Shot, avatar: ShotAvatar, plate_rate: float, report: ImportReport, label: str = ""
):
    """Keys an armature that holds the avatar's model as the VRM add-on imports it.

    The armature's world matrix as it stands is taken as the one the import left. Its object
    transform is keyed from each record's root, its bones by joint name, and the shape keys of
    meshes by morph target name, on the frames the camera's records go to.
    """
    held = avatar_records_by_frame(shot, avatar, plate_rate)
    if not held:
        report.warn(f"The avatar '{avatar.name}' has no records, so it is not keyed.")
        return

    model_to_armature = convert.model_to_armature([list(row) for row in armature.matrix_world])
    armature_to_model = convert.inverse(model_to_armature)
    key_frames = [float(number) for number, _ in held]

    # The object transform, from the root
    armature.rotation_mode = "QUATERNION"
    parts = [convert.decompose(convert.avatar_object_matrix(record.root_to_world, armature_to_model)) for _, record in held]
    quaternions = convert.continuous_quaternions([rotation for _, rotation, _ in parts])
    action = bpy.data.actions.new(_name(f"{avatar.name} Track", label))
    armature.animation_data_create().action = action
    for axis in range(3):
        _set_fcurve(action, armature, "location", axis, key_frames, [location[axis] for location, _, _ in parts])
        _set_fcurve(action, armature, "scale", axis, key_frames, [scale[axis] for _, _, scale in parts])
    for component in range(4):
        _set_fcurve(action, armature, "rotation_quaternion", component, key_frames, [q[component] for q in quaternions])

    # The bones, by joint name
    bones = _bones_parent_first(armature.data)
    bone_index = {bone.name: index for index, bone in enumerate(bones)}
    joint_index = {name: index for index, name in enumerate(avatar.joint_names)}
    missing = [name for name in avatar.joint_names if name not in bone_index]
    if missing:
        report.warn(
            f"{len(missing)} of the avatar '{avatar.name}' joints have no bone of that name in its armature "
            f"and are not keyed, among them '{missing[0]}'."
        )
    rig = convert.prepare_avatar_rig(
        [bone.name for bone in bones],
        [bone_index[bone.parent.name] if bone.parent is not None else -1 for bone in bones],
        [[list(row) for row in bone.matrix_local] for bone in bones],
        [joint_index.get(bone.name, -1) for bone in bones],
        avatar.rest_pose,
        model_to_armature,
    )

    bases_by_record = {}
    for _, record in held:
        if id(record) not in bases_by_record:
            bases_by_record[id(record)] = convert.avatar_bone_bases(rig, record.joint_poses)
    for index, bone in enumerate(bones):
        if rig.bone_joints[index] < 0:
            # A bone the track does not move keeps its rest pose under its parent
            continue
        pose_bone = armature.pose.bones[bone.name]
        pose_bone.rotation_mode = "QUATERNION"
        bone_parts = [convert.decompose(bases_by_record[id(record)][index]) for _, record in held]
        bone_quaternions = convert.continuous_quaternions([rotation for _, rotation, _ in bone_parts])
        path = f'pose.bones["{bpy.utils.escape_identifier(bone.name)}"]'
        for axis in range(3):
            _set_fcurve(
                action, armature, f"{path}.location", axis, key_frames,
                [location[axis] for location, _, _ in bone_parts], group_name=bone.name,
            )
        for component in range(4):
            _set_fcurve(
                action, armature, f"{path}.rotation_quaternion", component, key_frames,
                [q[component] for q in bone_quaternions], group_name=bone.name,
            )

    # The shape keys, by morph target name, on every mesh that has one of that name
    shape_keys = []
    for mesh in meshes:
        key = mesh.data.shape_keys if mesh.type == "MESH" else None
        if key is not None and key not in shape_keys:
            shape_keys.append(key)
    unmatched = 0
    for morph, name in enumerate(avatar.morph_target_names):
        owners = [key for key in shape_keys if name in key.key_blocks]
        if not owners:
            unmatched += 1
            continue
        weights = [record.morph_weights[morph] for _, record in held]
        for key in owners:
            if key.animation_data is None or key.animation_data.action is None:
                key.animation_data_create().action = bpy.data.actions.new(_name(f"{avatar.name} Morphs", label))
            path = f'key_blocks["{bpy.utils.escape_identifier(name)}"].value'
            _set_fcurve(key.animation_data.action, key, path, 0, key_frames, weights)
    if unmatched:
        report.warn(
            f"{unmatched} of the avatar '{avatar.name}' morph targets have no shape key of that name and are not keyed."
        )


def _import_avatars(context, collection, shot: Shot, plate_rate: float, report: ImportReport, label: str):
    for avatar in shot.avatars:
        if avatar.model_path is None:
            report.warn(f"The avatar '{avatar.name}' is skipped: the shot holds no model file for it.")
            continue
        if not _vrm_addon_present():
            report.warn(
                f"The avatar '{avatar.name}' is skipped: importing its model needs the VRM add-on (VRM format), "
                "which is not enabled."
            )
            continue

        imported = _import_vrm(avatar, report)
        if imported is None:
            continue
        armatures = [obj for obj in imported if obj.type == "ARMATURE"]
        armature = max(armatures, key=lambda obj: len(obj.data.bones))
        for obj in imported:
            _relabel(obj, label)
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            collection.objects.link(obj)
        _disable_vrm_extras(armature, imported)
        context.view_layer.update()
        key_avatar(armature, [obj for obj in imported if obj.type == "MESH"], shot, avatar, plate_rate, report, label)
        report.avatars.append(armature)


def _report_stem_drift(shot: Shot, stem, report: ImportReport):
    """Says how far the stem's sound is from its picture at the end of the shot."""
    end_time_us = shot.frames[-1].time_us
    offset_ms = stem_offset_ms(stem, end_time_us)
    if offset_ms is None:
        report.info(f"The audio stem '{stem.label}' has too few anchors to measure its drift against the plate.")
        return
    side = "after" if offset_ms >= 0.0 else "before"
    report.info(
        f"The audio stem '{stem.label}' ran at {stem_measured_rate(stem):.2f} Hz against a nominal "
        f"{stem.sample_rate} Hz. Played at the nominal rate, its sound is {abs(offset_ms):.1f} ms {side} "
        "the picture at the end of the shot."
    )


def add_sound_strips(scene, shot: Shot, plate_rate: float, report: ImportReport, label: str = ""):
    """One sound strip per audio stem in the scene's sequencer, each on a channel of its own.

    A stem's frame 0 is plate time 0, so every strip starts on the scene frame that shows the
    plate frame presented at that time. A strip plays at its file's own rate: the drift the
    anchors measure is reported and not corrected.
    """
    if shot.audio is None:
        return
    start_frame = first_frame_showing(0, plate_rate)
    editor = None
    for stem in shot.audio.stems:
        if not stem.path.is_file():
            report.warn(
                f"The audio stem '{stem.label}' is skipped: its file '{stem.path.name}' is missing from the shot folder."
            )
            continue

        if editor is None:
            editor = scene.sequence_editor_create()
        # Above whatever the sequencer already holds
        channel = max((strip.channel for strip in editor.strips), default=0) + 1
        strip = editor.strips.new_sound(
            name=stem.label, filepath=str(stem.path), channel=channel, frame_start=start_frame
        )
        # A file Blender cannot decode still gives a strip, one frame long, around a sound with no rate
        if strip.sound is None or strip.sound.samplerate <= 0:
            sound = strip.sound
            editor.strips.remove(strip)
            if sound is not None and sound.users == 0:
                bpy.data.sounds.remove(sound)
            report.warn(
                f"The audio stem '{stem.label}' is skipped: its file '{stem.path.name}' could not be read as sound."
            )
            continue

        if strip.sound.users == 1:
            _relabel(strip.sound, label)
        report.sound_strips.append(strip)
        _report_stem_drift(shot, stem, report)


def _no_picture_material(label: str):
    """The plain dark surface of a shape that has no picture to show."""
    name = _name(NO_PICTURE_MATERIAL_NAME, label)
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if shader is not None:
            shader.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1.0)
            shader.inputs["Roughness"].default_value = 1.0
        material.diffuse_color = (0.02, 0.02, 0.02, 1.0)
    return material


def _picture_material(texture: ShotTexture, plate_frame_count: int, report: ImportReport, label: str):
    """An emission of the texture's movie, played one movie frame per plate frame from the
    scene frame that shows the plate's first frame. None, with the reason, when the movie
    cannot be loaded."""
    if not texture.path.is_file():
        return None, f"its texture movie '{texture.path.name}' is missing from the shot folder"
    try:
        image = bpy.data.images.load(str(texture.path), check_existing=False)
    except RuntimeError as error:
        return None, f"its texture movie '{texture.path.name}' could not be loaded: {error}"
    _relabel(image, label)
    image.source = "MOVIE"
    # The pictures are opaque and sRGB encoded
    image.colorspace_settings.name = "sRGB"
    image.alpha_mode = "NONE"

    frame_count = image.frame_duration if image.frame_duration > 1 else texture.frame_count
    if image.frame_duration > 1:
        if texture.frame_count and image.frame_duration != texture.frame_count:
            report.warn(
                f"The texture movie '{texture.path.name}' has {image.frame_duration} frames, and the shot says it has "
                f"{texture.frame_count}."
            )
        if plate_frame_count and image.frame_duration != plate_frame_count:
            report.warn(
                f"The texture movie '{texture.path.name}' has {image.frame_duration} frames and the plate has "
                f"{plate_frame_count}, so its pictures may not line up with the plate's."
            )

    material = bpy.data.materials.new(_name(texture.name, label))
    material.use_backface_culling = False
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-700, 0)
    picture = nodes.new("ShaderNodeTexImage")
    picture.location = (-500, 0)
    picture.image = image
    picture.interpolation = "Linear"
    picture.extension = "EXTEND"
    # Movie frame N goes with plate frame N, and the plate's first frame is on PLATE_FIRST_FRAME
    picture.image_user.frame_start = PLATE_FIRST_FRAME
    picture.image_user.frame_offset = 0
    picture.image_user.frame_duration = max(1, frame_count)
    picture.image_user.use_cyclic = False
    picture.image_user.use_auto_refresh = True
    emission = nodes.new("ShaderNodeEmission")
    emission.location = (-200, 0)
    emission.inputs["Strength"].default_value = 1.0
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (100, 0)

    links.new(coordinates.outputs["UV"], picture.inputs["Vector"])
    links.new(picture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material, ""


def _quad_mesh(shape: ShotShape, name: str):
    """A quad's plane in the shape's own space, with the UVs that put the picture on it."""
    corners = convert.quad_corners(shape.width, shape.height)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([position for position, _ in corners], [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv_layer.data[loop.index].uv = corners[loop.vertex_index][1]
    mesh.update()
    return mesh


def add_shapes(collection, shot: Shot, plate_frame_count: int, report: ImportReport, label: str = ""):
    """A plane per quad shape, showing its texture movie as an emission.

    A plane is a picture card and nothing more: it is not a shadow catcher, it is seen only by
    the camera, so it neither shadows nor lights the catchers whose pass darkens the plate,
    and it renders both faces. Each texture gets one material, which every shape naming it shares.
    """
    textures = {texture.name: texture for texture in shot.textures}
    materials = {}
    for shape in shot.shapes:
        name = _name(shape.name, label)
        obj = bpy.data.objects.new(name, _quad_mesh(shape, name))
        collection.objects.link(obj)
        obj.matrix_world = Matrix(convert.shape_matrix_to_blender(shape.local_to_world))
        for visibility in SHAPE_HIDDEN_FROM_RAYS:
            setattr(obj, visibility, False)

        material = None
        if shape.texture is None:
            report.info(f"The shape '{shape.name}' has no picture, so it is dark.")
        else:
            if shape.texture not in materials:
                materials[shape.texture] = _picture_material(textures[shape.texture], plate_frame_count, report, label)
            material, reason = materials[shape.texture]
            if material is None:
                report.warn(f"The shape '{shape.name}' is dark: {reason}.")
        obj.data.materials.append(material if material is not None else _no_picture_material(label))
        report.shapes.append(obj)


def _spot_light(light: ShotLight, keys: list, name: str, label: str):
    """A spot light's data: its cone, and its colour and power keyed on the frames they change.
    keys are (scene frame, red, green, blue)."""
    data = bpy.data.lights.new(name, "SPOT")
    data.spot_size = convert.spot_size_from_cone_angle(light.cone_angle_degrees)
    data.spot_blend = convert.spot_blend_for_inner_cone(data.spot_size)
    data.shadow_soft_size = 0.0
    data.use_shadow = True
    # EEVEE stops the light at this distance. Cycles takes no notice of it. A light with no
    # range has no distance to stop at.
    data.use_custom_distance = light.cone_range_meters > 0.0
    if data.use_custom_distance:
        data.cutoff_distance = light.cone_range_meters

    values = [
        convert.light_color_and_watts(
            red, green, blue, light.max_wattage, light.lumens_per_watt, light.cone_angle_degrees
        )
        for _, red, green, blue in keys
    ]
    data.color, data.energy = values[0]

    # A key holds until the next one, so nothing eases between two keys
    key_frames = [float(frame) for frame, *_ in keys]
    action = bpy.data.actions.new(_name(f"{light.name} Colour", label))
    data.animation_data_create().action = action
    for channel in range(3):
        _set_fcurve(
            action, data, "color", channel, key_frames, [color[channel] for color, _ in values], interpolation="CONSTANT"
        )
    _set_fcurve(action, data, "energy", 0, key_frames, [watts for _, watts in values], interpolation="CONSTANT")
    return data


def add_lights(collection, shot: Shot, plate_rate: float, report: ImportReport, label: str = ""):
    """A spot light per light of the shot, where the light stood when the shot began.

    Its colour and power are keyed, each key held until the next, on the scene frame the
    camera is keyed on for the plate frame the key names. A light that is dark for the whole
    shot is made all the same, with no power, so it is there to turn up.
    """
    for light in shot.lights:
        name = _name(light.name, label)
        keys, past_the_end = light_keys_by_frame(shot, light, plate_rate)
        if past_the_end:
            report.warn(
                f"The light '{light.name}' has {past_the_end} key(s) on plate frames past the shot's "
                f"{shot.frame_count}, which are put on the last frame."
            )
        obj = bpy.data.objects.new(name, _spot_light(light, keys, name, label))
        collection.objects.link(obj)
        obj.matrix_world = Matrix(convert.light_matrix_to_blender(light.local_to_world))
        report.lights.append(obj)


def _build_world(scene, shot: Shot, label: str):
    if shot.environment is None:
        return None

    world = bpy.data.worlds.new(_name(WORLD_NAME, label))
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-800, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-600, 0)
    mapping.vector_type = "POINT"
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, convert.ENVIRONMENT_Z_ROTATION)
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.location = (-400, 0)
    texture.image = bpy.data.images.load(str(shot.environment.path))
    _relabel(texture.image, label)
    texture.interpolation = "Linear"
    background = nodes.new("ShaderNodeBackground")
    background.location = (-100, 0)
    output = nodes.new("ShaderNodeOutputWorld")
    output.location = (100, 0)

    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
    links.new(texture.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])

    scene.world = world
    return world


def _build_key_light(collection, shot: Shot, label: str):
    lighting = shot.lighting
    if lighting is None or lighting.directionality < MIN_KEY_LIGHT_DIRECTIONALITY:
        return None
    to_light = Vector(convert.direction_to_blender(lighting.key_light_direction_world))
    if to_light.length < 1.0e-6:
        return None

    light_name = _name(KEY_LIGHT_NAME, label)
    light_data = bpy.data.lights.new(light_name, "SUN")
    light_data.energy = 1.0
    light_data.angle = math.radians(5.0)
    light = bpy.data.objects.new(light_name, light_data)
    collection.objects.link(light)
    # A sun shines down its own -Z, so its +Z points at where the light comes from
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = to_light.normalized().to_track_quat("Z", "Y")
    # The environment already carries this light's energy. The lamp is here for the user
    # who wants a sharper shadow than a low order environment gives, so it starts off.
    light.hide_render = True
    light.hide_viewport = True
    return light


def build_scene(context, shot: Shot, with_compositor: bool = True, scene=None, label: str = "") -> ImportReport:
    """Builds the shot into a scene, the context's own when scene is None.

    label is appended to the names the import gives its datablocks, so the scenes of one
    recording keep names of their own. The importers the build calls link into the context's
    scene and view layer, so the build runs with the target scene in the context.
    """
    if scene is None or scene == context.scene:
        return _build(context, context.scene, shot, with_compositor, label)
    window = context.window
    shown = window.scene if window is not None else None
    try:
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            return _build(bpy.context, scene, shot, with_compositor, label)
    finally:
        # The VRM add-on's import turns the window to the scene it imports into
        if window is not None and window.scene != shown:
            window.scene = shown


def _build(context, scene, shot: Shot, with_compositor: bool, label: str) -> ImportReport:
    report = ImportReport()
    report.scene = scene
    report.warnings.extend(shot.warnings)
    collection = _ensure_collection(scene, _name(COLLECTION_NAME, label))

    # The plate comes first: which scene frame shows which plate frame depends on the rate
    # Blender reads from it, and the camera is keyed to match
    clip = _load_plate(shot, report, label)
    # One rate for the camera, the avatars, the lights and the sound, so the keys of one plate
    # frame all land on one scene frame. The scene's own rate is this one rounded to what
    # fps and fps_base hold, and near a frame's edge the two can name different frames.
    plate_rate = _plate_rate(shot, clip)
    report.plate_rate = plate_rate
    _configure_scene(scene, shot, plate_rate)
    camera = _build_camera(scene, collection, shot, plate_rate, report, label)
    if clip is not None:
        _show_plate(camera, shot, clip, plate_rate, report)
    _import_meshes(context, collection, shot, report, label)
    _import_avatars(context, collection, shot, plate_rate, report, label)
    add_sound_strips(scene, shot, plate_rate, report, label)
    add_shapes(collection, shot, clip.frame_duration if clip is not None else 0, report, label)
    add_lights(collection, shot, plate_rate, report, label)
    if _build_world(scene, shot, label) is None:
        report.warn("The shot carries no lighting, so the world is unchanged. Light the scene by hand.")
    _build_key_light(collection, shot, label)
    if with_compositor and clip is not None:
        compositor.build_plate_composite(scene, clip, _name(compositor.NODE_GROUP_NAME, label))

    if not shot.meshes:
        report.warn("The shot carries no meshes, so nothing catches shadows or hides the character.")

    return report


def build_recording(context, shots: list, with_compositor: bool = True) -> list:
    """One new scene per shot, named after its folder, each built as a single shot import
    builds its scene. Returns the report of each, in the order of shots.

    The window, when there is one, shows the first shot's scene afterwards.
    """
    reports = []
    for shot in shots:
        label = shot.folder.name
        scene = bpy.data.scenes.new(label)
        reports.append(build_scene(context, shot, with_compositor, scene=scene, label=label))
    if reports and context.window is not None:
        context.window.scene = reports[0].scene
    return reports
