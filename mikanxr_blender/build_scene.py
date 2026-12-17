"""Builds a Blender scene from a loaded Mikan shot."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import compositor, convert, wav
from .shot import (
    MANIFEST_NAME,
    STENCIL_KIND_QUAD,
    Shot,
    ShotAvatar,
    ShotLight,
    ShotPixelGrid,
    ShotStencil,
    ShotSurface,
    ShotTexture,
    TEXTURE_LAYOUT_COLOR_ALPHA,
    avatar_records_by_frame,
    first_frame_showing,
    frame_numbers,
    lens_by_frame,
    light_keys_by_frame,
    nominal_frame_rate,
    plate_frames_by_frame,
    records_by_frame,
    stem_measured_rate,
    track_by_frame,
)

COLLECTION_NAME = "Mikan Shot"
# The collection of the occlusion meshes that held still, inside the shot's, so the matte's
# view layer can treat them apart
MESH_COLLECTION_NAME = "Mikan Shot Meshes"
# The view layer in which those meshes neither hide nor catch, for the matte's removed pixels
MATTE_LAYER_NAME = "Mikan Matte"
MATTE_IMAGE_NAME = "Mikan Matte Labels"
CAMERA_NAME = "Mikan Camera"
WORLD_NAME = "Mikan Environment"
CATCHER_MATERIAL_NAME = "Mikan Shadow Catcher"
KEY_LIGHT_NAME = "Mikan Key Light"
NO_PICTURE_MATERIAL_NAME = "Mikan Shape Without Picture"

# What an avatar's materials are after the import
AVATAR_SHADING_TOON = "TOON"
AVATAR_SHADING_IMPORTED = "IMPORTED"

# The scene frame that shows the plate's first frame. A texture movie is timed from it too.
PLATE_FIRST_FRAME = 1

# A shape that casts no shadow is seen by the camera alone. Seen by other rays a picture
# would shadow and light the catchers, and the Shadow Catcher pass would carry both onto the
# plate.
SHAPE_HIDDEN_FROM_RAYS = ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow")

# A pixel grid's image holds DMX bytes. They are read straight as power, as a spot light's
# keys are, so a grid and a spot given the same bytes agree.
PIXEL_GRID_COLORSPACE = "Non-Color"

# A matte label is a number, not a colour
MATTE_COLORSPACE = "Non-Color"

# A stem is resampled along its anchors when its sound, played at the nominal rate, is
# further than this from its picture somewhere along the stem. It is far under a plate frame
# and under the offset at which sound is heard apart from its picture, and above the scatter
# of real anchors about a straight line, so a device that keeps its nominal rate is left alone.
STEM_DRIFT_TOLERANCE_MS = 1.0

# Where the resampled stems go, inside the shot folder
CORRECTED_STEMS_FOLDER = ("audio", "corrected")

# The frames of a corrected stem worked out at a time, which bounds the memory a long stem takes
_RESAMPLE_BLOCK_FRAMES = 1 << 18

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
        # The collection of the occlusion meshes that held still, None for a shot without one
        self.mesh_collection = None
        # The view layer the matte's removed pixels are rendered in, None when no matte is applied
        self.matte_layer = None
        self.avatars = []
        # The toon materials, and the MToon material each was made from, in the same order
        self.toon_materials = []
        self.toon_originals = []
        self.sound_strips = []
        # The resampled files the strips of drifting stems play, written or found
        self.corrected_stems = []
        # The quads' planes
        self.shapes = []
        # The boxes' meshes
        self.boxes = []
        # The empties that place the model shapes, one per model built
        self.models = []
        # The surfaces' meshes, one per surface built
        self.surfaces = []
        # The quad and box stencils' meshes
        self.stencils = []
        # The spot lights
        self.lights = []
        # The pixel grids' panels
        self.pixel_grids = []
        # The objects keyed from a transform track: a shape's, a stencil's, a light's or a
        # grid's own object, and the empty that places a model, a surface or an occlusion mesh
        self.tracked = []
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


def _layer_collection(layer_collection, collection):
    """A view layer's own entry for a collection, under the given one."""
    if layer_collection.collection == collection:
        return layer_collection
    for child in layer_collection.children:
        found = _layer_collection(child, collection)
        if found is not None:
            return found
    return None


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


def _key_track(obj, name: str, track, to_blender, shot: Shot, plate_rate: float, report: ImportReport, label: str):
    """Keys an object's location, rotation and scale from a transform track, or leaves it
    where it stands for an item with no track.

    One key per scene frame, from the track's record of the plate frame that scene frame
    shows, as the camera is keyed. A frame on which the plate repeats gets the same record
    again, and a plate frame past the track's last record gets the last record. to_blender is
    the conversion that places the item's transform, applied to every record. The action is
    named '<name> Track'.
    """
    if track is None:
        return
    records = track_by_frame(shot, track, plate_rate)
    key_frames = [float(number) for number in range(1, len(records) + 1)]
    # A held plate frame gives the same record again, which is converted once
    converted = {}
    parts = []
    for record in records:
        if id(record) not in converted:
            converted[id(record)] = convert.decompose(to_blender(record))
        parts.append(converted[id(record)])
    quaternions = convert.continuous_quaternions([rotation for _, rotation, _ in parts])

    obj.rotation_mode = "QUATERNION"
    action = bpy.data.actions.new(_name(f"{name} Track", label))
    obj.animation_data_create().action = action
    for axis in range(3):
        _set_fcurve(action, obj, "location", axis, key_frames, [location[axis] for location, _, _ in parts])
        _set_fcurve(action, obj, "scale", axis, key_frames, [scale[axis] for _, _, scale in parts])
    for component in range(4):
        _set_fcurve(action, obj, "rotation_quaternion", component, key_frames, [q[component] for q in quaternions])
    report.tracked.append(obj)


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
    _set_depth_of_field(camera_data, data_action, shot, plate_rate, key_frames, lenses, report)

    report.camera = camera
    return camera


def _set_depth_of_field(
    camera_data, data_action, shot: Shot, plate_rate: float, key_frames, lenses, report: ImportReport
):
    """Turns depth of field on for a shot whose aperture is open. The f-stop follows the lens,
    so it is keyed on the lens's frames, in its action.

    A lens with keys changed during the shot. Each scene frame then takes the focus distance
    and the aperture of the latest key on or before the plate frame it shows: the focus
    distance is keyed too, and a frame whose aperture is closed has depth of field keyed off,
    held, so depth of field is on for the frames whose aperture is open and no others.
    """
    lens = shot.lens
    dof = camera_data.dof
    if not lens.keys:
        if lens.aperture_diameter_mm <= 0.0:
            return
        fstops = [convert.aperture_fstop(lens_mm, lens.aperture_diameter_mm) for lens_mm in lenses]
        dof.use_dof = True
        dof.focus_distance = lens.focus_distance
        dof.aperture_fstop = fstops[0]
        _set_fcurve(data_action, camera_data, "dof.aperture_fstop", 0, key_frames, fstops)
        report.info(
            f"Depth of field is on: focus at {lens.focus_distance:.3f} m, {_fstop_range(fstops)} for the "
            f"{lens.aperture_diameter_mm:g} mm aperture."
        )
        return

    held = lens_by_frame(shot, plate_rate)
    focuses = [focus for focus, _ in held]
    apertures = [aperture for _, aperture in held]
    open_fstops = [
        convert.aperture_fstop(lens_mm, aperture) for lens_mm, aperture in zip(lenses, apertures) if aperture > 0.0
    ]
    if not open_fstops:
        return
    # A frame whose aperture is closed has no f-stop of its own. It takes the one of the open
    # frame before it, or of the first open frame, and depth of field is off on it.
    fstops = []
    current = open_fstops[0]
    for lens_mm, aperture in zip(lenses, apertures):
        if aperture > 0.0:
            current = convert.aperture_fstop(lens_mm, aperture)
        fstops.append(current)

    dof.use_dof = apertures[0] > 0.0
    dof.focus_distance = focuses[0]
    dof.aperture_fstop = fstops[0]
    _set_fcurve(data_action, camera_data, "dof.focus_distance", 0, key_frames, focuses)
    _set_fcurve(data_action, camera_data, "dof.aperture_fstop", 0, key_frames, fstops)
    closed = sum(1 for aperture in apertures if aperture <= 0.0)
    if closed:
        _set_fcurve(
            data_action,
            camera_data,
            "dof.use_dof",
            0,
            key_frames,
            [1.0 if aperture > 0.0 else 0.0 for aperture in apertures],
            interpolation="CONSTANT",
        )

    def spread(values, pattern):
        low, high = min(values), max(values)
        if pattern.format(low) == pattern.format(high):
            return pattern.format(low)
        return f"keyed from {pattern.format(low)} to {pattern.format(high)}"

    open_apertures = [aperture for aperture in apertures if aperture > 0.0]
    message = (
        f"Depth of field is on: focus {spread(focuses, '{:.3f}')} m, {_fstop_range(open_fstops)} for the aperture "
        f"{spread(open_apertures, '{:g}')} mm, from the {len(lens.keys)} key(s) of the shot's lens."
    )
    if closed:
        message += f" It is keyed off on {closed} frame(s) whose aperture is closed."
    report.info(message)


def _fstop_range(fstops) -> str:
    low, high = min(fstops), max(fstops)
    return f"f/{low:.2f}" if f"{low:.2f}" == f"{high:.2f}" else f"f/{low:.2f} to f/{high:.2f}"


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
    _hold_out_in_eevee(material.node_tree)
    return material


def _hold_out_in_eevee(tree):
    """Gives a catcher's material an output of EEVEE's own that cuts the mesh out of the render.

    Only Cycles knows a shadow catcher. EEVEE would draw the mesh as an object like any other,
    over the plate. Held out, it hides what stands behind it and lets the plate show.
    """
    outputs = [node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"]
    if any(node.target == "EEVEE" for node in outputs):
        return
    for node in outputs:
        node.target = "CYCLES"
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, -300)
    output.target = "EEVEE"
    holdout = tree.nodes.new("ShaderNodeHoldout")
    holdout.location = (100, -300)
    tree.links.new(holdout.outputs[0], output.inputs["Surface"])


def _import_gltf(collection, path, name: str, local_to_world, label: str):
    """Imports a glTF file in Mikan's axes into the collection, under an empty named
    '<name> Root' that places it by its Mikan transform. Returns (root, objects), or None and
    why nothing was imported."""
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(path))
    except RuntimeError as error:
        return None, f"could not be imported: {error}"
    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        return None, "holds nothing to import"

    # The file's own node is often named as the shot names the mesh, so the empty that
    # places it takes a name of its own
    root = bpy.data.objects.new(_name(f"{name} Root", label), None)
    root.empty_display_size = 0.1
    collection.objects.link(root)
    root.matrix_world = Matrix(convert.mesh_matrix_to_blender(local_to_world))

    for obj in imported:
        _relabel(obj, label)
        for owner in list(obj.users_collection):
            owner.objects.unlink(obj)
        collection.objects.link(obj)
        if obj.parent is None or obj.parent not in imported:
            obj.parent = root
    return root, imported


def _import_meshes(context, collection, shot: Shot, report: ImportReport, label: str, plate_rate: float = 0.0):
    material = None
    if any(mesh.track is None for mesh in shot.meshes):
        # A collection of their own inside the shot's, which the matte's view layer sets apart
        report.mesh_collection = bpy.data.collections.new(_name(MESH_COLLECTION_NAME, label))
        collection.children.link(report.mesh_collection)
    for mesh in shot.meshes:
        # A real object's stand-in holds still. A mesh that moved is virtual and has no outline
        # in the plate, so the matte is not built against it, and it goes where the stencils do.
        owner = report.mesh_collection if mesh.track is None else collection
        root, imported = _import_gltf(owner, mesh.path, mesh.name, mesh.local_to_world, label)
        if root is None:
            report.warn(f"The mesh '{mesh.name}' {imported}.")
            continue

        if material is None:
            material = _catcher_material()

        for obj in imported:
            if obj.type == "MESH":
                # It takes the shadows the character casts, and it hides what stands behind it
                obj.is_shadow_catcher = True
                obj.data.materials.clear()
                obj.data.materials.append(material)

        report.mesh_roots.append(root)
        _key_track(
            root, f"{mesh.name} Root", mesh.track, convert.mesh_matrix_to_blender, shot, plate_rate, report, label
        )
        if mesh.cull_mode != "none":
            report.info(
                f"The mesh '{mesh.name}' has the cull mode '{mesh.cull_mode}', which the import does not apply: "
                "it hides and catches shadows from every side."
            )

    context.view_layer.update()


def _add_matte(scene, shot: Shot, plate_rate: float, report: ImportReport, label: str):
    """What the composite's matte branch needs, or None with a line in the report when the
    labels cannot be loaded: the label images as a sequence, and a second view layer in which
    the occlusion meshes that held still neither hide what is behind them nor catch a shadow.

    The meshes' collection is indirect only in that layer. They still shade and shadow the
    rest as in the first layer, so a pixel of either layer is lit alike and the two join
    without a seam. The quad and box stencils and the meshes that moved are not in the
    collection, and hide and catch in both layers: they are virtual, so the plate shows no
    outline of theirs and the matte is not built against them.
    """
    matte = shot.matte
    try:
        image = bpy.data.images.load(str(matte.image_path(0)), check_existing=False)
    except RuntimeError as error:
        report.warn(f"The occlusion matte is not applied: its images could not be loaded: {error}")
        return None
    image.name = _name(MATTE_IMAGE_NAME, label)
    image.source = "SEQUENCE"
    image.colorspace_settings.name = MATTE_COLORSPACE
    image.alpha_mode = "NONE"

    layer = scene.view_layers.new(MATTE_LAYER_NAME)
    _layer_collection(layer.layer_collection, report.mesh_collection).indirect_only = True
    for obj in report.mesh_collection.all_objects:
        if obj.type == "MESH":
            obj.pass_index = compositor.MESH_PASS_INDEX
    report.matte_layer = layer

    # The labels follow the plate: each scene frame reads those of the plate frame in view
    last_image = matte.frame_count - 1
    plate_frames = [min(plate_frame, last_image) for plate_frame in plate_frames_by_frame(shot, plate_rate)]
    report.info(
        f"The occlusion matte is applied through a second view layer, '{layer.name}', which renders the scene's "
        "own objects a second time. Import without Occlusion Matte to leave it out."
    )
    return compositor.Matte(
        image=image,
        layer_name=layer.name,
        plate_frames=plate_frames,
        # The band is in plate pixels, and the import renders the plate's size
        band_px=matte.band_px,
    )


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


@dataclass
class ToonMaterial:
    """What a toon material is built from: plain values and images, in MToon's terms.

    The colours are linear factors on their images, and a colour with no image stands alone.
    alpha_mode is OPAQUE, MASK or BLEND, as glTF names them.
    """

    name: str
    base_color: tuple
    shade_color: tuple
    shading_shift: float
    shading_toony: float
    base_alpha: float = 1.0
    base_image: object = None
    shade_image: object = None
    emissive_color: tuple = (0.0, 0.0, 0.0)
    emissive_image: object = None
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = True


def _mix_socket(sockets, identifier):
    # A Mix node has several sockets of one name, so they are picked by identifier
    return next(socket for socket in sockets if socket.identifier == identifier)


def _feed(links, socket, source):
    """Feeds an input from another node's output, or sets it to a value."""
    if isinstance(source, bpy.types.NodeSocket):
        links.new(source, socket)
    elif isinstance(source, tuple):
        socket.default_value = (*source[:3], 1.0)
    else:
        socket.default_value = source


def _mix_colors(tree, blend_type, first, second, location, clamp=False):
    """The output of a colour Mix node at full factor. first and second are sockets or colours."""
    node = tree.nodes.new("ShaderNodeMix")
    node.location = location
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.clamp_result = clamp
    _mix_socket(node.inputs, "Factor_Float").default_value = 1.0
    _feed(tree.links, _mix_socket(node.inputs, "A_Color"), first)
    _feed(tree.links, _mix_socket(node.inputs, "B_Color"), second)
    return _mix_socket(node.outputs, "Result_Color")


def _toon_lobe(tree, color, size, smooth, location):
    node = tree.nodes.new("ShaderNodeBsdfToon")
    node.location = location
    node.component = "DIFFUSE"
    node.inputs["Size"].default_value = size
    node.inputs["Smooth"].default_value = smooth
    _feed(tree.links, node.inputs["Color"], color)
    return node.outputs["BSDF"]


def _join_shaders(tree, node_type, first, second, location, factor=None):
    """An Add Shader of two shaders, or a Mix Shader of them by a factor socket or value."""
    node = tree.nodes.new(node_type)
    node.location = location
    shaders = [socket for socket in node.inputs if socket.type == "SHADER"]
    tree.links.new(first, shaders[0])
    tree.links.new(second, shaders[1])
    if factor is not None:
        _feed(tree.links, node.inputs[0], factor)
    return node.outputs[0]


def _toon_material(description: ToonMaterial, label: str = ""):
    """A Cycles material that follows the lights in two bands, as MToon's ramp does.

    MToon picks a colour per light by a ramp over the incidence: the base colour where the
    light is within the ramp, the shade colour past it. Cycles cannot read a light's result
    back into a colour, so the ramp is two diffuse Toon BSDFs added together:

    - the shade lobe, of size 1, coloured shade image * shade colour. It answers a light
      anywhere in the hemisphere with one flat value.
    - the band lobe, with the ramp's size and smooth (convert.toon_size_and_smooth), coloured
      max(base - shade, 0) * convert.toon_band_factor. Inside the band the two lobes add up to
      what a size 1 lobe of the base colour gives.

    A size 1 lobe of colour 1 returns the environment's own radiance under uniform light,
    which is what indirect light should give, so the lobe colours carry no further factor.
    For one light of irradiance E the same lobe returns E / (2 pi), half of the E / pi MToon
    gives. That factor of 2 for direct light is in the lights' strength
    (convert.LIGHT_STRENGTH_SCALE), not in the colours.

    The emissive colour is added as an emission. MASK and BLEND mix with a transparent BSDF
    by the base alpha, and a material that is not double sided is transparent from behind.
    """
    # Named for the material without Blender's numbering, as a relabelled name is
    material = bpy.data.materials.new(_name(f"{_DUPLICATE_SUFFIX.sub('', description.name)} Toon", label))
    material.use_backface_culling = not description.double_sided
    material.diffuse_color = (*description.base_color[:3], 1.0)
    tree = material.node_tree
    nodes = tree.nodes
    nodes.clear()

    # One texture node per image, so a shade image that is the base image is read once
    pictures = {}
    for image in (description.base_image, description.shade_image, description.emissive_image):
        if image is not None and image not in pictures:
            picture = nodes.new("ShaderNodeTexImage")
            picture.location = (-1100, 300 - 300 * len(pictures))
            picture.image = image
            pictures[image] = picture

    def textured(image, color, location):
        if image is None:
            return tuple(color[:3])
        return _mix_colors(tree, "MULTIPLY", pictures[image].outputs["Color"], tuple(color[:3]), location)

    base = textured(description.base_image, description.base_color, (-800, 300))
    shade = textured(description.shade_image, description.shade_color, (-800, 50))

    size, smooth = convert.toon_size_and_smooth(description.shading_shift, description.shading_toony)
    factor = convert.toon_band_factor(size, smooth)
    difference = _mix_colors(tree, "SUBTRACT", base, shade, (-600, 300), clamp=True)
    band = _mix_colors(tree, "MULTIPLY", difference, (factor, factor, factor), (-400, 300))

    surface = _join_shaders(
        tree,
        "ShaderNodeAddShader",
        _toon_lobe(tree, shade, 1.0, 0.0, (-200, 50)),
        _toon_lobe(tree, band, size, smooth, (-200, 300)),
        (0, 200),
    )

    if max(description.emissive_color[:3]) > 0.0:
        emission = nodes.new("ShaderNodeEmission")
        emission.location = (-200, -200)
        emission.inputs["Strength"].default_value = 1.0
        _feed(
            tree.links,
            emission.inputs["Color"],
            textured(description.emissive_image, description.emissive_color, (-800, -200)),
        )
        surface = _join_shaders(tree, "ShaderNodeAddShader", surface, emission.outputs["Emission"], (200, 100))

    cut_out = description.alpha_mode in ("MASK", "BLEND")
    if cut_out or not description.double_sided:
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        transparent.location = (200, -200)
        clear = transparent.outputs["BSDF"]
    if cut_out:
        alpha = description.base_alpha
        if description.base_image is not None:
            product = nodes.new("ShaderNodeMath")
            product.location = (-800, -450)
            product.operation = "MULTIPLY"
            tree.links.new(pictures[description.base_image].outputs["Alpha"], product.inputs[0])
            product.inputs[1].default_value = description.base_alpha
            alpha = product.outputs["Value"]
        if description.alpha_mode == "MASK":
            # Nothing below the cutoff, and whole from the cutoff up, the cutoff included
            below = nodes.new("ShaderNodeMath")
            below.location = (-600, -450)
            below.operation = "LESS_THAN"
            _feed(tree.links, below.inputs[0], alpha)
            below.inputs[1].default_value = description.alpha_cutoff
            surface = _join_shaders(
                tree, "ShaderNodeMixShader", surface, clear, (400, 100), factor=below.outputs["Value"]
            )
        else:
            surface = _join_shaders(tree, "ShaderNodeMixShader", clear, surface, (400, 100), factor=alpha)
    if not description.double_sided:
        geometry = nodes.new("ShaderNodeNewGeometry")
        geometry.location = (400, -200)
        surface = _join_shaders(
            tree, "ShaderNodeMixShader", surface, clear, (600, 100), factor=geometry.outputs["Backfacing"]
        )

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (800, 100)
    tree.links.new(surface, output.inputs["Surface"])
    return material


def _mtoon_description(material):
    """(description, reason) of a material: the toon description of one the VRM add-on made
    as MToon, or None with why it cannot be read, or None with no reason for a material that
    is not MToon.

    This is the one place that reads the VRM add-on's MToon properties. A version of the
    add-on that names them otherwise must not stop the import, so a property that is not
    there leaves the material undescribed.
    """
    extension = getattr(material, "vrm_addon_extension", None)
    mtoon = getattr(extension, "mtoon1", None)
    if mtoon is None or not getattr(mtoon, "enabled", False):
        return None, ""
    try:
        pbr = mtoon.pbr_metallic_roughness
        toon = mtoon.extensions.vrmc_materials_mtoon
        # The add-on gives 1 for a file that does not state a strength
        emissive_strength = mtoon.extensions.khr_materials_emissive_strength.emissive_strength
        description = ToonMaterial(
            name=material.name,
            base_color=tuple(pbr.base_color_factor[:3]),
            base_alpha=pbr.base_color_factor[3],
            base_image=pbr.base_color_texture.index.source,
            shade_color=tuple(toon.shade_color_factor[:3]),
            shade_image=toon.shade_multiply_texture.index.source,
            shading_shift=toon.shading_shift_factor,
            shading_toony=toon.shading_toony_factor,
            emissive_color=tuple(channel * emissive_strength for channel in mtoon.emissive_factor[:3]),
            emissive_image=mtoon.emissive_texture.index.source,
            alpha_mode=mtoon.alpha_mode,
            alpha_cutoff=mtoon.alpha_cutoff,
            double_sided=mtoon.double_sided,
        )
    except AttributeError as error:
        return None, f"the VRM add-on's MToon values could not be read ({error})"
    return description, ""


def _texture_images(material):
    if material.node_tree is None:
        return set()
    return {node.image for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image is not None}


def apply_toon_shading(objects, report: ImportReport, label: str = "", avatar_name: str = ""):
    """Gives each MToon material in the objects' slots a toon sibling, and the slots the sibling.

    The glTF importer makes a material once per kind of primitive that uses it, such as with
    and without vertex colours, and the VRM add-on makes only one of those copies MToon. So a
    material that is not MToon takes the sibling of the MToon material whose name is the same
    but for Blender's numbering and whose base image it shows. A material with no such match
    is left as imported and reported.

    A replaced material is in no slot any more, and a save drops a material nothing uses, so
    each one is given a fake user to stay in the file.
    """
    slots = [slot for obj in objects if obj.type == "MESH" for slot in obj.material_slots if slot.material is not None]
    materials = list(dict.fromkeys(slot.material for slot in slots))

    # The MToon materials, each with its sibling
    siblings = {}
    described = {}
    unreadable = {}
    stems = {}
    for material in materials:
        description, reason = _mtoon_description(material)
        if description is None:
            if reason:
                unreadable[material] = reason
            continue
        described[material] = description
        # Two MToon materials that differ only by Blender's numbering keep toon materials of
        # their own, the later ones counted in the name
        stem = _DUPLICATE_SUFFIX.sub("", description.name)
        stems[stem] = stems.get(stem, 0) + 1
        if stems[stem] > 1:
            description = replace(description, name=f"{stem} {stems[stem]}")
        siblings[material] = _toon_material(description, label)
    made = list(siblings.values())
    report.toon_originals.extend(siblings)

    # The importer's other copies of them
    left = []
    for material in materials:
        if material in siblings:
            continue
        if material in unreadable:
            left.append(f"'{material.name}' ({unreadable[material]})")
            continue
        stem = _DUPLICATE_SUFFIX.sub("", material.name)
        images = _texture_images(material)
        match = next(
            (
                other
                for other, description in described.items()
                if _DUPLICATE_SUFFIX.sub("", other.name) == stem
                and description.base_image is not None
                and description.base_image in images
            ),
            None,
        )
        if match is None:
            left.append(f"'{material.name}' (not MToon)")
        else:
            siblings[material] = siblings[match]

    for slot in slots:
        if slot.material in siblings:
            slot.material = siblings[slot.material]
    for material in siblings:
        material.use_fake_user = True

    report.toon_materials.extend(made)
    if siblings:
        report.info(
            f"{len(siblings)} material(s) of the avatar '{avatar_name}' are replaced by {len(made)} toon material(s), "
            "which the scene's lights and world light."
        )
    if left:
        report.warn(
            f"{len(left)} material(s) of the avatar '{avatar_name}' stay as imported and take no light: "
            + ", ".join(left)
            + "."
        )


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


def _import_avatars(
    context, collection, shot: Shot, plate_rate: float, report: ImportReport, label: str, avatar_shading: str
):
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
        if avatar_shading == AVATAR_SHADING_TOON:
            apply_toon_shading(imported, report, label, avatar.name)
        context.view_layer.update()
        key_avatar(armature, [obj for obj in imported if obj.type == "MESH"], shot, avatar, plate_rate, report, label)
        report.avatars.append(armature)


def corrected_stem_path(shot: Shot, stem) -> Path:
    """Where a stem's resampled copy goes: in the shot's own folder, under the stem file's name."""
    return shot.folder.joinpath(*CORRECTED_STEMS_FOLDER, f"{stem.path.stem}.wav")


def _read_stem_frames(handle, layout: wav.WavLayout, first: int, last: int):
    """Frames first up to last of a stem as float64, one row a frame. A frame outside the
    stem is silence."""
    values = np.zeros((last - first, layout.channel_count))
    start, stop = max(first, 0), min(last, layout.frame_count)
    if stop <= start:
        return values
    handle.seek(layout.data_offset + start * layout.frame_bytes)
    raw = handle.read((stop - start) * layout.frame_bytes)
    if len(raw) != (stop - start) * layout.frame_bytes:
        raise OSError("the stem's file ends before its last frame")
    if layout.is_float:
        samples = np.frombuffer(raw, np.dtype("<f4"))
    elif layout.bits == 24:
        parts = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        samples = ((parts[:, 0] | parts[:, 1] << 8 | parts[:, 2] << 16) ^ 0x800000) - 0x800000
    else:
        samples = np.frombuffer(raw, np.dtype(f"<i{layout.bits // 8}"))
    values[start - first : stop - first] = samples.reshape(-1, layout.channel_count)
    return values


def _encode_stem_frames(values, layout: wav.WavLayout) -> bytes:
    """Rows of frames as the bytes of the layout's sample format. An integer sample is
    rounded and held inside its range."""
    if layout.is_float:
        return values.astype(np.dtype("<f4")).tobytes()
    limit = 1 << (layout.bits - 1)
    whole = np.clip(np.rint(values), -limit, limit - 1)
    if layout.bits != 24:
        return whole.astype(np.dtype(f"<i{layout.bits // 8}")).tobytes()
    packed = whole.astype(np.int32).reshape(-1) & 0xFFFFFF
    parts = np.empty((len(packed), 3), np.uint8)
    parts[:, 0] = packed & 0xFF
    parts[:, 1] = (packed >> 8) & 0xFF
    parts[:, 2] = packed >> 16
    return parts.tobytes()


def write_corrected_stem(stem_path: Path, anchors, corrected_path: Path) -> wav.WavLayout:
    """Writes a stem resampled along its anchors, and returns the new file's layout.

    Frame n of the new file is the sound at plate time n over the stem's nominal rate, so
    the file starts at plate time 0, plays at the nominal rate, and ends at the plate time of
    the stem's end. Its sample rate, channels and sample format are the stem's. A frame is
    read between the stem's frames with a Catmull-Rom cubic through the four around it, which
    passes through the stem's own samples. The file is written under another name and
    renamed, so one that exists is whole. Raises OSError or wav.WavError.
    """
    layout = wav.read_layout(stem_path)
    rate = layout.sample_rate
    frame_count = convert.corrected_stem_frame_count(anchors, rate, layout.frame_count)
    covering = convert.anchors_covering(anchors, 0.0, frame_count * 1.0e6 / rate)
    anchor_frames = [frame for frame, _ in covering]
    anchor_times = [time for _, time in covering]

    corrected_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = corrected_path.with_name(corrected_path.name + ".part")
    try:
        with open(stem_path, "rb") as source, open(part_path, "wb") as target:
            target.write(wav.header(layout, frame_count))
            for first in range(0, frame_count, _RESAMPLE_BLOCK_FRAMES):
                last = min(first + _RESAMPLE_BLOCK_FRAMES, frame_count)
                times = np.arange(first, last, dtype=np.float64) * (1.0e6 / rate)
                positions = np.interp(times, anchor_times, anchor_frames)
                whole = np.floor(positions).astype(np.int64)
                t = (positions - whole)[:, None]
                # The cubic reads one frame before a position's own and two after
                base = int(whole[0]) - 1
                frames = _read_stem_frames(source, layout, base, int(whole[-1]) + 3)
                index = whole - base
                before, here, after, beyond = frames[index - 1], frames[index], frames[index + 1], frames[index + 2]
                values = here + 0.5 * t * (
                    after - before
                    + t * (2.0 * before - 5.0 * here + 4.0 * after - beyond + t * (3.0 * (here - after) + beyond - before))
                )
                target.write(_encode_stem_frames(values, layout))
            if (frame_count * layout.frame_bytes) % 2:
                target.write(b"\0")
        os.replace(part_path, corrected_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise
    return wav.read_layout(corrected_path)


def _current_corrected_stem(shot: Shot, stem, corrected_path: Path) -> wav.WavLayout | None:
    """The layout of a corrected stem that can be used as it is: newer than the stem and
    than shot.json, in the stem's sample format and of the length the anchors give."""
    if not corrected_path.is_file():
        return None
    written = corrected_path.stat().st_mtime_ns
    for source in (stem.path, shot.folder / MANIFEST_NAME):
        if source.is_file() and source.stat().st_mtime_ns >= written:
            return None
    try:
        layout = wav.read_layout(stem.path)
        found = wav.read_layout(corrected_path)
    except (OSError, wav.WavError):
        return None
    same_format = (found.sample_rate, found.channel_count, found.bits, found.is_float) == (
        layout.sample_rate,
        layout.channel_count,
        layout.bits,
        layout.is_float,
    )
    expected = convert.corrected_stem_frame_count(stem.anchors, layout.sample_rate, layout.frame_count)
    return found if same_format and found.frame_count == expected else None


def _stem_strip_file(shot: Shot, stem, report: ImportReport) -> Path:
    """The file a stem's strip plays: the stem, or its copy resampled along the anchors when
    the stem drifts from the plate by more than STEM_DRIFT_TOLERANCE_MS. Says in the report
    how far the stem drifts and what was done about it."""
    if len(stem.anchors) < 2:
        report.info(
            f"The audio stem '{stem.label}' has too few anchors to measure its drift against the plate. "
            "Its strip plays the stem as recorded."
        )
        return stem.path

    def offset(value_ms):
        return f"{abs(value_ms):.1f} ms {'after' if value_ms >= 0.0 else 'before'}"

    at_end = convert.stem_offset_ms(stem.anchors, stem.sample_rate, shot.frames[-1].time_us)
    worst = convert.stem_worst_offset_ms(stem.anchors, stem.sample_rate, stem.frame_count)
    measured = (
        f"The audio stem '{stem.label}' ran at {stem_measured_rate(stem):.2f} Hz against a nominal "
        f"{stem.sample_rate} Hz. Played at the nominal rate, its sound is {offset(at_end)} the picture at the end "
        f"of the shot, and {offset(worst)} it where the two are furthest apart."
    )
    if abs(worst) <= STEM_DRIFT_TOLERANCE_MS:
        report.info(
            f"{measured} That is within the {STEM_DRIFT_TOLERANCE_MS:g} ms the import leaves alone, "
            "so its strip plays the stem as recorded."
        )
        return stem.path

    corrected_path = corrected_stem_path(shot, stem)
    shown = "/".join(CORRECTED_STEMS_FOLDER + (corrected_path.name,))
    try:
        layout = _current_corrected_stem(shot, stem, corrected_path)
        how = "found" if layout is not None else "wrote"
        if layout is None:
            layout = write_corrected_stem(stem.path, stem.anchors, corrected_path)
        end_time_us = convert.stem_end_time_us(stem.anchors, wav.read_layout(stem.path).frame_count)
    except (OSError, wav.WavError) as error:
        report.warn(
            f"The audio stem '{stem.label}' is not corrected, since '{shown}' could not be made: {str(error).rstrip('.')}. "
            f"{measured} Its strip plays the stem as recorded."
        )
        return stem.path

    residual_ms = (layout.frame_count / layout.sample_rate - end_time_us / 1.0e6) * 1000.0
    report.info(
        f"{measured} Its strip plays '{shown}', which the import {how} in the shot folder: the stem resampled "
        f"along its anchors, whose end is {abs(residual_ms):.3f} ms {'after' if residual_ms >= 0.0 else 'before'} "
        "the plate time the anchors give the stem's end."
    )
    return corrected_path


def _new_sound_strip(editor, name: str, path: Path, channel: int, start_frame: int):
    """A sound strip of a file, or None for a file Blender cannot read as sound."""
    strip = editor.strips.new_sound(name=name, filepath=str(path), channel=channel, frame_start=start_frame)
    # A file Blender cannot decode still gives a strip, one frame long, around a sound with no rate
    if strip.sound is not None and strip.sound.samplerate > 0:
        return strip
    sound = strip.sound
    editor.strips.remove(strip)
    if sound is not None and sound.users == 0:
        bpy.data.sounds.remove(sound)
    return None


def add_sound_strips(scene, shot: Shot, plate_rate: float, report: ImportReport, label: str = ""):
    """One sound strip per audio stem in the scene's sequencer, each on a channel of its own.

    A stem's frame 0 is plate time 0, and so is a corrected stem's, so every strip starts on
    the scene frame that shows the plate frame presented at that time. A strip plays at its
    file's own rate. A stem that drifts from the plate plays from its copy resampled along
    the anchors, which the import writes into the shot folder, or from the stem itself when
    that copy cannot be written.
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

        strip_file = _stem_strip_file(shot, stem, report)
        if editor is None:
            editor = scene.sequence_editor_create()
        # Above whatever the sequencer already holds
        channel = max((strip.channel for strip in editor.strips), default=0) + 1
        strip = _new_sound_strip(editor, stem.label, strip_file, channel, start_frame)
        if strip is None and strip_file != stem.path:
            report.warn(
                f"The corrected copy of the audio stem '{stem.label}' could not be read as sound. "
                "Its strip plays the stem as recorded."
            )
            strip_file = stem.path
            strip = _new_sound_strip(editor, stem.label, strip_file, channel, start_frame)
        if strip is None:
            report.warn(
                f"The audio stem '{stem.label}' is skipped: its file '{stem.path.name}' could not be read as sound."
            )
            continue

        if strip.sound.users == 1:
            _relabel(strip.sound, label)
        report.sound_strips.append(strip)
        if strip_file != stem.path:
            report.corrected_stems.append(strip_file)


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


@dataclass
class _Movie:
    """A texture movie loaded for one scene, and how many frames of it play."""

    image: object
    frame_count: int


def _load_movie(texture: ShotTexture, plate_frame_count: int, report: ImportReport, label: str):
    """(movie, "") for the texture's movie, or None and the reason when it cannot be loaded."""
    if not texture.path.is_file():
        return None, f"its texture movie '{texture.path.name}' is missing from the shot folder"
    try:
        image = bpy.data.images.load(str(texture.path), check_existing=False)
    except RuntimeError as error:
        return None, f"its texture movie '{texture.path.name}' could not be loaded: {error}"
    _relabel(image, label)
    image.source = "MOVIE"
    # The pictures are sRGB encoded, and a movie has no alpha channel. A colour and alpha
    # movie's alpha is the grey of its right half, read as a colour like the rest.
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
    if texture.layout == TEXTURE_LAYOUT_COLOR_ALPHA and image.size[0] and image.size[0] != 2 * texture.width:
        report.warn(
            f"The texture movie '{texture.path.name}' is {image.size[0]} pixels wide, and a colour and alpha movie "
            f"of a picture {texture.width} wide is {2 * texture.width}."
        )
    return _Movie(image, max(1, frame_count)), ""


def _movie_for(movies: dict, texture: ShotTexture, plate_frame_count: int, report: ImportReport, label: str):
    """The texture's movie, loaded once for the scene however many materials play it."""
    if texture.name not in movies:
        movies[texture.name] = _load_movie(texture, plate_frame_count, report, label)
    return movies[texture.name]


def _movie_node(tree, movie: _Movie, vector, location):
    """An Image Texture that plays the movie in time with the plate, read at a vector socket."""
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.location = location
    picture.image = movie.image
    picture.interpolation = "Linear"
    picture.extension = "EXTEND"
    # Movie frame N goes with plate frame N, and the plate's first frame is on PLATE_FIRST_FRAME
    picture.image_user.frame_start = PLATE_FIRST_FRAME
    picture.image_user.frame_offset = 0
    picture.image_user.frame_duration = movie.frame_count
    picture.image_user.use_cyclic = False
    picture.image_user.use_auto_refresh = True
    tree.links.new(vector, picture.inputs["Vector"])
    return picture


def _picture_vectors(tree, texture: ShotTexture, location):
    """(colour vector, alpha vector) sockets that read the texture's movie by the mesh's UVs.

    An opaque movie is read by the UVs as they are, and has no alpha vector. A colour and
    alpha movie holds the colour in its left half and the alpha in its right, so the picture's
    u goes to u / 2 for the colour and 1 / 2 + u / 2 for the alpha, kept within the picture's
    pixel centres so a filtered read at its edge takes nothing from the other half.
    """
    nodes = tree.nodes
    x, y = location
    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (x, y)
    uv = coordinates.outputs["UV"]
    if texture.layout != TEXTURE_LAYOUT_COLOR_ALPHA:
        return uv, None

    separate = nodes.new("ShaderNodeSeparateXYZ")
    separate.location = (x + 200, y)
    tree.links.new(uv, separate.inputs["Vector"])
    clamp = nodes.new("ShaderNodeClamp")
    clamp.location = (x + 400, y)
    clamp.inputs["Min"].default_value, clamp.inputs["Max"].default_value = convert.picture_u_range(texture.width)
    tree.links.new(separate.outputs["X"], clamp.inputs["Value"])

    def half(offset, row):
        scale = nodes.new("ShaderNodeMath")
        scale.location = (x + 600, y + row)
        scale.operation = "MULTIPLY_ADD"
        tree.links.new(clamp.outputs["Result"], scale.inputs[0])
        scale.inputs[1].default_value = 0.5
        scale.inputs[2].default_value = offset
        combine = nodes.new("ShaderNodeCombineXYZ")
        combine.location = (x + 800, y + row)
        tree.links.new(scale.outputs["Value"], combine.inputs["X"])
        tree.links.new(separate.outputs["Y"], combine.inputs["Y"])
        return combine.outputs["Vector"]

    return half(0.0, 0), half(0.5, -300)


def _picture_material(texture: ShotTexture, movie: _Movie, label: str, casts_shadow: bool = False):
    """A quad's, a box's or a model's material: an emission of the texture's movie, played one
    movie frame per plate frame from the scene frame that shows the plate's first frame. Of a
    colour and alpha movie it shows the colour, uncut.

    A shape that casts a shadow is seen by every ray, so its emission's strength is the Light
    Path node's Is Camera Ray, as a surface's is: it shows its picture, shadows the scene as a
    black body, and gives it no light. That material is named '<texture> Shadow Caster'.
    """
    name = f"{texture.name} Shadow Caster" if casts_shadow else texture.name
    material = bpy.data.materials.new(_name(name, label))
    material.use_backface_culling = False
    tree = material.node_tree
    tree.nodes.clear()

    color_vector, _ = _picture_vectors(tree, texture, (-1500, 0))
    picture = _movie_node(tree, movie, color_vector, (-500, 0))
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.location = (-200, 0)
    emission.inputs["Strength"].default_value = 1.0
    if casts_shadow:
        # No ray but the camera's gets light from it, so sampling it as a light is wasted
        material.cycles.emission_sampling = "NONE"
        light_path = tree.nodes.new("ShaderNodeLightPath")
        light_path.location = (-500, 300)
        tree.links.new(light_path.outputs["Is Camera Ray"], emission.inputs["Strength"])
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (100, 0)
    tree.links.new(picture.outputs["Color"], emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _surface_material(surface: ShotSurface, texture: ShotTexture, movie: _Movie, label: str):
    """A surface's material: the picture as an emission the camera alone sees, cut out where
    the picture's alpha is under the surface's cutoff.

    The emission's strength is the Light Path node's Is Camera Ray, 1 for a camera ray and 0
    for any other. So the surface shows its picture and gives the scene no light, and to the
    rays that light the scene it is a black body with holes: it shadows what is behind its
    opaque parts and lets the light through the cut ones. Hiding it from those rays instead
    would lose the shadow of the world's light, which Cycles gathers along them.

    The alpha is the grey of the movie's right half. The image is read as sRGB, so the grey
    reaches the shader linearised, and the cutoff it is held against is linearised the same
    way (convert.srgb_to_linear). Alpha at the cutoff is opaque, and a cutoff of 0 cuts
    nothing. An opaque movie has no alpha half and is not cut.

    A surface that is not double sided is transparent from behind, by Geometry Backfacing,
    since Cycles takes no notice of use_backface_culling, which is set as well. That holds for
    camera rays alone (Backfacing times Is Camera Ray). A shadow ray runs from the catcher
    toward the light, so it meets from behind the very face the light falls on, and a cut for
    every ray would take the shadow of a surface lit from in front.
    """
    material = bpy.data.materials.new(_name(surface.name, label))
    material.use_backface_culling = not surface.double_sided
    # No ray but the camera's gets light from it, so sampling it as a light is wasted
    material.cycles.emission_sampling = "NONE"
    tree = material.node_tree
    nodes = tree.nodes
    nodes.clear()

    color_vector, alpha_vector = _picture_vectors(tree, texture, (-1500, 0))
    picture = _movie_node(tree, movie, color_vector, (-500, 0))
    light_path = nodes.new("ShaderNodeLightPath")
    light_path.location = (-500, 300)
    emission = nodes.new("ShaderNodeEmission")
    emission.location = (-200, 0)
    tree.links.new(picture.outputs["Color"], emission.inputs["Color"])
    tree.links.new(light_path.outputs["Is Camera Ray"], emission.inputs["Strength"])
    shown = emission.outputs["Emission"]

    if alpha_vector is not None or not surface.double_sided:
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        transparent.location = (-200, -300)
        clear = transparent.outputs["BSDF"]
    if alpha_vector is not None:
        alpha = _movie_node(tree, movie, alpha_vector, (-500, -300))
        # Nothing below the cutoff, and whole from the cutoff up, the cutoff included
        below = nodes.new("ShaderNodeMath")
        below.location = (-200, -150)
        below.operation = "LESS_THAN"
        tree.links.new(alpha.outputs["Color"], below.inputs[0])
        below.inputs[1].default_value = convert.srgb_to_linear(surface.alpha_cutoff)
        shown = _join_shaders(tree, "ShaderNodeMixShader", shown, clear, (100, 0), factor=below.outputs["Value"])
    if not surface.double_sided:
        geometry = nodes.new("ShaderNodeNewGeometry")
        geometry.location = (-200, -500)
        behind = nodes.new("ShaderNodeMath")
        behind.location = (100, -300)
        behind.operation = "MULTIPLY"
        tree.links.new(geometry.outputs["Backfacing"], behind.inputs[0])
        tree.links.new(light_path.outputs["Is Camera Ray"], behind.inputs[1])
        shown = _join_shaders(tree, "ShaderNodeMixShader", shown, clear, (300, 0), factor=behind.outputs["Value"])

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (500, 0)
    tree.links.new(shown, output.inputs["Surface"])
    return material


def _faces_mesh(name: str, faces: list):
    """A mesh of quads built in a shape's own space. Each face is four (position, uv) corners."""
    mesh = bpy.data.meshes.new(name)
    positions = [position for face in faces for position, _ in face]
    mesh.from_pydata(positions, [], [tuple(range(4 * index, 4 * index + 4)) for index in range(len(faces))])
    uvs = [uv for face in faces for _, uv in face]
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv_layer.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    return mesh


def _shape_picture(
    shape, textures: dict, movies: dict, materials: dict, plate_frame_count: int, report, label: str, without: str
):
    """The picture material of a shape that shows one of the shot's textures, or None for a
    shape with no picture or whose movie cannot be loaded. The second gets a warning, which
    says what the shape is without its picture.

    materials holds the scene's picture materials by (texture name, casts shadow), so the
    shapes that show one texture the same way share one material.
    """
    if shape.texture is None:
        return None
    texture = textures[shape.texture]
    movie, reason = _movie_for(movies, texture, plate_frame_count, report, label)
    if movie is None:
        report.warn(f"The shape '{shape.name}' {without}: {reason}.")
        return None
    key = (shape.texture, shape.casts_shadow)
    if key not in materials:
        materials[key] = _picture_material(texture, movie, label, shape.casts_shadow)
    return materials[key]


def _picture_card(
    collection, shot: Shot, shape, faces, plate_frame_count, report, label, movies, materials, plate_rate
):
    """A quad's plane or a box's mesh, built in the shape's own space and showing its picture."""
    name = _name(shape.name, label)
    obj = bpy.data.objects.new(name, _faces_mesh(name, faces))
    collection.objects.link(obj)
    obj.matrix_world = Matrix(convert.shape_matrix_to_blender(shape.local_to_world))
    _key_track(obj, shape.name, shape.track, convert.shape_matrix_to_blender, shot, plate_rate, report, label)
    if not shape.casts_shadow:
        for visibility in SHAPE_HIDDEN_FROM_RAYS:
            setattr(obj, visibility, False)

    textures = {texture.name: texture for texture in shot.textures}
    material = _shape_picture(shape, textures, movies, materials, plate_frame_count, report, label, "is dark")
    if material is None and shape.texture is None:
        report.info(f"The shape '{shape.name}' has no picture, so it is dark.")
    obj.data.materials.append(material if material is not None else _no_picture_material(label))
    return obj


def add_shapes(
    collection,
    shot: Shot,
    plate_frame_count: int,
    report: ImportReport,
    label: str = "",
    movies: dict | None = None,
    materials: dict | None = None,
    plate_rate: float = 0.0,
):
    """A plane per quad shape, showing its texture movie as an emission.

    A quad that moved during the shot is keyed from its track (_key_track), on the frames the
    camera is keyed on at plate_rate.

    A plane is a picture card and nothing more: it is not a shadow catcher and it renders both
    faces. One that casts no shadow is seen only by the camera, so it neither shadows nor
    lights the catchers whose pass darkens the plate. One that casts a shadow is seen by every
    ray, as a black body to all but the camera's, so it shadows the scene and gives it no
    light, as a surface does. Each texture gets one material for the shapes that cast a shadow
    and one for those that do not.

    movies holds the scene's texture movies by texture name, and materials its picture
    materials, so the boxes, the models and the surfaces play the same images.
    """
    movies = {} if movies is None else movies
    materials = {} if materials is None else materials
    for shape in shot.shapes:
        faces = [convert.quad_corners(shape.width, shape.height)]
        report.shapes.append(
            _picture_card(
                collection, shot, shape, faces, plate_frame_count, report, label, movies, materials, plate_rate
            )
        )


def add_boxes(
    collection,
    shot: Shot,
    plate_frame_count: int,
    report: ImportReport,
    label: str = "",
    movies: dict | None = None,
    materials: dict | None = None,
    plate_rate: float = 0.0,
):
    """A mesh per box shape, each of its six faces showing the whole picture as the editor
    lays it on (convert.box_faces). Its material and its shadow are a quad's."""
    movies = {} if movies is None else movies
    materials = {} if materials is None else materials
    for box in shot.boxes:
        faces = convert.box_faces(box.size_x, box.size_y, box.size_z)
        report.boxes.append(
            _picture_card(
                collection, shot, box, faces, plate_frame_count, report, label, movies, materials, plate_rate
            )
        )


def _file_name(datablock, label: str) -> str:
    """The name a file gave a datablock, without Blender's numbering and the shot's label."""
    name = _DUPLICATE_SUFFIX.sub("", datablock.name)
    if label and name.endswith(f" ({label})"):
        name = name[: -len(f" ({label})")]
    return _DUPLICATE_SUFFIX.sub("", name)


def _remove_import(imported: list, root):
    """Removes what a glTF import brought in, the datablocks with the objects."""
    brought = {obj.data for obj in imported if obj.data is not None}
    brought |= {slot.material for obj in imported for slot in obj.material_slots if slot.material is not None}
    bpy.data.batch_remove(imported + [root])
    bpy.data.batch_remove([datablock for datablock in brought if datablock.users == 0])


def add_models(
    context,
    collection,
    shot: Shot,
    plate_frame_count: int,
    report: ImportReport,
    label: str = "",
    movies: dict | None = None,
    materials: dict | None = None,
    plate_rate: float = 0.0,
):
    """The meshes of each model shape, imported and placed as the shot's other meshes are,
    under an empty named '<name> Root'.

    A model keeps the materials of its file, which the scene lights, unless a picture is
    bound to it. Then the picture's material replaces every material of every mesh, read
    through each mesh's own UVs, as the editor draws it. A model is not a shadow catcher.
    One that casts no shadow is seen by the camera alone. Its objects, meshes and materials
    are named '<shape name> <the file's name>'.
    """
    textures = {texture.name: texture for texture in shot.textures}
    movies = {} if movies is None else movies
    materials = {} if materials is None else materials
    for model in shot.models:
        if not model.mesh_path.is_file():
            report.warn(
                f"The shape '{model.name}' is skipped: its mesh '{model.mesh_path.name}' is missing from the shot."
            )
            continue
        root, imported = _import_gltf(collection, model.mesh_path, model.name, model.local_to_world, label)
        if root is None:
            report.warn(f"The shape '{model.name}' is skipped: its mesh '{model.mesh_path.name}' {imported}.")
            continue
        meshes = [obj for obj in imported if obj.type == "MESH"]
        if not meshes:
            _remove_import(imported, root)
            report.warn(f"The shape '{model.name}' is skipped: its mesh '{model.mesh_path.name}' holds no mesh.")
            continue

        material = _shape_picture(
            model, textures, movies, materials, plate_frame_count, report, label, "keeps its own materials"
        )
        replaced = set()
        for obj in meshes:
            if material is not None:
                replaced |= {slot.material for slot in obj.material_slots if slot.material is not None}
                obj.data.materials.clear()
                obj.data.materials.append(material)
            if not model.casts_shadow:
                for visibility in SHAPE_HIDDEN_FROM_RAYS:
                    setattr(obj, visibility, False)
        # A material the picture took the place of has no user left
        bpy.data.batch_remove([datablock for datablock in replaced if datablock.users == 0])

        # The file's own names go after the shape's, so two shapes of one model keep names of
        # their own
        own = {obj.data for obj in meshes}
        if material is None:
            own |= {slot.material for obj in meshes for slot in obj.material_slots if slot.material is not None}
        for datablock in imported + list(own):
            datablock.name = _name(f"{model.name} {_file_name(datablock, label)}", label)
        report.models.append(root)
        _key_track(
            root, f"{model.name} Root", model.track, convert.mesh_matrix_to_blender, shot, plate_rate, report, label
        )

    if shot.models:
        # The meshes' world matrices follow their new parents
        context.view_layer.update()


def _stencil_faces(stencil: ShotStencil):
    if stencil.kind == STENCIL_KIND_QUAD:
        return [convert.quad_corners(*stencil.size)]
    return convert.box_faces(*stencil.size)


def add_stencils(collection, shot: Shot, report: ImportReport, label: str = "", plate_rate: float = 0.0):
    """A mesh per quad or box stencil, a shadow catcher with the catcher material, as the
    shot's occlusion meshes are: it takes the character's shadow and hides what stands behind
    it. It does so from every side. A stencil's cull mode and a quad's single side are named
    in the report and not applied.
    """
    for stencil in shot.stencils:
        name = _name(stencil.name, label)
        obj = bpy.data.objects.new(name, _faces_mesh(name, _stencil_faces(stencil)))
        collection.objects.link(obj)
        obj.matrix_world = Matrix(convert.shape_matrix_to_blender(stencil.local_to_world))
        _key_track(obj, stencil.name, stencil.track, convert.shape_matrix_to_blender, shot, plate_rate, report, label)
        obj.is_shadow_catcher = True
        obj.data.materials.append(_catcher_material())
        report.stencils.append(obj)

        unapplied = []
        if stencil.cull_mode != "none":
            unapplied.append(f"the cull mode '{stencil.cull_mode}'")
        if stencil.kind == STENCIL_KIND_QUAD and not stencil.double_sided:
            unapplied.append("a single side")
        if unapplied:
            report.info(
                f"The stencil '{stencil.name}' has {' and '.join(unapplied)}, which the import does not apply: "
                "it hides and catches shadows from every side."
            )


def add_surfaces(
    context,
    collection,
    shot: Shot,
    plate_frame_count: int,
    report: ImportReport,
    label: str = "",
    movies: dict | None = None,
    plate_rate: float = 0.0,
):
    """A mesh per surface shape, showing its texture movie as an emission cut out by its alpha.

    The mesh is the surface's glTF file, imported and placed as the shot's other meshes are,
    and named after the surface. It is not a shadow catcher and takes no light. A surface
    that casts a shadow is seen by every ray, as a black body to all but the camera's, so it
    shadows the catchers through its cutout and lights nothing. One that casts none is seen
    by the camera alone, as a quad is. Each surface has a material of its own. A surface
    with no picture to show has the plain dark material in its place: it is lit like any
    object, and its whole mesh casts a shadow.
    """
    textures = {texture.name: texture for texture in shot.textures}
    movies = {} if movies is None else movies
    for surface in shot.surfaces:
        if not surface.mesh_path.is_file():
            report.warn(
                f"The shape '{surface.name}' is skipped: its mesh '{surface.mesh_path.name}' is missing from the shot."
            )
            continue
        root, imported = _import_gltf(collection, surface.mesh_path, surface.name, surface.local_to_world, label)
        if root is None:
            report.warn(f"The shape '{surface.name}' is skipped: its mesh '{surface.mesh_path.name}' {imported}.")
            continue
        meshes = [obj for obj in imported if obj.type == "MESH"]
        if not meshes:
            # What the file brought in goes with its objects, so nothing is left without a user
            _remove_import(imported, root)
            report.warn(f"The shape '{surface.name}' is skipped: its mesh '{surface.mesh_path.name}' holds no mesh.")
            continue

        material = None
        if surface.texture is None:
            report.info(f"The shape '{surface.name}' has no picture, so it is dark.")
        else:
            texture = textures[surface.texture]
            movie, reason = _movie_for(movies, texture, plate_frame_count, report, label)
            if movie is None:
                report.warn(f"The shape '{surface.name}' is dark: {reason}.")
            else:
                material = _surface_material(surface, texture, movie, label)
                if texture.layout != TEXTURE_LAYOUT_COLOR_ALPHA:
                    report.info(
                        f"The shape '{surface.name}' shows the texture '{texture.name}', which has no alpha, "
                        "so its picture is not cut out."
                    )
        if material is None:
            material = _no_picture_material(label)

        name = _name(surface.name, label)
        for obj in meshes:
            obj.data.materials.clear()
            obj.data.materials.append(material)
            if not surface.casts_shadow:
                for visibility in SHAPE_HIDDEN_FROM_RAYS:
                    setattr(obj, visibility, False)
        meshes[0].name = name
        meshes[0].data.name = name
        report.surfaces.append(meshes[0])
        # The empty carries the surface's transform over the shot. The mesh is the one the
        # surface had when the shot began.
        _key_track(
            root, f"{surface.name} Root", surface.track, convert.mesh_matrix_to_blender, shot, plate_rate, report, label
        )

    if shot.surfaces:
        # The meshes' world matrices follow their new parents
        context.view_layer.update()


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
    """A spot light per light of the shot, where the light stood when the shot began, and
    keyed from its track when it moved.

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
        _key_track(obj, light.name, light.track, convert.light_matrix_to_blender, shot, plate_rate, report, label)
        report.lights.append(obj)


def _pixel_grid_material(grid: ShotPixelGrid, image, rows_by_frame: list, name: str, label: str):
    """A pixel grid's material: an emission of the grid's image, read at the pixel's column by
    the face's UVs and at the current plate frame's row by a Mapping node.

    Each face's UVs all sit at (the centre of its pixel's column, 0), and the Mapping node's
    Location adds the v of the centre of the row the image holds for the plate frame in view.
    That v is keyed on every scene frame and held, so a frame on which the plate repeats
    reads its row again. rows_by_frame is the plate frame in view on each scene frame from 1.

    The strength is convert.pixel_grid_emission_strength from the panel's front and nothing
    from its back, and every ray sees the panel, so it shows to the camera and lights the scene.
    """
    material = bpy.data.materials.new(name)
    material.use_backface_culling = False
    material.cycles.emission_sampling = "FRONT"
    tree = material.node_tree
    nodes = tree.nodes
    nodes.clear()

    coordinates = nodes.new("ShaderNodeTexCoord")
    coordinates.location = (-900, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    mapping.vector_type = "POINT"
    picture = nodes.new("ShaderNodeTexImage")
    picture.location = (-500, 0)
    picture.image = image
    # One texel per pixel and per frame: nothing of a neighbour, in the grid or in time
    picture.interpolation = "Closest"
    picture.extension = "EXTEND"
    geometry = nodes.new("ShaderNodeNewGeometry")
    geometry.location = (-500, -350)
    strength = convert.pixel_grid_emission_strength(grid.max_wattage, grid.lumens_per_watt, grid.pixel_size_mm)
    front = nodes.new("ShaderNodeMath")
    front.location = (-300, -350)
    front.operation = "MULTIPLY_ADD"
    # strength from the front, where Backfacing is 0, and nothing from the back
    front.inputs[1].default_value = -strength
    front.inputs[2].default_value = strength
    emission = nodes.new("ShaderNodeEmission")
    emission.location = (-100, 0)
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (100, 0)
    tree.links.new(coordinates.outputs["UV"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs["Vector"], picture.inputs["Vector"])
    tree.links.new(picture.outputs["Color"], emission.inputs["Color"])
    tree.links.new(geometry.outputs["Backfacing"], front.inputs[0])
    tree.links.new(front.outputs["Value"], emission.inputs["Strength"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    values = [convert.pixel_grid_row_v(plate_frame, grid.image_rows) for plate_frame in rows_by_frame]
    location = mapping.inputs["Location"]
    location.default_value = (0.0, values[0], 0.0)
    action = bpy.data.actions.new(_name(f"{grid.name} Pixels", label))
    tree.animation_data_create().action = action
    key_frames = [float(number) for number in range(1, len(values) + 1)]
    _set_fcurve(action, tree, location.path_from_id("default_value"), 1, key_frames, values, interpolation="CONSTANT")
    return material


def add_pixel_grids(collection, shot: Shot, plate_rate: float, report: ImportReport, label: str = ""):
    """A panel per pixel grid of the shot, where the grid stood when the shot began and keyed
    from its track when it moved: one mesh with a face per pixel, in the grid's own space, lit
    from the grid's image.

    Each scene frame reads the image row of the plate frame the camera is keyed on for it, so
    the panel changes on the frame the plate shows the change, as a spot light's keys do.
    """
    if not shot.pixel_grids:
        return
    rows_by_frame = plate_frames_by_frame(shot, plate_rate)
    for grid in shot.pixel_grids:
        name = _name(grid.name, label)
        try:
            image = bpy.data.images.load(str(grid.pixels_path), check_existing=False)
        except RuntimeError as error:
            report.warn(
                f"The pixel grid '{grid.name}' is skipped: its image '{grid.pixels_path.name}' could not be loaded: {error}"
            )
            continue
        _relabel(image, label)
        image.colorspace_settings.name = PIXEL_GRID_COLORSPACE
        image.alpha_mode = "NONE"

        faces = convert.pixel_grid_faces(grid.columns, grid.rows, grid.pixel_size_mm, grid.pixel_separation_mm)
        obj = bpy.data.objects.new(
            name, _faces_mesh(name, [[(corner, (u, 0.0)) for corner in corners] for corners, u in faces])
        )
        collection.objects.link(obj)
        obj.matrix_world = Matrix(convert.shape_matrix_to_blender(grid.local_to_world))
        _key_track(obj, grid.name, grid.track, convert.shape_matrix_to_blender, shot, plate_rate, report, label)
        obj.data.materials.append(_pixel_grid_material(grid, image, rows_by_frame, name, label))
        report.pixel_grids.append(obj)

        past = sum(1 for plate_frame in set(rows_by_frame) if plate_frame >= grid.image_rows)
        if past:
            report.warn(
                f"The pixel grid '{grid.name}' has no image row for {past} plate frame(s) past its "
                f"{grid.image_rows}, which show the last row."
            )
        strength = convert.pixel_grid_emission_strength(grid.max_wattage, grid.lumens_per_watt, grid.pixel_size_mm)
        report.info(
            f"The pixel grid '{grid.name}' is a panel of {grid.columns} by {grid.rows} pixels, each an emission of "
            f"strength {strength:.3g} at full white."
        )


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


def build_scene(
    context,
    shot: Shot,
    with_compositor: bool = True,
    scene=None,
    label: str = "",
    avatar_shading: str = AVATAR_SHADING_TOON,
    with_matte: bool = True,
) -> ImportReport:
    """Builds the shot into a scene, the context's own when scene is None.

    with_matte applies the shot's occlusion matte in the composite, when the shot has one and
    with_compositor is on. It adds a view layer, so a render can take up to twice as long.

    avatar_shading is AVATAR_SHADING_TOON, which gives an avatar toon materials the scene
    lights, or AVATAR_SHADING_IMPORTED, which keeps the materials the VRM add-on makes.

    label is appended to the names the import gives its datablocks, so the scenes of one
    recording keep names of their own. The importers the build calls link into the context's
    scene and view layer, so the build runs with the target scene in the context.
    """
    if scene is None or scene == context.scene:
        return _build(context, context.scene, shot, with_compositor, label, avatar_shading, with_matte)
    window = context.window
    shown = window.scene if window is not None else None
    try:
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            return _build(bpy.context, scene, shot, with_compositor, label, avatar_shading, with_matte)
    finally:
        # The VRM add-on's import turns the window to the scene it imports into
        if window is not None and window.scene != shown:
            window.scene = shown


def _build(
    context, scene, shot: Shot, with_compositor: bool, label: str, avatar_shading: str, with_matte: bool
) -> ImportReport:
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
    _import_meshes(context, collection, shot, report, label, plate_rate)
    _import_avatars(context, collection, shot, plate_rate, report, label, avatar_shading)
    add_sound_strips(scene, shot, plate_rate, report, label)
    plate_frame_count = clip.frame_duration if clip is not None else 0
    movies = {}
    materials = {}
    add_shapes(collection, shot, plate_frame_count, report, label, movies, materials, plate_rate)
    add_boxes(collection, shot, plate_frame_count, report, label, movies, materials, plate_rate)
    add_models(context, collection, shot, plate_frame_count, report, label, movies, materials, plate_rate)
    add_surfaces(context, collection, shot, plate_frame_count, report, label, movies, plate_rate)
    add_stencils(collection, shot, report, label, plate_rate)
    add_lights(collection, shot, plate_rate, report, label)
    add_pixel_grids(collection, shot, plate_rate, report, label)
    if _build_world(scene, shot, label) is None:
        report.warn("The shot carries no lighting, so the world is unchanged. Light the scene by hand.")
    _build_key_light(collection, shot, label)
    if with_compositor and clip is not None:
        matte = None
        if shot.matte is not None and not with_matte:
            report.info("The shot has an occlusion matte, which this import leaves out.")
        elif shot.matte is not None and report.mesh_collection is None:
            report.warn(
                "The occlusion matte is not applied: the shot has no occlusion mesh that held still for it to correct."
            )
        elif shot.matte is not None:
            matte = _add_matte(scene, shot, plate_rate, report, label)
        compositor.build_plate_composite(scene, clip, _name(compositor.NODE_GROUP_NAME, label), matte)

    if not shot.meshes and not shot.stencils:
        report.warn("The shot carries no meshes or stencils, so nothing catches shadows or hides the character.")

    if report.tracked:
        names = ", ".join(f"'{obj.name}'" for obj in report.tracked)
        report.info(
            f"{len(report.tracked)} object(s) moved during the shot and are keyed on every frame from their "
            f"transform tracks: {names}."
        )

    return report


def build_recording(
    context,
    shots: list,
    with_compositor: bool = True,
    avatar_shading: str = AVATAR_SHADING_TOON,
    with_matte: bool = True,
) -> list:
    """One new scene per shot, named after its folder, each built as a single shot import
    builds its scene. Returns the report of each, in the order of shots.

    The window, when there is one, shows the first shot's scene afterwards.
    """
    reports = []
    for shot in shots:
        label = shot.folder.name
        scene = bpy.data.scenes.new(label)
        reports.append(
            build_scene(
                context,
                shot,
                with_compositor,
                scene=scene,
                label=label,
                avatar_shading=avatar_shading,
                with_matte=with_matte,
            )
        )
    if reports and context.window is not None:
        context.window.scene = reports[0].scene
    return reports
