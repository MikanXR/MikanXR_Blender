"""Builds a Blender scene from a loaded Mikan shot."""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

from . import compositor, convert
from .shot import Shot, frame_numbers, nominal_frame_rate, records_by_frame

COLLECTION_NAME = "Mikan Shot"
CAMERA_NAME = "Mikan Camera"
WORLD_NAME = "Mikan Environment"
CATCHER_MATERIAL_NAME = "Mikan Shadow Catcher"
KEY_LIGHT_NAME = "Mikan Key Light"

# Below this the estimate is close to uniform ambient and its key light direction means
# nothing, so no lamp is made from it
MIN_KEY_LIGHT_DIRECTIONALITY = 0.25


class ImportReport:
    """What the import made and what the user should know about it."""

    def __init__(self):
        self.camera = None
        self.mesh_roots = []
        self.warnings = []

    def warn(self, message: str):
        self.warnings.append(message)


def _ensure_collection(scene, name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def _set_fcurve(action, datablock, data_path, index, frames, values):
    fcurve = action.fcurve_ensure_for_datablock(datablock, data_path, index=index)
    points = fcurve.keyframe_points
    points.clear()
    points.add(len(frames))
    flat = [0.0] * (2 * len(frames))
    flat[0::2] = frames
    flat[1::2] = values
    points.foreach_set("co", flat)
    # Linear, since every frame is a measured key and nothing should ease between them
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    points.foreach_set("interpolation", [linear] * len(frames))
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


def _build_camera(scene, collection, shot: Shot, plate_rate: float, report: ImportReport):
    camera_data = bpy.data.cameras.new(CAMERA_NAME)
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = convert.SENSOR_WIDTH_MM
    camera_data.clip_start = 0.05
    camera_data.clip_end = 1000.0

    camera = bpy.data.objects.new(CAMERA_NAME, camera_data)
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

    object_action = bpy.data.actions.new(f"{CAMERA_NAME} Track")
    camera.animation_data_create().action = object_action
    for axis in range(3):
        _set_fcurve(object_action, camera, "location", axis, key_frames, [m[axis][3] for m in matrices])
    for component in range(4):
        _set_fcurve(
            object_action, camera, "rotation_quaternion", component, key_frames, [q[component] for q in quaternions]
        )

    data_action = bpy.data.actions.new(f"{CAMERA_NAME} Lens")
    camera_data.animation_data_create().action = data_action
    _set_fcurve(data_action, camera_data, "lens", 0, key_frames, lenses)
    _set_fcurve(data_action, camera_data, "shift_x", 0, key_frames, shifts_x)
    _set_fcurve(data_action, camera_data, "shift_y", 0, key_frames, shifts_y)

    report.camera = camera
    return camera


def _load_plate(shot: Shot, report: ImportReport):
    try:
        clip = bpy.data.movieclips.load(str(shot.plate_path))
    except RuntimeError as error:
        report.warn(f"The plate '{shot.plate_path.name}' could not be loaded: {error}")
        return None
    clip.frame_start = 1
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


def _import_meshes(context, collection, shot: Shot, report: ImportReport):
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

        root = bpy.data.objects.new(mesh.name, None)
        root.empty_display_size = 0.1
        collection.objects.link(root)
        root.matrix_world = Matrix(convert.mesh_matrix_to_blender(mesh.local_to_world))

        if material is None:
            material = _catcher_material()

        for obj in imported:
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


def _build_world(scene, shot: Shot):
    if shot.environment is None:
        return None

    world = bpy.data.worlds.new(WORLD_NAME)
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


def _build_key_light(collection, shot: Shot):
    lighting = shot.lighting
    if lighting is None or lighting.directionality < MIN_KEY_LIGHT_DIRECTIONALITY:
        return None
    to_light = Vector(convert.direction_to_blender(lighting.key_light_direction_world))
    if to_light.length < 1.0e-6:
        return None

    light_data = bpy.data.lights.new(KEY_LIGHT_NAME, "SUN")
    light_data.energy = 1.0
    light_data.angle = math.radians(5.0)
    light = bpy.data.objects.new(KEY_LIGHT_NAME, light_data)
    collection.objects.link(light)
    # A sun shines down its own -Z, so its +Z points at where the light comes from
    light.rotation_mode = "QUATERNION"
    light.rotation_quaternion = to_light.normalized().to_track_quat("Z", "Y")
    # The environment already carries this light's energy. The lamp is here for the user
    # who wants a sharper shadow than a low order environment gives, so it starts off.
    light.hide_render = True
    light.hide_viewport = True
    return light


def build_scene(context, shot: Shot, with_compositor: bool = True) -> ImportReport:
    report = ImportReport()
    scene = context.scene
    collection = _ensure_collection(scene, COLLECTION_NAME)

    # The plate comes first: which scene frame shows which plate frame depends on the rate
    # Blender reads from it, and the camera is keyed to match
    clip = _load_plate(shot, report)
    plate_rate = _plate_rate(shot, clip)
    _configure_scene(scene, shot, plate_rate)
    camera = _build_camera(scene, collection, shot, plate_rate, report)
    if clip is not None:
        _show_plate(camera, shot, clip, plate_rate, report)
    _import_meshes(context, collection, shot, report)
    if _build_world(scene, shot) is None:
        report.warn("The shot carries no lighting, so the world is unchanged. Light the scene by hand.")
    _build_key_light(collection, shot)
    if with_compositor and clip is not None:
        compositor.build_plate_composite(scene, clip)

    if not shot.meshes:
        report.warn("The shot carries no meshes, so nothing catches shadows or hides the character.")

    return report
