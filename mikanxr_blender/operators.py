"""File > Import > Mikan Shot and File > Import > Mikan Recording."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import build_scene
from .shot import MANIFEST_NAME, RECORDING_MANIFEST_NAME, ShotError, load_recording, load_shot


def _report_import(operator, report: build_scene.ImportReport, shot):
    for warning in report.warnings:
        operator.report({"WARNING"}, warning)
    for info in report.infos:
        operator.report({"INFO"}, info)
    shapes = len(report.shapes) + len(report.boxes) + len(report.models) + len(report.surfaces)
    operator.report(
        {"INFO"},
        f"Imported {shot.frame_count} camera frames, {len(report.mesh_roots)} meshes, {len(report.stencils)} stencils, "
        f"{len(report.avatars)} avatars, {shapes} shapes, {len(report.lights)} spot lights, "
        f"{len(report.pixel_grids)} pixel grids and {len(report.sound_strips)} audio stems "
        f"from {shot.folder.name}.",
    )


_AVATAR_SHADING_ITEMS = [
    (
        build_scene.AVATAR_SHADING_TOON,
        "Toon, lit by the scene",
        "Give each MToon material of an avatar a Cycles toon material that the scene's lights and world light",
    ),
    (
        build_scene.AVATAR_SHADING_IMPORTED,
        "As imported",
        "Keep the materials the VRM add-on makes, which Cycles renders with their own colours whatever the lights do",
    ),
]


class IMPORT_SCENE_OT_mikan_shot(bpy.types.Operator, ImportHelper):
    """Build a scene from a shot folder exported by MikanXR"""

    bl_idname = "import_scene.mikan_shot"
    bl_label = "Import Mikan Shot"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default=MANIFEST_NAME, options={"HIDDEN"})

    with_compositor: BoolProperty(
        name="Composite Over Plate",
        description="Set up the compositor to lay the render over the plate",
        default=True,
    )
    with_matte: BoolProperty(
        name="Occlusion Matte",
        description=(
            "Correct the occlusion meshes' outlines with the shot's matte, when it has one. "
            "This adds a view layer, so a render can take up to twice as long"
        ),
        default=True,
    )
    avatar_shading: EnumProperty(
        name="Avatar Shading",
        description="The materials an avatar renders with",
        items=_AVATAR_SHADING_ITEMS,
        default=build_scene.AVATAR_SHADING_TOON,
    )

    def execute(self, context):
        try:
            shot = load_shot(self.filepath)
        except ShotError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        report = build_scene.build_scene(
            context,
            shot,
            with_compositor=self.with_compositor,
            avatar_shading=self.avatar_shading,
            with_matte=self.with_matte,
        )
        _report_import(self, report, shot)
        return {"FINISHED"}


# Blender keeps no reference to the strings a dynamic enum's items callback returns, so the
# last list is held here for as long as Blender may read it
_shot_items = []
_shot_items_path = None


def _recording_shot_items(self, context):
    global _shot_items, _shot_items_path
    if self.filepath != _shot_items_path:
        _shot_items_path = self.filepath
        try:
            recording = load_recording(self.filepath)
        except (ShotError, OSError):
            _shot_items = []
        else:
            _shot_items = [
                (shot.name, shot.name, f"Shot {shot.shot_index + 1}, scene {shot.scene or 'unnamed'}")
                for shot in recording.shots
            ]
    return _shot_items


class IMPORT_SCENE_OT_mikan_recording(bpy.types.Operator, ImportHelper):
    """Build one scene per shot from a recording folder exported by MikanXR"""

    bl_idname = "import_scene.mikan_recording"
    bl_label = "Import Mikan Recording"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default=RECORDING_MANIFEST_NAME, options={"HIDDEN"})

    with_compositor: BoolProperty(
        name="Composite Over Plate",
        description="Set up each scene's compositor to lay the render over the plate",
        default=True,
    )
    with_matte: BoolProperty(
        name="Occlusion Matte",
        description=(
            "Correct the occlusion meshes' outlines with each shot's matte, when it has one. "
            "This adds a view layer to the scene, so a render can take up to twice as long"
        ),
        default=True,
    )
    avatar_shading: EnumProperty(
        name="Avatar Shading",
        description="The materials an avatar renders with",
        items=_AVATAR_SHADING_ITEMS,
        default=build_scene.AVATAR_SHADING_TOON,
    )
    all_shots: BoolProperty(
        name="All Shots",
        description="Import every shot the recording holds",
        default=True,
    )
    shots: EnumProperty(
        name="Shots",
        description="The shots to import when not all of them are, by shot folder",
        items=_recording_shot_items,
        options={"ENUM_FLAG"},
    )

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = False
        layout.prop(self, "with_compositor")
        layout.prop(self, "with_matte")
        layout.prop(self, "avatar_shading")
        layout.prop(self, "all_shots")
        if not self.all_shots:
            column = layout.column(align=True)
            if _recording_shot_items(self, context):
                column.prop(self, "shots", expand=True)
            else:
                column.label(text="Choose a recording.json to list its shots.")

    def execute(self, context):
        try:
            recording = load_recording(self.filepath)
        except ShotError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        chosen = recording.shots if self.all_shots else [shot for shot in recording.shots if shot.name in self.shots]
        if not chosen:
            self.report({"ERROR"}, "No shot to import: the recording holds none, or none is chosen.")
            return {"CANCELLED"}

        # Every shot loads before any scene is made, so a broken shot leaves the file as it was
        shots = []
        for entry in chosen:
            try:
                shots.append(load_shot(entry.folder))
            except ShotError as error:
                self.report({"ERROR"}, f"The shot '{entry.name}' cannot be imported: {error}")
                return {"CANCELLED"}

        for warning in recording.warnings:
            self.report({"WARNING"}, warning)
        reports = build_scene.build_recording(
            context,
            shots,
            with_compositor=self.with_compositor,
            avatar_shading=self.avatar_shading,
            with_matte=self.with_matte,
        )
        for shot, report in zip(shots, reports):
            _report_import(self, report, shot)
        self.report(
            {"INFO"},
            f"Imported {len(shots)} of the {len(recording.shots)} shots in {recording.folder.name}, each into a scene of its own.",
        )
        return {"FINISHED"}


def _menu_entry(self, context):
    self.layout.operator(IMPORT_SCENE_OT_mikan_shot.bl_idname, text="Mikan Shot (shot.json)")
    self.layout.operator(IMPORT_SCENE_OT_mikan_recording.bl_idname, text="Mikan Recording (recording.json)")


_classes = (IMPORT_SCENE_OT_mikan_shot, IMPORT_SCENE_OT_mikan_recording)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(_menu_entry)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_entry)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
