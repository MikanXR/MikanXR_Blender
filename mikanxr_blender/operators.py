"""File > Import > Mikan Shot."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import build_scene
from .shot import MANIFEST_NAME, ShotError, load_shot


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

    def execute(self, context):
        try:
            shot = load_shot(self.filepath)
        except ShotError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        report = build_scene.build_scene(context, shot, with_compositor=self.with_compositor)
        for warning in report.warnings:
            self.report({"WARNING"}, warning)
        for info in report.infos:
            self.report({"INFO"}, info)
        self.report(
            {"INFO"},
            f"Imported {shot.frame_count} camera frames, {len(report.mesh_roots)} meshes, "
            f"{len(report.avatars)} avatars and {len(report.sound_strips)} audio stems from {shot.folder.name}.",
        )
        return {"FINISHED"}


def _menu_entry(self, context):
    self.layout.operator(IMPORT_SCENE_OT_mikan_shot.bl_idname, text="Mikan Shot (shot.json)")


def register():
    bpy.utils.register_class(IMPORT_SCENE_OT_mikan_shot)
    bpy.types.TOPBAR_MT_file_import.append(_menu_entry)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_entry)
    bpy.utils.unregister_class(IMPORT_SCENE_OT_mikan_shot)
