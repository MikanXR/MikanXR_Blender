"""The default composite: the render laid over the plate."""

from __future__ import annotations

from dataclasses import dataclass

import bpy

NODE_GROUP_NAME = "Mikan Plate Composite"

# The object index of the occlusion meshes the matte corrects, those that held still, which
# the matte branch tells them by in the Object Index pass
MESH_PASS_INDEX = 7411

# A label is 0 where removed, 128 of 255 where kept and 255 where added. The masks are cut
# halfway between, so a label that reaches the node a little off its value keeps its meaning.
_REMOVED_BELOW = 0.25
_ADDED_ABOVE = 0.75

# The depth of a pixel that shows no occlusion mesh, the Depth pass's own value for nothing
_NO_MESH_DEPTH = 1.0e10

# What a shadow input reads when the engine has no Shadow Catcher pass, as EEVEE has none: a
# plate multiplied by it is as it was
_NO_SHADOW = (1.0, 1.0, 1.0, 1.0)

# Added to the band about a mesh's outline when the nearest mesh depth is looked for, for a
# label image smaller than the render
_BAND_MARGIN_PX = 2


@dataclass
class Matte:
    """What the matte branch of the composite is built from."""

    # The label images, an image sequence whose file number is the plate frame
    image: object
    # The name of the scene's view layer in which the meshes the matte corrects neither hide
    # nor catch
    layer_name: str
    # The plate frame whose labels each scene frame shows, from frame 1
    plate_frames: list
    # The half width of the band about a mesh's outline the labels may change, in render pixels
    band_px: int


def _mix(nodes, data_type: str, location, label: str):
    """A Mix node and its (factor, a, b, result) sockets. The node has several sockets of
    each name, so they are told by identifier."""
    node = nodes.new("ShaderNodeMix")
    node.location = location
    node.data_type = data_type
    node.label = label
    kind = "Color" if data_type == "RGBA" else "Float"
    wanted = ("Factor_Float", f"A_{kind}", f"B_{kind}")
    factor, first, second = [socket for socket in node.inputs if socket.enabled and socket.identifier in wanted]
    result = next(socket for socket in node.outputs if socket.enabled and socket.identifier == f"Result_{kind}")
    return factor, first, second, result


def _math(nodes, operation: str, location, label: str):
    node = nodes.new("ShaderNodeMath")
    node.location = location
    node.operation = operation
    node.label = label
    return node


def _add_matte_branch(group, scene, render, matte: Matte):
    """The matte's nodes. Returns the render's picture and its shadow pass with the labels
    applied, as (image socket, shadow socket).

    Where a label is removed, the picture and the shadow come from the view layer without the
    occlusion meshes that held still, so what the mesh hid shows and the shadow the mesh
    caught is gone. A mesh that moved hides and catches in both layers, as a stencil does.

    Where a label is added, the real object covers the pixel though no mesh does, and the
    picture is cut where it stands behind that object. The object's depth is not in the shot,
    so it is taken as the nearest occlusion mesh the base layer shows within the band about the
    pixel, the mesh whose outline the label moved. The render is cut where its own depth, read
    from the layer without the meshes, is further than that.
    """
    nodes = group.nodes
    links = group.links

    labels = nodes.new("CompositorNodeImage")
    labels.location = (-1400, -700)
    labels.label = "Matte Labels"
    labels.image = matte.image
    # The file a frame reads is numbered frame - frame_start + 1 + frame_offset, the frame
    # held inside the duration first, so the offset is keyed to make that the plate frame and
    # a frame past the last key reads the last key's image
    labels.frame_start = 1
    labels.frame_duration = len(matte.plate_frames)
    labels.frame_offset = matte.plate_frames[0] - 1
    labels.use_cyclic = False
    labels.use_auto_refresh = True
    action = bpy.data.actions.new(f"{group.name} Labels")
    group.animation_data_create().action = action
    offsets = action.fcurve_ensure_for_datablock(group, labels.path_from_id("frame_offset"))
    for index, plate_frame in enumerate(matte.plate_frames):
        number = index + 1
        offsets.keyframe_points.insert(number, plate_frame - number, options={"FAST"}).interpolation = "CONSTANT"
    offsets.update()

    sized = nodes.new("CompositorNodeScale")
    sized.location = (-1200, -700)
    sized.label = "Labels At Render Size"
    sized.inputs["Type"].default_value = "Render Size"
    sized.inputs["Frame Type"].default_value = "Stretch"
    # A label is one of three values, and a blend of two of them would read as the third
    sized.inputs["Interpolation"].default_value = "Nearest"

    removed = _math(nodes, "LESS_THAN", (-1000, -600), "Removed")
    removed.inputs[1].default_value = _REMOVED_BELOW
    added = _math(nodes, "GREATER_THAN", (-1000, -800), "Added")
    added.inputs[1].default_value = _ADDED_ABOVE
    links.new(labels.outputs["Image"], sized.inputs["Image"])
    links.new(sized.outputs["Image"], removed.inputs[0])
    links.new(sized.outputs["Image"], added.inputs[0])

    free = nodes.new("CompositorNodeRLayers")
    free.location = (-1000, -300)
    free.label = "Render Without Occlusion Meshes"
    free.scene = scene
    free.layer = matte.layer_name

    factor, base_shadow, free_shadow, shadow = _mix(nodes, "RGBA", (-600, -100), "Shadows Outside Removed")
    base_shadow.default_value = _NO_SHADOW
    free_shadow.default_value = _NO_SHADOW
    links.new(removed.outputs[0], factor)
    links.new(render.outputs["Shadow Catcher"], base_shadow)
    links.new(free.outputs["Shadow Catcher"], free_shadow)

    factor, base_image, free_image, image = _mix(nodes, "RGBA", (-600, -350), "Render Through Removed")
    links.new(removed.outputs[0], factor)
    links.new(render.outputs["Image"], base_image)
    links.new(free.outputs["Image"], free_image)

    is_mesh = _math(nodes, "COMPARE", (-1000, -1000), "Is Occlusion Mesh")
    is_mesh.inputs[1].default_value = MESH_PASS_INDEX
    is_mesh.inputs[2].default_value = 0.5
    links.new(render.outputs["Object Index"], is_mesh.inputs[0])

    factor, no_mesh, mesh, mesh_depth = _mix(nodes, "FLOAT", (-800, -1000), "Occlusion Mesh Depth")
    no_mesh.default_value = _NO_MESH_DEPTH
    links.new(is_mesh.outputs[0], factor)
    links.new(render.outputs["Depth"], mesh)

    nearest = nodes.new("CompositorNodeDilateErode")
    nearest.location = (-600, -1000)
    nearest.label = "Nearest Mesh Depth In Band"
    nearest.inputs["Type"].default_value = "Steps"
    # A negative size erodes, which is the least value within that many pixels
    nearest.inputs["Size"].default_value = -(matte.band_px + _BAND_MARGIN_PX)
    links.new(mesh_depth, nearest.inputs["Mask"])

    behind = _math(nodes, "GREATER_THAN", (-400, -900), "Render Behind Added")
    links.new(free.outputs["Depth"], behind.inputs[0])
    links.new(nearest.outputs["Mask"], behind.inputs[1])

    hidden = _math(nodes, "MULTIPLY", (-200, -800), "Added And Behind")
    links.new(added.outputs[0], hidden.inputs[0])
    links.new(behind.outputs[0], hidden.inputs[1])

    factor, shown, nothing, cut = _mix(nodes, "RGBA", (-300, -350), "Render Cut By Added")
    nothing.default_value = (0.0, 0.0, 0.0, 0.0)
    links.new(hidden.outputs[0], factor)
    links.new(image, shown)
    return cut, shadow


def build_plate_composite(scene, clip, name: str = NODE_GROUP_NAME, matte: Matte | None = None):
    """The plate, darkened by the shadow catcher pass, under the render.

    With the Shadow Catcher pass on, the render's own alpha carries no shadow: the shadow
    arrives in the pass, as a colour to multiply the plate by. Where a catcher hides the
    character the render's alpha is 0, so the plate shows through. The plate is scaled to
    the render's size, since a clip arrives at its own size and the render follows the
    scene's resolution percentage. The node group is the scene's own, for the user to grow.

    EEVEE has no Shadow Catcher pass, so there the plate stays as it is, with no shadow on it.

    With a matte, the render and the shadow pass go through the matte's labels first.
    """
    base_layer = scene.view_layers[0]
    base_layer.cycles.use_pass_shadow_catcher = True
    if matte is not None:
        base_layer.use_pass_z = True
        base_layer.use_pass_object_index = True
        matte_layer = scene.view_layers[matte.layer_name]
        matte_layer.cycles.use_pass_shadow_catcher = True
        matte_layer.use_pass_z = True

    group = bpy.data.node_groups.new(name, "CompositorNodeTree")
    group.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    nodes = group.nodes
    links = group.links

    plate = nodes.new("CompositorNodeMovieClip")
    plate.location = (-800, 200)
    plate.clip = clip

    sized = nodes.new("CompositorNodeScale")
    sized.location = (-600, 200)
    sized.label = "Plate At Render Size"
    sized.inputs["Type"].default_value = "Render Size"
    sized.inputs["Frame Type"].default_value = "Stretch"

    render = nodes.new("CompositorNodeRLayers")
    render.location = (-600, -200)
    render.scene = scene
    render.layer = base_layer.name

    image, shadow = render.outputs["Image"], render.outputs["Shadow Catcher"]
    if matte is not None:
        image, shadow = _add_matte_branch(group, scene, render, matte)

    factor, plate_in, shadow_in, result = _mix(nodes, "RGBA", (-300, 100), "Plate With Shadows")
    plate_in.node.blend_type = "MULTIPLY"
    factor.default_value = 1.0
    shadow_in.default_value = _NO_SHADOW

    over = nodes.new("CompositorNodeAlphaOver")
    over.location = (0, 0)

    output = nodes.new("NodeGroupOutput")
    output.location = (300, 0)

    viewer = nodes.new("CompositorNodeViewer")
    viewer.location = (300, -200)

    links.new(plate.outputs["Image"], sized.inputs["Image"])
    links.new(sized.outputs["Image"], plate_in)
    links.new(shadow, shadow_in)
    links.new(result, over.inputs["Background"])
    links.new(image, over.inputs["Foreground"])
    links.new(over.outputs["Image"], output.inputs[0])
    links.new(over.outputs["Image"], viewer.inputs["Image"])

    scene.compositing_node_group = group
    scene.render.use_compositing = True
    return group
