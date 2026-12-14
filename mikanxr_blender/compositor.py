"""The default composite: the render laid over the plate."""

from __future__ import annotations

import bpy

NODE_GROUP_NAME = "Mikan Plate Composite"


def build_plate_composite(scene, clip, name: str = NODE_GROUP_NAME):
    """The plate, darkened by the shadow catcher pass, under the render.

    With the Shadow Catcher pass on, the render's own alpha carries no shadow: the shadow
    arrives in the pass, as a colour to multiply the plate by. Where a catcher hides the
    character the render's alpha is 0, so the plate shows through. The plate is scaled to
    the render's size, since a clip arrives at its own size and the render follows the
    scene's resolution percentage. The node group is the scene's own, for the user to grow.
    """
    scene.view_layers[0].cycles.use_pass_shadow_catcher = True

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

    shadowed = nodes.new("ShaderNodeMix")
    shadowed.location = (-300, 100)
    shadowed.data_type = "RGBA"
    shadowed.blend_type = "MULTIPLY"
    shadowed.label = "Plate With Shadows"
    factor, plate_in, shadow_in = [
        socket for socket in shadowed.inputs if socket.enabled and socket.identifier in ("Factor_Float", "A_Color", "B_Color")
    ]
    factor.default_value = 1.0
    result = next(socket for socket in shadowed.outputs if socket.enabled and socket.identifier == "Result_Color")

    over = nodes.new("CompositorNodeAlphaOver")
    over.location = (0, 0)

    output = nodes.new("NodeGroupOutput")
    output.location = (300, 0)

    viewer = nodes.new("CompositorNodeViewer")
    viewer.location = (300, -200)

    links.new(plate.outputs["Image"], sized.inputs["Image"])
    links.new(sized.outputs["Image"], plate_in)
    links.new(render.outputs["Shadow Catcher"], shadow_in)
    links.new(result, over.inputs["Background"])
    links.new(render.outputs["Image"], over.inputs["Foreground"])
    links.new(over.outputs["Image"], output.inputs[0])
    links.new(over.outputs["Image"], viewer.inputs["Image"])

    scene.compositing_node_group = group
    scene.render.use_compositing = True
    return group
