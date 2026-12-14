"""MikanXR for Blender: imports a shot or a recording exported by the MikanXR editor."""


def register():
    from . import operators

    operators.register()


def unregister():
    from . import operators

    operators.unregister()
