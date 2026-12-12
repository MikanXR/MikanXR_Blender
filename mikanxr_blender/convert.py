"""The conversions between a Mikan shot and a Blender scene.

Pure Python with no bpy import. This file is the only place that converts between Mikan's
world (right handed, +Y up, -Z forward) and Blender's (right handed, +Z up), and the only
place that turns pinhole intrinsics into Blender camera settings.
"""

from __future__ import annotations

import math

# Blender (x, y, z) = Mikan (x, -z, y). Blender's glTF importer applies the same change to
# the vertices of a mesh it imports.
MIKAN_TO_BLENDER = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
BLENDER_TO_MIKAN = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# The sensor width the lens is expressed against. Any value works, since only the ratio of
# lens to sensor matters, and 36 mm reads as a familiar full frame focal length.
SENSOR_WIDTH_MM = 36.0

# The rotation about Blender's Z axis, in radians, that a world Environment Texture's
# vector needs so that a Mikan lat-long image (centre -Z, right +X, top +Y) lands where
# Mikan's world says it is.
ENVIRONMENT_Z_ROTATION = -math.pi / 2.0


def matmul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def direction_to_blender(direction):
    x, y, z = direction
    return (x, -z, y)


def point_to_blender(point):
    return direction_to_blender(point)


def camera_matrix_to_blender(camera_to_world):
    """A Mikan camera-to-world matrix as a Blender camera object's world matrix.

    Both cameras look down their own -Z with +Y up, so only the world changes.
    """
    return matmul(MIKAN_TO_BLENDER, camera_to_world)


def mesh_matrix_to_blender(local_to_world):
    """A Mikan mesh transform as the world matrix of the imported mesh's parent.

    The importer has already moved the vertices into Blender's axes, so the transform is
    conjugated: back to Mikan's axes, through the transform, and into Blender's world.
    """
    return matmul(matmul(MIKAN_TO_BLENDER, local_to_world), BLENDER_TO_MIKAN)


def lens_from_intrinsics(fx, image_width):
    """Focal length in millimetres for a camera whose sensor fit is horizontal."""
    return fx * SENSOR_WIDTH_MM / image_width


def shift_from_intrinsics(cx, cy, image_width, image_height, pixel_aspect=1.0):
    """Blender's shift_x and shift_y for a principal point in pixels from the top left.

    Both are in units of the sensor width under a horizontal sensor fit. Shifting the lens
    right moves the image left, and image rows run down where Blender's Y runs up.
    pixel_aspect is fy / fx.
    """
    shift_x = (image_width * 0.5 - cx) / image_width
    shift_y = (cy - image_height * 0.5) / (image_width * pixel_aspect)
    return shift_x, shift_y


def pixel_aspect_from_intrinsics(fx, fy):
    """Render pixel aspect (x, y) that reproduces fy / fx. Blender wants both at least 1."""
    ratio = fy / fx
    if abs(ratio - 1.0) < 1.0e-4:
        return 1.0, 1.0
    if ratio > 1.0:
        return ratio, 1.0
    return 1.0, 1.0 / ratio


def project_to_pixel(camera_to_world, fx, fy, cx, cy, world_point):
    """Where a Mikan world point lands in the image, in pixels from the top left.

    Returns None for a point behind the camera. This is the reference the import is checked
    against.
    """
    r = camera_to_world
    dx = world_point[0] - r[0][3]
    dy = world_point[1] - r[1][3]
    dz = world_point[2] - r[2][3]
    # The rotation's transpose takes world to camera
    x = r[0][0] * dx + r[1][0] * dy + r[2][0] * dz
    y = r[0][1] * dx + r[1][1] * dy + r[2][1] * dz
    z = r[0][2] * dx + r[1][2] * dy + r[2][2] * dz
    depth = -z
    if depth <= 1.0e-6:
        return None
    return (cx + fx * x / depth, cy - fy * y / depth)


def blender_frame_rate(rate):
    """A frame rate as Blender's integer fps and fps_base."""
    fps = max(1, round(rate))
    return fps, fps / rate


def quaternion_from_matrix(m):
    """(w, x, y, z) of the rotation in the upper 3x3 of a matrix whose axes are orthonormal."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return ((0.25 * s), (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)


def continuous_quaternions(quaternions):
    """Flips signs so neighbouring keys take the short way round when interpolated."""
    result = []
    previous = None
    for q in quaternions:
        if previous is not None and sum(a * b for a, b in zip(previous, q)) < 0.0:
            q = tuple(-v for v in q)
        result.append(q)
        previous = q
    return result
