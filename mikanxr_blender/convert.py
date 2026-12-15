"""The conversions between a Mikan shot and a Blender scene.

Pure Python with no bpy import. This file is the only place that converts between Mikan's
world (right handed, +Y up, -Z forward) and Blender's (right handed, +Z up), and the only
place that turns pinhole intrinsics into Blender camera settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def shape_matrix_to_blender(local_to_world):
    """A Mikan shape transform as the world matrix of a mesh built in the shape's own space.

    The import builds a shape's vertices from its size in the shape's local space, untouched
    by any axis change, so a local point p must land at MIKAN_TO_BLENDER local_to_world p. That
    is the camera's composition, not the conjugated one an imported mesh needs.
    """
    return matmul(MIKAN_TO_BLENDER, local_to_world)


def quad_corners(width, height):
    """A quad's four corners in its local space, counter-clockwise seen from local +Z, from
    the bottom left, each with the image (u, v) it shows: u runs left to right and v bottom
    to top, so the picture's top row is at local +Y and its left at local -X."""
    x = width * 0.5
    y = height * 0.5
    return [
        ((-x, -y, 0.0), (0.0, 0.0)),
        ((x, -y, 0.0), (1.0, 0.0)),
        ((x, y, 0.0), (1.0, 1.0)),
        ((-x, y, 0.0), (0.0, 1.0)),
    ]


# A box's faces as the editor lays the picture on them: (the face's outward local axis, the
# axis the picture's top edge is toward, the axis its left edge is toward). Seen from outside
# the box, no face shows the picture mirrored.
BOX_FACES = (
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
)


def box_faces(size_x, size_y, size_z):
    """A box's six faces in its local space, in the order of BOX_FACES. Each face is its four
    corners, counter-clockwise seen from outside the box, from the picture's bottom left, each
    with the image (u, v) it shows, v bottom to top as quad_corners has it. Every face shows
    the whole picture."""
    half = (size_x * 0.5, size_y * 0.5, size_z * 0.5)
    faces = []
    for normal, top, left in BOX_FACES:
        corners = []
        for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            across = 1.0 - 2.0 * u
            up = 2.0 * v - 1.0
            position = tuple(
                (normal[axis] + left[axis] * across + top[axis] * up) * half[axis] for axis in range(3)
            )
            corners.append((position, (u, v)))
        faces.append(corners)
    return faces


def pixel_grid_pixel_center(column, row, columns, rows, pixel_separation_mm):
    """The centre of a grid's pixel in the grid's own space, in meters. Columns run along
    local +X and rows along local -Y, the grid centred on its origin, so row 0 is the top row
    and column 0 the left column seen from local +Z, the side the panel faces."""
    x = (column - (columns - 1) * 0.5) * pixel_separation_mm[0] * 0.001
    y = -(row - (rows - 1) * 0.5) * pixel_separation_mm[1] * 0.001
    return (x, y, 0.0)


def pixel_grid_pixel_u(column, row, columns, rows):
    """The image u of the centre of a grid pixel's column in the grid's image, which is
    columns * rows wide and holds the pixels row major from the panel's upper left."""
    return (row * columns + column + 0.5) / (columns * rows)


def pixel_grid_row_v(plate_frame, image_rows):
    """The image v, up from the bottom as Blender has it, of the centre of the row a grid's
    image holds for a plate frame. The image's top row is the first frame. A plate frame past
    the last row reads the last row."""
    row = min(max(plate_frame, 0), image_rows - 1)
    return 1.0 - (row + 0.5) / image_rows


def pixel_grid_faces(columns, rows, pixel_size_mm, pixel_separation_mm):
    """One face per pixel of a grid, in the grid's own space in meters, in the order of the
    grid's image: row major from the upper left. Each is (the four corners, counter-clockwise
    seen from local +Z, the pixel's image u). A face is pixel_size_mm wide and high, on the
    plane of the pixel centres."""
    half_x = pixel_size_mm[0] * 0.0005
    half_y = pixel_size_mm[1] * 0.0005
    faces = []
    for row in range(rows):
        for column in range(columns):
            x, y, z = pixel_grid_pixel_center(column, row, columns, rows, pixel_separation_mm)
            corners = [
                (x - half_x, y - half_y, z),
                (x + half_x, y - half_y, z),
                (x + half_x, y + half_y, z),
                (x - half_x, y + half_y, z),
            ]
            faces.append((corners, pixel_grid_pixel_u(column, row, columns, rows)))
    return faces


def srgb_to_linear(value):
    """An sRGB encoded value from 0 to 1 as the linear value Blender reads it as."""
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def picture_u_range(width):
    """The picture u of its first and last pixel centres, (0.5 / width, 1 - 0.5 / width).

    A colour and alpha movie holds two pictures side by side, and a filtered read at a
    picture's very edge would take half of its value from the other one. Kept within this
    range, a read stays inside its own half.
    """
    return 0.5 / width, 1.0 - 0.5 / width


# The lumens in one watt of radiant power at the eye's most sensitive wavelength. It turns a
# fixture's lumens into the radiant watts Blender's light power is given in.
LUMENS_PER_RADIANT_WATT = 683.0

# Multiplies every imported light's power. It is the knob to turn to tune the lights against
# the live look, since the lumens to watts step is nominal and the environment may already
# hold some of the same light. The value was fitted against MikanStudio's picture of one
# take: the avatar's head under a white preset, rendered with the import's toon materials,
# is as bright as in the live composite near 7. A factor of 2 of it is the toon material's:
# a Toon BSDF of size 1 returns half of what MToon gives for one light.
LIGHT_STRENGTH_SCALE = 7.0

# A spot light is at full strength inside a cone whose angle is this share of the outer cone's
SPOT_INNER_CONE = 0.8

# The cone angles a Blender spot light takes, in degrees
SPOT_MIN_ANGLE_DEGREES = 1.0
SPOT_MAX_ANGLE_DEGREES = 180.0


def light_matrix_to_blender(local_to_world):
    """A Mikan light transform as a Blender light object's world matrix.

    A Mikan spot and a Blender spot both shine down their own -Z, so only the world changes,
    as for the camera and for a shape.
    """
    return shape_matrix_to_blender(local_to_world)


def spot_size_from_cone_angle(cone_angle_degrees):
    """Blender's spot_size, the cone's full angle in radians, kept inside what a spot takes."""
    return math.radians(min(max(cone_angle_degrees, SPOT_MIN_ANGLE_DEGREES), SPOT_MAX_ANGLE_DEGREES))


def light_color_and_watts(red, green, blue, max_wattage, lumens_per_watt, cone_angle_degrees):
    """A key's DMX bytes, with the emitter's spec and its cone, as a Blender spot light's
    (colour, power in watts).

    The colour is the bytes over the largest of them, so its largest channel is 1, and the
    largest byte alone sets the power:

        lumens = max_wattage * lumens_per_watt * max(red, green, blue) / 255
        half   = spot_size_from_cone_angle(cone_angle_degrees) / 2
        watts  = lumens / LUMENS_PER_RADIANT_WATT * 2 / (1 - cos(half)) * LIGHT_STRENGTH_SCALE

    Black is the colour (0, 0, 0) at no power.

    Blender's light power is radiant watts, not the electrical watts of max_wattage, which
    is why the lumens go through 683 lm/W.

    A spot light's power in Blender is that of the point light the cone is cut from, and the
    part outside the cone is lost. Measured in Cycles: a spot of 4 pi^2 W one meter above a
    white diffuse plane renders a radiance of 1.0 on its axis at a cone of 60 degrees and of
    120 degrees alike, an irradiance of P / (4 pi d^2). A real fixture puts all its lumens
    inside its cone. A cone of half angle h holds (1 - cos(h)) / 2 of the sphere, so the
    point light that sends the fixture's lumens through the cone has 2 / (1 - cos(h)) times
    the fixture's power. The fade at the cone's edge is not counted.
    """
    peak = max(red, green, blue)
    if peak <= 0:
        return (0.0, 0.0, 0.0), 0.0
    lumens = max_wattage * lumens_per_watt * peak / 255.0
    half = spot_size_from_cone_angle(cone_angle_degrees) * 0.5
    watts = lumens / LUMENS_PER_RADIANT_WATT * 2.0 / (1.0 - math.cos(half)) * LIGHT_STRENGTH_SCALE
    return (red / peak, green / peak, blue / peak), watts


def pixel_grid_emission_strength(max_wattage, lumens_per_watt, pixel_size_mm):
    """The Emission strength of a grid pixel's face at full white.

    The emitter spec is taken as one pixel's, an RGB LED of max_wattage * lumens_per_watt
    lumens at full white. That is a convention of this import: the shot does not say whether
    the spec is a pixel's or the panel's. The lumens become Blender watts as a spot light's
    do, without the cone's factor, since the face sends its light where a surface does:

        watts    = max_wattage * lumens_per_watt / LUMENS_PER_RADIANT_WATT * LIGHT_STRENGTH_SCALE
        strength = watts / (pi * area)

    with area the face's, pixel_size_mm x by y, in square meters. A face of strength S that
    emits from one side sends pi * S * area of the watts Blender counts a light's power in: a
    point light of P watts lights a surface a meter away with P / (4 pi), and the face lights
    one a meter along its normal with S * area. So a pixel and a spot light of the same
    lumens put the same flux into the scene.
    """
    area = pixel_size_mm[0] * 0.001 * pixel_size_mm[1] * 0.001
    watts = max_wattage * lumens_per_watt / LUMENS_PER_RADIANT_WATT * LIGHT_STRENGTH_SCALE
    return watts / (math.pi * area)


def spot_blend_for_inner_cone(spot_size, inner_cone=SPOT_INNER_CONE):
    """Blender's spot_blend that ends full strength on the cone whose angle is inner_cone of spot_size.

    Blender fades a spot by the cosine of the angle off its axis: full strength from
    cos(half) + (1 - cos(half)) * blend upward, smoothly down to nothing at cos(half), where
    half is half of spot_size.
    """
    cos_outer = math.cos(spot_size * 0.5)
    cos_inner = math.cos(spot_size * 0.5 * inner_cone)
    return (cos_inner - cos_outer) / (1.0 - cos_outer)


def toon_size_and_smooth(shading_shift, shading_toony):
    """An MToon ramp's shading shift and toony as a Cycles Toon BSDF's (size, smooth).

    MToon takes the base colour where a light's N.L is at least 1 - toony - shift, the shade
    colour where it is at most -1 + toony - shift, and blends between the two. A diffuse Toon
    BSDF is whole while the light is within size * 90 degrees of the normal and fades to
    nothing over the next smooth * 90 degrees. So size is the angle of the first threshold
    and smooth the angle between the two, both over 90 degrees.

    A light behind the surface lights nothing in Cycles, so both angles stop at 90 degrees.
    The fade is linear in the angle, where MToon's is linear in N.L.
    """
    lit = math.acos(min(max(1.0 - shading_toony - shading_shift, -1.0), 1.0))
    dark = math.acos(min(max(-1.0 + shading_toony - shading_shift, -1.0), 1.0))
    quarter = math.pi * 0.5
    lit = min(lit, quarter)
    dark = min(max(dark, lit), quarter)
    return lit / quarter, (dark - lit) / quarter


def toon_band_factor(size, smooth):
    """What a diffuse Toon BSDF's colour is multiplied by so that it answers a light as a
    Toon BSDF of size 1 does: 1 - cos((size + smooth) * 90 degrees).

    Measured in Cycles 5.1 against a Diffuse BSDF under one spot light: a diffuse Toon BSDF
    is flat inside its cone and its energy is normalised by the cone, so for a light whose
    irradiance at normal incidence is E it returns

        (E / pi) * colour * 0.5 / (1 - cos((size + smooth) * 90 degrees))

    Size 1 returned 0.500 of the Diffuse BSDF's value at normal incidence at every angle,
    size 0.806 with smooth 0.131 returned 0.555 out to 70 degrees, and size 0.5 returned
    1.708. A narrow lobe is that much brighter than a wide one, and this factor takes the
    difference out, so a lobe of size 1 and a narrower lobe add up colour by colour.
    """
    return 1.0 - math.cos(min(size + smooth, 1.0) * math.pi * 0.5)


def lens_from_intrinsics(fx, image_width):
    """Focal length in millimetres for a camera whose sensor fit is horizontal."""
    return fx * SENSOR_WIDTH_MM / image_width


def aperture_fstop(lens_mm, aperture_diameter_mm):
    """Blender's aperture_fstop for an entrance pupil aperture_diameter_mm wide, behind a lens
    of lens_mm on the SENSOR_WIDTH_MM sensor. aperture_diameter_mm must be above 0.

    Mikan blurs a point at depth d by a disc whose diameter in pixels is
    fx * aperture * |1/focus - 1/d|, with fx the focal length in pixels and the aperture in
    meters. Blender's thin lens has a pupil of lens / fstop and blurs the same point on the
    sensor by lens * (lens / fstop) * |1/focus - 1/d|, which over the sensor width in pixels is
    fx * (lens / fstop) * |1/focus - 1/d|. The sensor width cancels, so the pupil of the shot's
    diameter gives the same pixels, and the f-stop is lens over that diameter. It is the real
    lens's f-number only when the real sensor is SENSOR_WIDTH_MM wide.
    """
    return lens_mm / aperture_diameter_mm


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


def _along_anchors(points, x):
    """y at x on the line through (x, y) points that rise in both, straight between two
    points and carried past either end on that end's slope."""
    if len(points) < 2:
        raise ValueError("An anchor map needs two anchors.")
    index = 1
    while index < len(points) - 1 and x >= points[index][0]:
        index += 1
    (x0, y0), (x1, y1) = points[index - 1], points[index]
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def plate_time_at_stem_frame(anchors, frame):
    """The plate time in microseconds at which a frame of an audio stem was captured.

    anchors are the stem's (frame, time_us) pairs, two at least, rising in both. The map is
    straight between two anchors and runs past the first and the last on the slope of the
    end segment. The frame may be fractional.
    """
    return _along_anchors(anchors, frame)


def stem_frame_at_plate_time(anchors, time_us):
    """The frame of an audio stem, fractional, captured at a plate time in microseconds: the
    inverse of plate_time_at_stem_frame."""
    return _along_anchors([(time, frame) for frame, time in anchors], time_us)


def anchors_covering(anchors, first_time_us, last_time_us):
    """The anchors with one more at each end where a span of plate time runs past them, on
    the end's slope, so a table lookup that does not extrapolate reads the same map."""
    covering = [(float(frame), float(time)) for frame, time in anchors]
    if first_time_us < covering[0][1]:
        covering.insert(0, (stem_frame_at_plate_time(anchors, first_time_us), float(first_time_us)))
    if last_time_us > covering[-1][1]:
        covering.append((stem_frame_at_plate_time(anchors, last_time_us), float(last_time_us)))
    return covering


def stem_offset_ms(anchors, sample_rate, time_us):
    """How far from its picture the sound captured at a plate time is heard, in milliseconds,
    when the stem plays from plate time 0 at its nominal rate. Positive is sound after
    picture."""
    return (stem_frame_at_plate_time(anchors, time_us) / sample_rate - time_us / 1.0e6) * 1000.0


def stem_end_time_us(anchors, frame_count):
    """The plate time at which a stem of frame_count frames ends, one frame past its last."""
    return plate_time_at_stem_frame(anchors, frame_count)


def stem_worst_offset_ms(anchors, sample_rate, frame_count):
    """The offset of stem_offset_ms that is largest in size over the stem, from plate time 0
    or the stem's first frame, whichever is later, to the stem's end. The offset is straight
    between anchors, so the ends and the anchors between them hold the largest."""
    first = max(0.0, plate_time_at_stem_frame(anchors, 0))
    last = max(first, stem_end_time_us(anchors, frame_count))
    offsets = [stem_offset_ms(anchors, sample_rate, first), stem_offset_ms(anchors, sample_rate, last)]
    offsets += [(frame / sample_rate - time / 1.0e6) * 1000.0 for frame, time in anchors if first < time < last]
    return max(offsets, key=abs)


def corrected_stem_frame_count(anchors, sample_rate, frame_count):
    """The frames of a stem resampled to its nominal rate along its anchors, from plate
    time 0 to the stem's end."""
    return max(0, round(stem_end_time_us(anchors, frame_count) * sample_rate / 1.0e6))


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


IDENTITY = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]

# An avatar's model space is the recording client's: the glTF frame (+Y up, right handed)
# with the model facing -Z. A VRM 1.0 file faces +Z and the client has turned it half about
# +Y. A VRM 0.x file already faces -Z. The VRM add-on imports through the glTF importer,
# which places the file in Blender as MIKAN_TO_BLENDER does, and then turns a VRM 0.x
# armature half about Blender's +Z, so both versions face Blender's -Y. Turning the client's
# half about +Y back out (a VRM 1.0 file) is the same as that half turn about +Z after the
# axis change (a VRM 0.x file), so for both the imported scene is:
#   Blender (x, y, z) = model (-x, z, y)
MODEL_TO_IMPORTED = [
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def inverse(m):
    """The inverse of an affine 4x4 matrix whose bottom row is (0, 0, 0, 1)."""
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    co_a, co_b, co_c = e * i - f * h, f * g - d * i, d * h - e * g
    determinant = a * co_a + b * co_b + c * co_c
    if abs(determinant) < 1.0e-12:
        raise ValueError("The matrix has no inverse.")
    s = 1.0 / determinant
    r = [
        [co_a * s, (c * h - b * i) * s, (b * f - c * e) * s],
        [co_b * s, (a * i - c * g) * s, (c * d - a * f) * s],
        [co_c * s, (b * g - a * h) * s, (a * e - b * d) * s],
    ]
    t = (m[0][3], m[1][3], m[2][3])
    return [
        r[0] + [-(r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2])],
        r[1] + [-(r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2])],
        r[2] + [-(r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_from_joint_pose(pose):
    """A joint pose (qx, qy, qz, qw, tx, ty, tz) as a 4x4 matrix. The quaternion is normalized."""
    x, y, z, w, tx, ty, tz = pose
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length < 1.0e-12:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    else:
        x, y, z, w = x / length, y / length, z / length, w / length
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), tx],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), ty],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def decompose(m):
    """(location, quaternion (w, x, y, z), scale) of an affine matrix with no shear."""
    scale = tuple(math.sqrt(m[0][c] ** 2 + m[1][c] ** 2 + m[2][c] ** 2) for c in range(3))
    rotation = [[m[r][c] / scale[c] if scale[c] > 0.0 else 0.0 for c in range(3)] for r in range(3)]
    location = (m[0][3], m[1][3], m[2][3])
    return location, quaternion_from_matrix(rotation), scale


def model_to_armature(armature_import_world):
    """The avatar's model space to its imported armature's own space.

    armature_import_world is the armature object's world matrix as the import left it, before
    the avatar is keyed. The import put the model in Blender's world as MODEL_TO_IMPORTED.
    """
    return matmul(inverse(armature_import_world), MODEL_TO_IMPORTED)


def avatar_object_matrix(root_to_world, armature_to_model):
    """The armature object's world matrix that puts the model where the record's root does.

    A point m of model space is the armature point K m, with K = model_to_armature, and Mikan
    world puts it at root m, which Blender's world puts at MIKAN_TO_BLENDER root m. So the
    object's matrix is MIKAN_TO_BLENDER root K^-1.
    """
    return matmul(matmul(MIKAN_TO_BLENDER, root_to_world), armature_to_model)


@dataclass
class AvatarRig:
    """What keying an avatar onto an armature needs that does not change from frame to frame.

    Bones are in parent-first order. A bone's parent is an index into the same list, or -1.
    """

    bone_names: list
    bone_parents: list
    bone_rests: list
    bone_joints: list
    # Per bone: rest^-1 parent_rest, or rest^-1 for a bone with no parent
    _basis_left: list
    # Per bone with a parent: parent_rest^-1 rest
    _rest_in_parent: list
    # Per keyed bone: R^-1 K^-1 rest, with R the joint's rest and K model_to_armature
    _pose_right: list
    _model_to_armature: list


def prepare_avatar_rig(bone_names, bone_parents, bone_rests, bone_joints, rest_pose, model_to_armature_matrix):
    """bone_rests are each bone's rest matrix in armature space (Blender's Bone.matrix_local).
    bone_joints holds each bone's joint index, or -1 for a bone the track does not move."""
    armature_to_model = inverse(model_to_armature_matrix)
    basis_left = []
    rest_in_parent = []
    pose_right = []
    for index, rest in enumerate(bone_rests):
        rest_inverse = inverse(rest)
        parent = bone_parents[index]
        if parent >= 0:
            basis_left.append(matmul(rest_inverse, bone_rests[parent]))
            rest_in_parent.append(matmul(inverse(bone_rests[parent]), rest))
        else:
            basis_left.append(rest_inverse)
            rest_in_parent.append(None)
        joint = bone_joints[index]
        if joint >= 0:
            joint_rest_inverse = inverse(matrix_from_joint_pose(rest_pose[joint]))
            pose_right.append(matmul(joint_rest_inverse, matmul(armature_to_model, rest)))
        else:
            pose_right.append(None)
    return AvatarRig(
        bone_names=list(bone_names),
        bone_parents=list(bone_parents),
        bone_rests=list(bone_rests),
        bone_joints=list(bone_joints),
        _basis_left=basis_left,
        _rest_in_parent=rest_in_parent,
        _pose_right=pose_right,
        _model_to_armature=model_to_armature_matrix,
    )


def avatar_bone_bases(rig: AvatarRig, joint_poses):
    """Each bone's pose matrix_basis for one record's joint poses, in the rig's bone order.

    A joint's pose P and rest R are model space and relative to the avatar root, so P R^-1 is
    how the record moves the joint, in model space. In the armature's space that is
    K P R^-1 K^-1, and it moves the bone from its rest: the bone's posed armature space
    matrix is T = K P R^-1 K^-1 rest. That holds whatever the importer did to the bone's own
    axes, since rest carries them and the motion is applied on its left. At rest the head,
    rest's translation, is K R's translation, so posed it is K P's translation.

    A bone the track does not move keeps its rest relative to its parent:
    T = T_parent parent_rest^-1 rest.

    Blender poses a bone as T = T_parent parent_rest^-1 rest basis, or T = rest basis with no
    parent, for a bone that inherits its parent's rotation and scale and is not connected.
    So basis = rest^-1 parent_rest T_parent^-1 T.
    """
    posed = []
    bases = []
    k = rig._model_to_armature
    for index, joint in enumerate(rig.bone_joints):
        parent = rig.bone_parents[index]
        if joint >= 0:
            pose = matrix_from_joint_pose(joint_poses[joint])
            armature_matrix = matmul(k, matmul(pose, rig._pose_right[index]))
        elif parent >= 0:
            armature_matrix = matmul(posed[parent], rig._rest_in_parent[index])
        else:
            armature_matrix = rig.bone_rests[index]
        posed.append(armature_matrix)

        if parent >= 0:
            bases.append(matmul(rig._basis_left[index], matmul(inverse(posed[parent]), armature_matrix)))
        else:
            bases.append(matmul(rig._basis_left[index], armature_matrix))
    return bases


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
