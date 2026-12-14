"""Writes a small shot folder, and a recording of two shots, with known contents, for the tests.

Pure Python. The plate is not a real movie: the import warns and carries on without one.
The audio stems are real WAV files. With shapes, the texture movies are not written: the
Blender checks render the one they need and leave the other missing. With surfaces, the shot
holds a bent mesh and names a colour and alpha movie, which the Blender checks render too.
With lights, the shot names a lights.json. With a lens, the shot carries the lens member.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import wave
from pathlib import Path

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1440
FRAME_COUNT = 5
FRAME_PERIOD_US = 33333

# A floor quad in the mesh's own space, Mikan axes (+Y up)
QUAD_VERTICES = [(-0.5, 0.0, -0.5), (0.5, 0.0, -0.5), (0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)]
QUAD_INDICES = [0, 2, 1, 0, 3, 2]

ENVIRONMENT_WIDTH = 128
ENVIRONMENT_HEIGHT = 64


def _normalize(v):
    length = math.sqrt(sum(c * c for c in v))
    return tuple(c / length for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def look_at_camera_to_world(eye, target):
    """A Mikan camera-to-world matrix: the camera looks down its -Z with +Y up."""
    forward = _normalize(tuple(t - e for t, e in zip(target, eye)))
    right = _normalize(_cross(forward, (0.0, 1.0, 0.0)))
    up = _cross(right, forward)
    back = tuple(-c for c in forward)
    return [
        [right[0], up[0], back[0], eye[0]],
        [right[1], up[1], back[1], eye[1]],
        [right[2], up[2], back[2], eye[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mesh_local_to_world():
    """A turn about +Y and a move, so a wrong conjugation shows."""
    angle = math.radians(30.0)
    c, s = math.cos(angle), math.sin(angle)
    return [
        [c, 0.0, s, 0.2],
        [0.0, 1.0, 0.0, 0.75],
        [-s, 0.0, c, -0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]


def camera_frames(frame_count=FRAME_COUNT):
    frames = []
    for index in range(frame_count):
        angle = math.radians(-20.0 + 10.0 * index)
        eye = (2.0 * math.sin(angle) + 0.2, 1.6 + 0.05 * index, 2.0 * math.cos(angle) - 0.4)
        frames.append(
            {
                "time_us": index * FRAME_PERIOD_US,
                "capture_timestamp_us": 1000000 + index * FRAME_PERIOD_US,
                "matrix": look_at_camera_to_world(eye, (0.2, 0.75, -0.4)),
                # Off centre and not square, and drifting, so every intrinsic is exercised
                "fx": 1450.1 + index,
                "fy": (1450.1 + index) * 1.02,
                "cx": 975.5 - 2.0 * index,
                "cy": 700.25 + 3.0 * index,
            }
        )
    return frames


def _flatten(matrix):
    return [value for row in matrix for value in row]


def _write_glb(path: Path, vertices=QUAD_VERTICES, indices=QUAD_INDICES, uvs=None, name="quad"):
    """A GLB of one mesh. uvs, when given, are one glTF (u, v) per vertex, v = 0 at the top."""
    positions = b"".join(struct.pack("<3f", *v) for v in vertices)
    index_bytes = struct.pack(f"<{len(indices)}H", *indices)
    index_bytes += b"\x00" * ((4 - len(index_bytes) % 4) % 4)
    binary = positions + index_bytes
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
        {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices) * 2, "target": 34963},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC3",
            "min": [min(v[axis] for v in vertices) for axis in range(3)],
            "max": [max(v[axis] for v in vertices) for axis in range(3)],
        },
        {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
    ]
    attributes = {"POSITION": 0}
    if uvs is not None:
        coordinates = b"".join(struct.pack("<2f", *uv) for uv in uvs)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(coordinates), "target": 34962})
        accessors.append({"bufferView": 2, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        attributes["TEXCOORD_0"] = 2
        binary += coordinates
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{"attributes": attributes, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    text = json.dumps(document).encode("utf-8")
    text += b" " * ((4 - len(text) % 4) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<III", 0x46546C67, 2, total))
        handle.write(struct.pack("<II", len(text), 0x4E4F534A))
        handle.write(text)
        handle.write(struct.pack("<II", len(binary), 0x004E4942))
        handle.write(binary)


def environment_direction(u, v):
    """The Mikan world direction a lat-long pixel centre looks along."""
    phi = (u - 0.5) * 2.0 * math.pi
    theta = v * math.pi
    return (math.sin(theta) * math.sin(phi), math.cos(theta), -math.sin(theta) * math.cos(phi))


def environment_color(direction):
    """Red toward +X, green toward +Y, blue toward -Z, dark elsewhere."""
    x, y, z = direction
    if x > 0.9:
        return (1.0, 0.0, 0.0)
    if y > 0.9:
        return (0.0, 1.0, 0.0)
    if z < -0.9:
        return (0.0, 0.0, 1.0)
    return (0.01, 0.01, 0.01)


def _rgbe(color):
    largest = max(color)
    if largest < 1.0e-32:
        return bytes((0, 0, 0, 0))
    mantissa, exponent = math.frexp(largest)
    scale = mantissa * 256.0 / largest
    return bytes((int(color[0] * scale), int(color[1] * scale), int(color[2] * scale), exponent + 128))


def _write_environment(path: Path):
    with open(path, "wb") as handle:
        handle.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        handle.write(f"-Y {ENVIRONMENT_HEIGHT} +X {ENVIRONMENT_WIDTH}\n".encode("ascii"))
        for row in range(ENVIRONMENT_HEIGHT):
            v = (row + 0.5) / ENVIRONMENT_HEIGHT
            for column in range(ENVIRONMENT_WIDTH):
                u = (column + 0.5) / ENVIRONMENT_WIDTH
                handle.write(_rgbe(environment_color(environment_direction(u, v))))


AVATAR_NAME = "Synth"
AVATAR_JOINT_NAMES = ["hips", "spine", "head"]
AVATAR_JOINT_PARENTS = [-1, 0, 1]
AVATAR_MORPH_NAMES = ["blink", "smile"]
# Not a VRM: the import warns and skips the model
AVATAR_MODEL_BYTES = b"synthetic avatar model, not a VRM"


def _axis_angle_quaternion(axis, angle):
    """(x, y, z, w) of a turn about an axis."""
    x, y, z = _normalize(axis)
    s = math.sin(angle * 0.5)
    return (x * s, y * s, z * s, math.cos(angle * 0.5))


def avatar_rest_pose():
    """One (qx, qy, qz, qw, tx, ty, tz) per joint, in model space. Turned, so a rest that the
    keying ignored would show."""
    return [
        _axis_angle_quaternion((0.0, 1.0, 0.0), 0.3) + (0.0, 0.9, 0.0),
        _axis_angle_quaternion((1.0, 0.0, 0.0), 0.1) + (0.0, 1.2, 0.02),
        _axis_angle_quaternion((0.0, 0.0, 1.0), -0.2) + (0.01, 1.6, 0.0),
    ]


def avatar_root(index):
    """Model space to Mikan world: a turn about +Y and a move, changing every frame."""
    angle = math.radians(15.0 * index)
    c, s = math.cos(angle), math.sin(angle)
    return [
        [c, 0.0, s, 0.2 + 0.05 * index],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, -0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]


def avatar_records():
    """(time_us, root, joint poses, morph weights) on every camera frame."""
    records = []
    for index, frame in enumerate(camera_frames()):
        joints = [
            _axis_angle_quaternion((0.2, 1.0, 0.1), 0.3 + 0.1 * index) + (0.02 * index, 0.9 + 0.01 * index, 0.0),
            _axis_angle_quaternion((1.0, 0.0, 0.3), 0.1 + 0.05 * index) + (0.0, 1.2, 0.02 + 0.01 * index),
            _axis_angle_quaternion((0.0, 0.2, 1.0), -0.2 + 0.08 * index) + (0.01, 1.6 - 0.01 * index, 0.0),
        ]
        morphs = [index / 4.0, 1.0 - index / 4.0]
        records.append((frame["time_us"], avatar_root(index), joints, morphs))
    return records


def pack_avatar_records(records) -> bytes:
    """avatars.bin's bytes for one avatar's records."""
    data = b""
    for time_us, root, joints, morphs in records:
        floats = _flatten(root) + [value for joint in joints for value in joint] + list(morphs)
        data += struct.pack(f"<q{len(floats)}f", time_us, *floats)
    return data


def _write_avatars(folder: Path) -> str:
    (folder / "avatars").mkdir(parents=True, exist_ok=True)
    sha256 = hashlib.sha256(AVATAR_MODEL_BYTES).hexdigest()
    (folder / "avatars" / f"{sha256}.vrm").write_bytes(AVATAR_MODEL_BYTES)
    records = avatar_records()
    (folder / "avatars.bin").write_bytes(pack_avatar_records(records))
    table = {
        "format": "mikan-shot-avatars",
        "version": 1,
        "avatars": [
            {
                "name": AVATAR_NAME,
                "client_id": "SyntheticClient",
                "model_sha256": sha256,
                "model": f"avatars/{sha256}.vrm",
                "joint_names": AVATAR_JOINT_NAMES,
                "joint_parents": AVATAR_JOINT_PARENTS,
                "rest_pose": [value for joint in avatar_rest_pose() for value in joint],
                "morph_target_names": AVATAR_MORPH_NAMES,
                "record_count": len(records),
                "record_offset": 0,
            }
        ],
    }
    (folder / "avatars.json").write_text(json.dumps(table), encoding="utf-8")
    return "avatars.json"


# (label, kind, sample rate, channel count, frame count). Each device runs a little off its
# nominal rate, one slow and one fast.
AUDIO_STEMS = [
    ("mic", "input", 48000, 2, 9600),
    ("desktop", "loopback", 44100, 1, 13230),
]
AUDIO_ANCHOR_TIMES_US = [(0, 101000), (0, 149000)]


def audio_stem_anchors(index):
    """Two [frame, time_us] pairs: the stem's start, and half of it at the device's real rate."""
    _, _, _, _, frame_count = AUDIO_STEMS[index]
    first_time, second_time = AUDIO_ANCHOR_TIMES_US[index]
    return [[0, first_time], [frame_count // 2, second_time]]


def _write_stem(path: Path, sample_rate: int, channel_count: int, frame_count: int):
    """A 16 bit PCM WAV holding a 440 Hz tone."""
    samples = []
    for frame in range(frame_count):
        value = int(8000.0 * math.sin(2.0 * math.pi * 440.0 * frame / sample_rate))
        samples.extend([value] * channel_count)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channel_count)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _write_audio(folder: Path) -> dict:
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    stems = []
    for index, (label, kind, sample_rate, channel_count, frame_count) in enumerate(AUDIO_STEMS):
        _write_stem(folder / "audio" / f"{label}.wav", sample_rate, channel_count, frame_count)
        stems.append(
            {
                "label": label,
                "kind": kind,
                "file": f"audio/{label}.wav",
                "sample_rate": sample_rate,
                "channel_count": channel_count,
                "sample_format": "s16",
                "frame_count": frame_count,
                "anchors": audio_stem_anchors(index),
            }
        )
    return {"stems": stems}


TEXTURE_WIDTH = 64
TEXTURE_HEIGHT = 48
# (name, file). The first movie is not written here: the Blender checks render it. The
# second is never written, so its shape is dark.
TEXTURES = [
    ("SRC_Browser", "textures/SRC_Browser.mp4"),
    ("SRC_Missing", "textures/SRC_Missing.mp4"),
]


def shape_local_to_world(index):
    """A turn about +Y and a tilt about +X, and a move, so a quad faces the camera at an angle
    and a wrong composition shows."""
    yaw = math.radians(20.0 - 15.0 * index)
    pitch = math.radians(10.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # yaw @ pitch
    return [
        [cy, sy * sp, sy * cp, -0.3 + 0.25 * index],
        [0.0, cp, -sp, 1.0 + 0.05 * index],
        [-sy, cy * sp, cy * cp, -0.6],
        [0.0, 0.0, 0.0, 1.0],
    ]


# (name, kind, width, height, texture). The shapes the import builds come first, in order.
SHAPES = [
    ("SHP_TierList", "quad", 0.32, 0.18, "SRC_Browser"),
    ("SHP_TierListCopy", "quad", 0.16, 0.12, "SRC_Browser"),
    ("SHP_Missing", "quad", 0.2, 0.1, "SRC_Missing"),
    ("SHP_Blank", "quad", 0.1, 0.2, None),
    ("SHP_Unlisted", "quad", 0.12, 0.12, "SRC_Unlisted"),
    ("SHP_Ball", "sphere", 0.1, 0.1, None),
]


def shapes_block(frame_count):
    textures = [
        {"name": name, "file": file, "width": TEXTURE_WIDTH, "height": TEXTURE_HEIGHT, "frame_count": frame_count}
        for name, file in TEXTURES
    ]
    shapes = []
    for index, (name, kind, width, height, texture) in enumerate(SHAPES):
        entry = {
            "name": name,
            "kind": kind,
            "width": width,
            "height": height,
            "double_sided": index % 2 == 0,
            "transform": _flatten(shape_local_to_world(index)),
        }
        if texture is not None:
            entry.update(material="shapePT", sampler="rgbaTexture", texture=texture)
        shapes.append(entry)
    return textures, shapes


# The surface's mesh, in the surface's own space: a strip two columns wide whose rows bend
# back toward -Z as they go up. Each row is (local y, local z, picture v down from the top).
SURFACE_MESH_FILE = "meshes/character.glb"
# The surface whose mesh file is never written, and the file it names
SURFACE_WITHOUT_MESH_FILE = "SHP_Phantom"
SURFACE_ABSENT_MESH_FILE = "meshes/phantom.glb"
SURFACE_ROWS = [(-0.3, 0.0, 1.0), (-0.1, 0.0, 2.0 / 3.0), (0.1, -0.03, 1.0 / 3.0), (0.3, -0.1, 0.0)]
# The strip shows a crop of the picture's width: (local x, picture u) of its two edges
SURFACE_COLUMNS = [(-0.2, 0.1), (0.2, 0.9)]


def surface_vertices():
    """(local position, glTF (u, v)) per vertex, row by row from the bottom, left then right."""
    return [((x, y, z), (u, v)) for y, z, v in SURFACE_ROWS for x, u in SURFACE_COLUMNS]


def surface_indices():
    """Two triangles per pair of rows, counter-clockwise seen from local +Z."""
    indices = []
    for row in range(len(SURFACE_ROWS) - 1):
        a, b, c, d = 2 * row, 2 * row + 1, 2 * row + 3, 2 * row + 2
        indices += [a, b, c, a, c, d]
    return indices


def surface_point(u, v_down):
    """The local point of the strip that shows the picture at (u, v), v down from the top row."""
    (x0, u0), (x1, u1) = SURFACE_COLUMNS
    x = x0 + (x1 - x0) * (u - u0) / (u1 - u0)
    for (y_low, z_low, v_low), (y_high, z_high, v_high) in zip(SURFACE_ROWS, SURFACE_ROWS[1:]):
        if v_high <= v_down <= v_low:
            t = (v_low - v_down) / (v_low - v_high)
            return (x, y_low + (y_high - y_low) * t, z_low + (z_high - z_low) * t)
    raise ValueError(f"the strip has no row at v {v_down}")


def surface_alpha(u):
    """The colour and alpha movie's alpha at a picture u: nothing at the sides, whole in the
    middle, and a band at half beside it."""
    if SURFACE_ALPHA_OPAQUE[0] <= u < SURFACE_ALPHA_OPAQUE[1]:
        return 1.0
    if SURFACE_ALPHA_HALF[0] <= u < SURFACE_ALPHA_HALF[1]:
        return 0.5
    return 0.0


SURFACE_ALPHA_OPAQUE = (0.3, 0.6)
SURFACE_ALPHA_HALF = (0.6, 0.75)

# (name, file, layout). Appended to the shot's textures. The first is the colour and alpha
# movie, which the Blender checks render. The last has a layout the import does not read.
SURFACE_TEXTURES = [
    ("SRC_Character", "textures/SRC_Character.mp4", "color_alpha"),
    ("SRC_Hologram", "textures/SRC_Hologram.mp4", "depth_alpha"),
]

# (name, kind, texture, alpha cutoff, casts shadow, double sided). Appended to the shot's
# shapes. The surfaces the import builds come first, in order: one cut out by its alpha, one
# showing an opaque movie, one whose movie is missing, one without a picture, and one whose
# texture has an unknown layout, which is dark for it. The last two are skipped: one names a
# mesh file the shot does not hold, and one is of an unknown kind.
SURFACES = [
    ("SHP_Character", "surface", "SRC_Character", 0.25, True, True),
    ("SHP_Poster", "surface", "SRC_Browser", 0.5, False, True),
    ("SHP_Ghost", "surface", "SRC_Missing", 0.5, True, False),
    ("SHP_Mannequin", "surface", None, 0.5, True, True),
    ("SHP_Hologram", "surface", "SRC_Hologram", 0.5, True, True),
    ("SHP_Phantom", "surface", "SRC_Character", 0.5, True, True),
    ("SHP_Cloud", "volume", "SRC_Character", 0.5, True, True),
]


def surface_local_to_world(index):
    """A turn about +Y and a tilt about +X, and a move, each surface on its own spot."""
    yaw = math.radians(-25.0 + 20.0 * index)
    pitch = math.radians(-8.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # yaw @ pitch
    return [
        [cy, sy * sp, sy * cp, 0.5 - 0.3 * index],
        [0.0, cp, -sp, 1.1],
        [-sy, cy * sp, cy * cp, -0.9 + 0.1 * index],
        [0.0, 0.0, 0.0, 1.0],
    ]


def surfaces_block(frame_count):
    """The textures and shapes a shot with surfaces adds to its blocks."""
    textures = [
        {
            "name": name,
            "file": file,
            "width": TEXTURE_WIDTH,
            "height": TEXTURE_HEIGHT,
            "frame_count": frame_count,
            "layout": layout,
        }
        for name, file, layout in SURFACE_TEXTURES
    ]
    shapes = []
    for index, (name, kind, texture, alpha_cutoff, casts_shadow, double_sided) in enumerate(SURFACES):
        entry = {
            "name": name,
            "kind": kind,
            "mesh": SURFACE_ABSENT_MESH_FILE if name == SURFACE_WITHOUT_MESH_FILE else SURFACE_MESH_FILE,
            "transform": _flatten(surface_local_to_world(index)),
            "alpha_cutoff": alpha_cutoff,
            "casts_shadow": casts_shadow,
            "double_sided": double_sided,
        }
        if texture is not None:
            entry.update(material="surfaceCutout", sampler="rgbaTexture", texture=texture)
        shapes.append(entry)
    return textures, shapes


def write_surface_mesh(path: Path):
    vertices = surface_vertices()
    _write_glb(
        path, [position for position, _ in vertices], surface_indices(), [uv for _, uv in vertices], name="character"
    )


def light_local_to_world(index):
    """A turn about +Y and a tilt about +X, and a move, so a light shines down and aside from
    above the table and a wrong composition shows."""
    yaw = math.radians(35.0 + 50.0 * index)
    pitch = math.radians(-60.0 + 20.0 * index)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # yaw @ pitch
    return [
        [cy, sy * sp, sy * cp, 0.4 - 0.3 * index],
        [0.0, cp, -sp, 2.0 + 0.1 * index],
        [-sy, cy * sp, cy * cp, -0.2 * index],
        [0.0, 0.0, 0.0, 1.0],
    ]


# (name, kind, cone angle in degrees, cone range in meters, max wattage, lumens per watt, keys).
# The first changes colour, goes dark and comes back. The second is dark for the whole shot.
# The last is of a kind the import does not build.
LIGHTS = [
    ("LIGHT_gen_0", "spot", 90.0, 0.3, 0.3, 83.0, [[0, 255, 180, 120], [2, 0, 0, 0], [3, 64, 128, 32]]),
    ("LIGHT_gen_1", "spot", 30.0, 1.5, 10.0, 90.0, [[0, 0, 0, 0]]),
    ("LIGHT_grid_0", "grid", 90.0, 0.3, 0.3, 83.0, [[0, 255, 255, 255]]),
]


def lights_table(frame_count):
    return {
        "format": "mikan-shot-lights",
        "version": 1,
        "frame_count": frame_count,
        "lights": [
            {
                "name": name,
                "kind": kind,
                "transform": _flatten(light_local_to_world(index)),
                "cone_angle_degrees": cone_angle,
                "cone_range_meters": cone_range,
                "max_wattage": max_wattage,
                "lumens_per_watt": lumens_per_watt,
                "keys": keys,
            }
            for index, (name, kind, cone_angle, cone_range, max_wattage, lumens_per_watt, keys) in enumerate(LIGHTS)
        ],
    }


# The lens member of a shot with depth of field. The single shot has no lens member, so it
# reads as the default, and the recording's first shot carries this one.
LENS = {"focus_distance": 2.2, "aperture_diameter_mm": 12.5}


def write_synthetic_shot(
    folder,
    with_lighting=True,
    with_avatars=True,
    with_audio=True,
    frame_count=FRAME_COUNT,
    with_shapes=False,
    with_lights=False,
    with_surfaces=False,
    with_lens=False,
) -> Path:
    folder = Path(folder)
    (folder / "meshes").mkdir(parents=True, exist_ok=True)

    (folder / "plate.mp4").write_bytes(b"not a movie")
    _write_glb(folder / "meshes" / "table.glb")

    frames = camera_frames(frame_count)
    track = {
        "format": "mikan-pose-track",
        "version": 1,
        "session_id": "0123456789abcdef0123456789abcdef",
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "first_capture_timestamp_us": frames[0]["capture_timestamp_us"],
        "frames": [
            {
                "time_us": f["time_us"],
                "capture_timestamp_us": f["capture_timestamp_us"],
                "transform": _flatten(f["matrix"]),
                "fx": f["fx"],
                "fy": f["fy"],
                "cx": f["cx"],
                "cy": f["cy"],
            }
            for f in frames
        ],
    }
    (folder / "camera.json").write_text(json.dumps(track), encoding="utf-8")

    manifest = {
        "format": "mikan-shot",
        "version": 1,
        "producer": "synthetic",
        "created_utc": "2026-12-12T00:00:00Z",
        "source": {"capture": "take_synthetic.trackcamera", "session_id": track["session_id"]},
        "space": {"up": "+Y", "forward": "-Z", "handedness": "right", "units": "meters"},
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "frame_count": frame_count,
        "frame_rate": 1.0e6 / FRAME_PERIOD_US,
        "duration_us": frames[-1]["time_us"],
        "plate": "plate.mp4",
        "camera": "camera.json",
        "meshes": [
            {
                "name": "Table",
                "file": "meshes/table.glb",
                "transform": _flatten(mesh_local_to_world()),
                "client_holdout": True,
            }
        ],
    }

    if with_lens:
        manifest["lens"] = dict(LENS)

    if with_lighting:
        lighting = {
            "format": "mikan-shot-lighting",
            "version": 1,
            "space": "stage",
            "sh_coefficients": [0.5] * 27,
            "directionality": 0.6,
            "key_light_direction": [0.0, 1.0, 0.0],
            "key_light_direction_world": [0.0, 1.0, 0.0],
            "stage_to_world": _flatten([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
        }
        (folder / "lighting.json").write_text(json.dumps(lighting), encoding="utf-8")
        _write_environment(folder / "environment.hdr")
        manifest["lighting"] = "lighting.json"
        manifest["environment"] = {
            "file": "environment.hdr",
            "projection": "equirectangular",
            "width": ENVIRONMENT_WIDTH,
            "height": ENVIRONMENT_HEIGHT,
            "center": "-Z",
            "right": "+X",
            "top": "+Y",
        }

    if with_avatars:
        manifest["avatars"] = _write_avatars(folder)

    if with_audio:
        manifest["audio"] = _write_audio(folder)

    if with_shapes:
        manifest["textures"], manifest["shapes"] = shapes_block(frame_count)

    if with_surfaces:
        # After the quads and their textures, when the shot has them
        textures, shapes = surfaces_block(frame_count)
        manifest.setdefault("textures", []).extend(textures)
        manifest.setdefault("shapes", []).extend(shapes)
        write_surface_mesh(folder / SURFACE_MESH_FILE)

    if with_lights:
        (folder / "lights.json").write_text(json.dumps(lights_table(frame_count)), encoding="utf-8")
        manifest["lights"] = "lights.json"

    (folder / "shot.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


RECORDING_ID = "fedcba9876543210fedcba9876543210"
# (folder, scene name, scene id, frame count, with avatars and audio). The second shot is
# shorter, so each scene's frame range is its own.
RECORDING_SHOTS = [
    ("shot_01_SCN_DeskGuest", "SCN_DeskGuest", 2206, FRAME_COUNT, True),
    ("shot_02_SCN_Wide", "SCN_Wide", 2207, FRAME_COUNT - 1, False),
]


def _move_to_shared(recording: Path, source: Path, kind: str, extension: str) -> str:
    """Moves a member into the recording's shared folder under its sha256, as a version 2
    shot names it."""
    data = source.read_bytes()
    name = f"{hashlib.sha256(data).hexdigest()}{extension}"
    target = recording / "shared" / kind / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    source.unlink()
    return f"../shared/{kind}/{name}"


def write_synthetic_recording(folder, with_shapes=False, with_lights=False, with_surfaces=False) -> Path:
    """A recording of two version 2 shots that share one mesh in shared/meshes. The first
    has the avatar, whose model is in shared/avatars, the audio stems and the lens member,
    which the second leaves out. With shapes, each
    shot carries the shapes and textures blocks. With surfaces, each carries the surfaces,
    whose mesh is shared too. With lights, each names a lights.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    listed = []
    for index, (name, scene, scene_id, frame_count, full) in enumerate(RECORDING_SHOTS):
        shot_folder = write_synthetic_shot(
            folder / name,
            with_avatars=full,
            with_audio=full,
            frame_count=frame_count,
            with_shapes=with_shapes,
            with_lights=with_lights,
            with_surfaces=with_surfaces,
            with_lens=full,
        )
        manifest_path = shot_folder / "shot.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(version=2, recording=RECORDING_ID, shot_index=index, scene={"name": scene, "id": scene_id})
        manifest["meshes"][0]["file"] = _move_to_shared(folder, shot_folder / "meshes" / "table.glb", "meshes", ".glb")
        if with_surfaces:
            shared_mesh = _move_to_shared(folder, shot_folder / SURFACE_MESH_FILE, "meshes", ".glb")
            for shape in manifest["shapes"]:
                if shape.get("mesh") == SURFACE_MESH_FILE:
                    shape["mesh"] = shared_mesh
        shutil.rmtree(shot_folder / "meshes")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if full:
            table_path = shot_folder / "avatars.json"
            table = json.loads(table_path.read_text(encoding="utf-8"))
            for avatar in table["avatars"]:
                avatar["model"] = _move_to_shared(folder, shot_folder / avatar["model"], "avatars", ".vrm")
            shutil.rmtree(shot_folder / "avatars")
            table_path.write_text(json.dumps(table), encoding="utf-8")

        listed.append(
            {
                "folder": name,
                "shot_index": index,
                "scene": {"name": scene, "id": 10 + index},
                "frame_count": frame_count,
                "frame_rate": manifest["frame_rate"],
                "duration_us": manifest["duration_us"],
            }
        )

    recording = {
        "format": "mikan-recording",
        "version": 1,
        "producer": "synthetic",
        "created_utc": "2026-12-13T00:00:00Z",
        "recording_id": RECORDING_ID,
        # Listed out of order, so the loader's sort shows
        "shots": list(reversed(listed)),
    }
    (folder / "recording.json").write_text(json.dumps(recording, indent=2), encoding="utf-8")
    return folder
