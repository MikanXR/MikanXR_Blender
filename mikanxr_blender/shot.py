"""Reads a Mikan shot folder (format "mikan-shot", versions 1 and 2) and a recording folder
(format "mikan-recording", version 1) that holds several shots.

Pure Python with no bpy import, so it runs under plain pytest.
Everything returned is in Mikan's world space: right handed, +Y up, -Z forward, meters.
Matrices are 4x4 nested lists in row-major order, as they are stored on disk.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

SHOT_FORMAT = "mikan-shot"
SHOT_VERSION = 2
RECORDING_FORMAT = "mikan-recording"
RECORDING_VERSION = 1
RECORDING_MANIFEST_NAME = "recording.json"
# The folder beside a recording's shot folders that holds the members its shots share
SHARED_FOLDER_NAME = "shared"
POSE_TRACK_FORMAT = "mikan-pose-track"
LIGHTING_FORMAT = "mikan-shot-lighting"
AVATARS_FORMAT = "mikan-shot-avatars"
LIGHTS_FORMAT = "mikan-shot-lights"
AVATARS_BINARY_NAME = "avatars.bin"
# A transform track's record: one float32 matrix, row major, for one plate frame
TRACK_RECORD_BYTES = 64
MANIFEST_NAME = "shot.json"

AUDIO_STEM_KINDS = ("input", "loopback")
AUDIO_SAMPLE_FORMATS = ("s16", "s24", "s32", "f32")

# A joint pose on disk: the rotation quaternion (x, y, z, w), then the translation (x, y, z)
JOINT_POSE_FLOATS = 7

Matrix = list  # 4 rows of 4 floats


class ShotError(Exception):
    """A shot folder that cannot be imported, with a message fit to show the user."""


@dataclass
class CameraFrame:
    time_us: int
    camera_to_world: Matrix
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class ShotMesh:
    name: str
    path: Path
    local_to_world: Matrix
    client_holdout: bool = True
    # The stencil's cull mode, one of CULL_MODES. The import reports it and does not apply it.
    cull_mode: str = "none"
    # local_to_world on each plate frame, for a mesh that moved during the shot. None for one
    # that stood still.
    track: list | None = None


@dataclass
class ShotLighting:
    sh_coefficients: list
    directionality: float
    key_light_direction_world: tuple


@dataclass
class ShotEnvironment:
    path: Path
    width: int
    height: int


@dataclass
class AvatarRecord:
    time_us: int
    # Model space to Mikan world
    root_to_world: Matrix
    # One (qx, qy, qz, qw, tx, ty, tz) per joint, in model space
    joint_poses: list
    # One per morph target, in the order of the avatar's morph_target_names
    morph_weights: list


@dataclass
class ShotAvatar:
    name: str
    client_id: str
    model_sha256: str
    # None when the take holds no model file for the avatar
    model_path: Path | None
    joint_names: list
    joint_parents: list
    # One (qx, qy, qz, qw, tx, ty, tz) per joint, in model space
    rest_pose: list
    morph_target_names: list
    records: list = field(default_factory=list)


@dataclass
class AudioStem:
    label: str
    # "input" for a recording device, "loopback" for what a playback device played
    kind: str
    # The stem's WAV file. The shot may name a file it does not hold.
    path: Path
    sample_rate: int
    channel_count: int
    sample_format: str
    frame_count: int
    # (frame of the stem, time_us in plate time) pairs, in order. Stem frame 0 is plate time 0.
    anchors: list = field(default_factory=list)


@dataclass
class ShotAudio:
    stems: list = field(default_factory=list)


@dataclass
class ShotTexture:
    """A texture movie: the picture a texture source showed, one movie frame per plate frame."""

    name: str
    # The movie file. The shot may name a file it does not hold.
    path: Path
    # The picture's size. A colour and alpha movie is twice as wide.
    width: int
    height: int
    frame_count: int
    # "" for an opaque colour movie. TEXTURE_LAYOUT_COLOR_ALPHA for a movie whose left half is
    # the picture's straight colour and whose right half is its alpha as grey. Any other
    # value is one the add-on does not read, and the shapes that show the texture are skipped.
    layout: str = ""


@dataclass
class ShotShape:
    """A quad shape the scene drew. A quad is the rectangle width by height in its local XY plane,
    centred on the origin and facing local +Z. The picture's top row is at local +Y and its
    left at local -X, seen from +Z."""

    name: str
    kind: str
    width: float
    height: float
    double_sided: bool
    # Shape local to Mikan world. It does not carry the size.
    local_to_world: Matrix
    material: str = ""
    sampler: str = ""
    # The name of one of the shot's textures, or None when the shape has no picture
    texture: str | None = None
    casts_shadow: bool = False
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotBox:
    """A box shape the scene drew: size_x by size_y by size_z meters along its local axes,
    centred on the origin. Each face carries the whole picture (convert.box_faces)."""

    name: str
    size_x: float
    size_y: float
    size_z: float
    # Shape local to Mikan world. It does not carry the size.
    local_to_world: Matrix
    casts_shadow: bool = False
    material: str = ""
    sampler: str = ""
    # The name of one of the shot's textures, or None when the shape has no picture
    texture: str | None = None
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotModelShape:
    """A model shape the scene drew. The mesh is a glTF file in the model's own space, with
    its own materials. A bound picture covers every mesh of it through that mesh's UVs."""

    name: str
    # The model's file. The shot may name a file it does not hold.
    mesh_path: Path
    # Model local to Mikan world, as it stood when the shot began
    local_to_world: Matrix
    casts_shadow: bool = False
    material: str = ""
    sampler: str = ""
    # The name of one of the shot's textures, or None when no picture is bound
    texture: str | None = None
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotShapes:
    """What load_shapes reads from the shapes block, each kind apart."""

    quads: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    models: list = field(default_factory=list)
    surfaces: list = field(default_factory=list)


@dataclass
class ShotStencil:
    """A quad or a box stencil of the scene. A quad is width by height in its local XY plane
    and a box size_x by size_y by size_z along its local axes, both centred on the origin, in
    meters."""

    name: str
    kind: str
    # (width, height) of a quad, (size_x, size_y, size_z) of a box
    size: tuple
    # Stencil local to Mikan world. It does not carry the size.
    local_to_world: Matrix
    # A quad stencil's own flag. The import reports it and does not apply it.
    double_sided: bool = False
    # One of CULL_MODES. The import reports it and does not apply it.
    cull_mode: str = "none"
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotSurface:
    """A picture on a bent mesh, drawn as an alpha cutout. The mesh is a glTF file in the
    surface's local space: the picture faces local +Z with +Y up and its left edge at -X, in
    meters. Its UVs are the picture's, v = 0 at the top row as glTF has it."""

    name: str
    # The mesh file. The shot may name a file it does not hold.
    mesh_path: Path
    # Surface local to Mikan world, as it stood when the shot began. It carries no scale.
    local_to_world: Matrix
    # The picture is there where its alpha is at least this. 0 cuts nothing.
    alpha_cutoff: float = 0.5
    casts_shadow: bool = True
    double_sided: bool = True
    material: str = ""
    sampler: str = ""
    # The name of one of the shot's textures, or None when the surface has no picture
    texture: str | None = None
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotLight:
    """A DMX light of the scene's stage. A spot shines along its local -Z, and its cone angle
    is the full angle. At full output it emits max_wattage * lumens_per_watt lumens."""

    name: str
    kind: str
    # Light local to Mikan world, as it stood when the shot began
    local_to_world: Matrix
    cone_angle_degrees: float
    cone_range_meters: float
    max_wattage: float
    lumens_per_watt: float
    # (plate frame index, red, green, blue) in raw DMX bytes, in frame order, the first on
    # frame 0. A key holds until the next one.
    keys: list = field(default_factory=list)
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotPixelGrid:
    """A DMX pixel grid of the scene's stage: a panel of columns by rows pixels facing its
    local +Z, columns along local +X and rows along local -Y, centred on the origin. Its
    pixels over the shot are an image with a column per pixel, row major from the panel's
    upper left, and a row per plate frame, the first frame at the top."""

    name: str
    # Grid local to Mikan world, as it stood when the shot began
    local_to_world: Matrix
    columns: int
    rows: int
    # A pixel's box (x, y, z) and the centre to centre spacing (x, y), in millimeters
    pixel_size_mm: tuple
    pixel_separation_mm: tuple
    # The emitter spec, which the import takes as one pixel's
    max_wattage: float
    lumens_per_watt: float
    # The image of the pixels, columns * rows wide
    pixels_path: Path
    # The image's height, a row per plate frame
    image_rows: int
    # local_to_world on each plate frame, or None for one that stood still
    track: list | None = None


@dataclass
class ShotLights:
    """What load_lights reads from lights.json, each kind apart."""

    spots: list = field(default_factory=list)
    pixel_grids: list = field(default_factory=list)


@dataclass
class ShotLens:
    """The camera's depth of field. The two values are those of the shot's first frame."""

    # Meters from the camera along its forward axis to the plane in focus
    focus_distance: float = 1.0
    # The entrance pupil's diameter in millimeters. 0 is no depth of field.
    aperture_diameter_mm: float = 0.0
    # (plate frame index, focus_distance, aperture_diameter_mm), in frame order, the first on
    # frame 0, for a lens that changed during the shot. A key holds until the next one. Empty
    # for a lens that kept its values.
    keys: list = field(default_factory=list)


@dataclass
class ShotTracks:
    """The shot's transform tracks: the bytes of tracks.bin, in which a track is frame_count
    records of 16 float32, row major, one per plate frame from frame 0."""

    path: Path
    frame_count: int
    data: bytes

    def read(self, offset: int, label: str) -> list:
        """The matrices of the track that starts at a byte offset, one per plate frame."""
        end = offset + TRACK_RECORD_BYTES * self.frame_count
        if end > len(self.data):
            raise ShotError(
                f"{self.path.name} is {len(self.data)} bytes, and {label} needs {self.frame_count} records of "
                f"{TRACK_RECORD_BYTES} bytes from byte {offset}. The file is short."
            )
        matrices = []
        for values in struct.iter_unpack("<16f", self.data[offset:end]):
            if not all(math.isfinite(value) for value in values):
                raise ShotError(f"{label} holds a value in {self.path.name} that is not a number.")
            matrices.append([list(values[0:4]), list(values[4:8]), list(values[8:12]), list(values[12:16])])
        return matrices


@dataclass
class ShotMatte:
    """The occlusion matte's labels: one 8-bit grey image per plate frame, the plate's size or
    a fraction of it. A label corrects the occlusion meshes' outline at its pixel."""

    folder: Path
    # The printf pattern a plate frame's index, from 0, goes into for its image's name
    pattern: str
    width: int
    height: int
    # The plate frames that have an image, from frame 0
    frame_count: int
    # The half width, in plate pixels, of the band about a mesh's outline the labels may change
    band_px: int

    def image_path(self, plate_frame: int) -> Path:
        return self.folder / (self.pattern % plate_frame)


@dataclass
class Shot:
    folder: Path
    producer: str
    capture_name: str
    session_id: str
    image_width: int
    image_height: int
    frame_rate: float
    plate_path: Path
    frames: list = field(default_factory=list)
    meshes: list = field(default_factory=list)
    lighting: ShotLighting | None = None
    environment: ShotEnvironment | None = None
    avatars: list = field(default_factory=list)
    # None when the take recorded no sound
    audio: ShotAudio | None = None
    textures: list = field(default_factory=list)
    # The quad shapes
    shapes: list = field(default_factory=list)
    # The box shapes
    boxes: list = field(default_factory=list)
    # The model shapes
    models: list = field(default_factory=list)
    # The surface shapes
    surfaces: list = field(default_factory=list)
    # The quad and box stencils. The model stencils are the meshes.
    stencils: list = field(default_factory=list)
    # The spot lights
    lights: list = field(default_factory=list)
    pixel_grids: list = field(default_factory=list)
    # A shot without a lens member has no depth of field
    lens: ShotLens = field(default_factory=ShotLens)
    # None when the shot has no occlusion matte, or one the loader skipped
    matte: ShotMatte | None = None
    version: int = 1
    # Set when the shot is one of a recording's: the recording's id, the shot's place in it,
    # and the scene it recorded
    recording_id: str = ""
    shot_index: int | None = None
    scene_name: str = ""
    scene_id: int | str | None = None
    # What the user should know about parts of the shot the loader skipped
    warnings: list = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return len(self.frames)


def matrix_from_row_major(values) -> Matrix:
    if not isinstance(values, list) or len(values) != 16:
        raise ShotError("A transform needs 16 numbers.")
    try:
        flat = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ShotError("A transform holds a value that is not a number.") from None
    return [flat[0:4], flat[4:8], flat[8:12], flat[12:16]]


def _read_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise ShotError(f"{path.name} is missing from the shot folder.") from None
    except (OSError, json.JSONDecodeError) as error:
        raise ShotError(f"{path.name} could not be read: {error}") from None
    if not isinstance(data, dict):
        raise ShotError(f"{path.name} is not a JSON object.")
    return data


def _require(data: dict, key: str, file_name: str):
    if key not in data:
        raise ShotError(f"{file_name} has no '{key}'.")
    return data[key]


def shared_folder(folder: Path, version: int) -> Path | None:
    """The folder a shot may reach outside its own: a version 2 shot's sibling shared folder."""
    if version < 2:
        return None
    return folder.resolve().parent / SHARED_FOLDER_NAME


def _path_in_folder(folder: Path, relative: str, file_name: str, shared: Path | None = None) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ShotError(f"{file_name} names an empty member.")
    candidate = (folder / relative).resolve()
    # A member has to stay inside the shot folder, or inside the recording's shared folder
    # when the shot has one
    roots = [folder.resolve()] if shared is None else [folder.resolve(), shared]
    if not any(root in candidate.parents for root in roots):
        raise ShotError(f"{file_name} names '{relative}', which is outside the shot folder.")
    return candidate


def _member_path(folder: Path, relative: str, file_name: str, shared: Path | None = None) -> Path:
    candidate = _path_in_folder(folder, relative, file_name, shared)
    if not candidate.is_file():
        where = "the recording's shared folder" if shared is not None and shared in candidate.parents else "the shot folder"
        raise ShotError(f"'{relative}' is missing from {where}.")
    return candidate


def _check_format(data: dict, expected_format: str, max_version: int, file_name: str):
    found = data.get("format")
    if found != expected_format:
        raise ShotError(f"{file_name} is not a {expected_format} file.")
    version = data.get("version")
    if not isinstance(version, int) or version < 1 or version > max_version:
        raise ShotError(
            f"{file_name} is version {version}, and this add-on reads up to version {max_version}. "
            "Update the add-on."
        )


def load_camera_track(path: Path) -> list:
    data = _read_json(path)
    _check_format(data, POSE_TRACK_FORMAT, 2, path.name)
    records = _require(data, "frames", path.name)
    if not isinstance(records, list) or not records:
        raise ShotError(f"{path.name} has no frames.")

    frames = []
    for index, record in enumerate(records):
        try:
            frame = CameraFrame(
                time_us=int(record["time_us"]),
                camera_to_world=matrix_from_row_major(record["transform"]),
                fx=float(record["fx"]),
                fy=float(record["fy"]),
                cx=float(record["cx"]),
                cy=float(record["cy"]),
            )
        except (KeyError, TypeError, ValueError):
            raise ShotError(f"{path.name} frame {index} is malformed.") from None
        if frame.fx <= 0.0 or frame.fy <= 0.0:
            raise ShotError(f"{path.name} frame {index} has no focal length.")
        frames.append(frame)

    frames.sort(key=lambda f: f.time_us)
    return frames


def avatar_record_size(joint_count: int, morph_count: int) -> int:
    """Bytes in one avatars.bin record: the time, the root, the joint poses, the morph weights."""
    return 8 + 4 * (16 + JOINT_POSE_FLOATS * joint_count + morph_count)


def _string_list(entry: dict, key: str, label: str) -> list:
    values = entry.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ShotError(f"{label} '{key}' is not a list of names.")
    return list(values)


def _number_list(entry: dict, key: str, label: str) -> list:
    values = entry.get(key, [])
    if not isinstance(values, list):
        raise ShotError(f"{label} '{key}' is not a list.")
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError):
        raise ShotError(f"{label} '{key}' holds a value that is not a number.") from None


def _non_negative_int(entry: dict, key: str, label: str) -> int:
    value = entry.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ShotError(f"{label} has no valid '{key}'.")
    return value


def _joint_poses(flat: list, joint_count: int) -> list:
    return [tuple(flat[i * JOINT_POSE_FLOATS : (i + 1) * JOINT_POSE_FLOATS]) for i in range(joint_count)]


def _read_avatar_entry(folder: Path, entry, index: int, file_name: str, shared: Path | None):
    """One avatar of avatars.json, and where its records sit in avatars.bin."""
    label = f"{file_name} avatar {index}"
    if not isinstance(entry, dict):
        raise ShotError(f"{label} is malformed.")

    joint_names = _string_list(entry, "joint_names", label)
    joint_count = len(joint_names)
    parents = entry.get("joint_parents", [])
    if not isinstance(parents, list) or not all(isinstance(p, int) and not isinstance(p, bool) for p in parents):
        raise ShotError(f"{label} 'joint_parents' is not a list of indices.")
    if len(parents) != joint_count:
        raise ShotError(f"{label} has {joint_count} joint names and {len(parents)} joint parents.")
    for joint, parent in enumerate(parents):
        if parent < -1 or parent >= joint_count or parent == joint:
            raise ShotError(f"{label} joint {joint} names parent {parent}, which is not a joint.")

    rest = _number_list(entry, "rest_pose", label)
    if len(rest) != JOINT_POSE_FLOATS * joint_count:
        raise ShotError(
            f"{label} has {len(rest)} rest pose values for {joint_count} joints, "
            f"which need {JOINT_POSE_FLOATS * joint_count}."
        )

    model = entry.get("model")
    avatar = ShotAvatar(
        name=str(entry.get("name") or f"Avatar {index}"),
        client_id=str(entry.get("client_id", "")),
        model_sha256=str(entry.get("model_sha256", "")),
        model_path=None if model is None else _member_path(folder, model, file_name, shared),
        joint_names=joint_names,
        joint_parents=list(parents),
        rest_pose=_joint_poses(rest, joint_count),
        morph_target_names=_string_list(entry, "morph_target_names", label),
    )
    record_count = _non_negative_int(entry, "record_count", label)
    record_offset = _non_negative_int(entry, "record_offset", label)
    return avatar, record_count, record_offset


def _read_avatar_records(avatar: ShotAvatar, data: bytes, record_count: int, record_offset: int, label: str):
    joint_count = len(avatar.joint_names)
    morph_count = len(avatar.morph_target_names)
    size = avatar_record_size(joint_count, morph_count)
    end = record_offset + size * record_count
    if end > len(data):
        raise ShotError(
            f"{AVATARS_BINARY_NAME} is {len(data)} bytes, and {label} needs {record_count} records of "
            f"{size} bytes from byte {record_offset}. The file is short."
        )

    record_format = struct.Struct(f"<q{16 + JOINT_POSE_FLOATS * joint_count + morph_count}f")
    joints_end = 17 + JOINT_POSE_FLOATS * joint_count
    previous_time = None
    for values in record_format.iter_unpack(data[record_offset:end]):
        time_us = values[0]
        if previous_time is not None and time_us < previous_time:
            raise ShotError(f"{label} has records out of time order.")
        previous_time = time_us
        avatar.records.append(
            AvatarRecord(
                time_us=time_us,
                root_to_world=matrix_from_row_major(list(values[1:17])),
                joint_poses=_joint_poses(values[17:joints_end], joint_count),
                morph_weights=list(values[joints_end:]),
            )
        )
    return end


def load_avatars(folder: Path, relative: str, shared: Path | None = None) -> list:
    """The avatars that avatars.json names, with their records from avatars.bin."""
    table_path = _member_path(folder, relative, MANIFEST_NAME, shared)
    table = _read_json(table_path)
    _check_format(table, AVATARS_FORMAT, 1, table_path.name)
    entries = _require(table, "avatars", table_path.name)
    if not isinstance(entries, list):
        raise ShotError(f"{table_path.name} 'avatars' is not a list.")

    binary_path = _member_path(folder, AVATARS_BINARY_NAME, table_path.name, shared)
    try:
        data = binary_path.read_bytes()
    except OSError as error:
        raise ShotError(f"{AVATARS_BINARY_NAME} could not be read: {error}") from None

    avatars = []
    blocks = []
    for index, entry in enumerate(entries):
        label = f"{table_path.name} avatar {index}"
        avatar, record_count, record_offset = _read_avatar_entry(folder, entry, index, table_path.name, shared)
        end = _read_avatar_records(avatar, data, record_count, record_offset, label)
        if record_count:
            blocks.append((record_offset, end, label))
        avatars.append(avatar)

    # Each avatar's records are a block of their own
    blocks.sort()
    for (_, first_end, first_label), (second_start, _, second_label) in zip(blocks, blocks[1:]):
        if second_start < first_end:
            raise ShotError(f"{first_label} and {second_label} share bytes of {AVATARS_BINARY_NAME}.")
    return avatars


def _positive_int(entry: dict, key: str, label: str) -> int:
    value = _non_negative_int(entry, key, label)
    if value == 0:
        raise ShotError(f"{label} has no valid '{key}'.")
    return value


def _one_of(entry: dict, key: str, allowed: tuple, label: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or value not in allowed:
        raise ShotError(f"{label} '{key}' is {value!r}, which is not one of {', '.join(allowed)}.")
    return value


def _read_anchors(entry: dict, label: str) -> list:
    values = entry.get("anchors", [])
    if not isinstance(values, list):
        raise ShotError(f"{label} 'anchors' is not a list.")
    anchors = []
    for value in values:
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            or value[0] < 0
        ):
            raise ShotError(f"{label} 'anchors' holds an entry that is not a [frame, time_us] pair.")
        # A rate is measured between anchors, so both the frame and the time have to advance
        if anchors and (value[0] <= anchors[-1][0] or value[1] <= anchors[-1][1]):
            raise ShotError(f"{label} has anchors out of order.")
        anchors.append((value[0], value[1]))
    return anchors


def load_audio(folder: Path, block, shared: Path | None = None) -> ShotAudio:
    """The stems that shot.json's audio block names. A stem's file is not required to exist."""
    if not isinstance(block, dict):
        raise ShotError(f"{MANIFEST_NAME} has a malformed audio block.")
    entries = _require(block, "stems", MANIFEST_NAME)
    if not isinstance(entries, list):
        raise ShotError(f"{MANIFEST_NAME} audio 'stems' is not a list.")

    audio = ShotAudio()
    for index, entry in enumerate(entries):
        label = f"{MANIFEST_NAME} audio stem {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        name = entry.get("label")
        if not isinstance(name, str) or not name:
            raise ShotError(f"{label} has no valid 'label'.")
        audio.stems.append(
            AudioStem(
                label=name,
                kind=_one_of(entry, "kind", AUDIO_STEM_KINDS, label),
                path=_path_in_folder(folder, entry.get("file", ""), MANIFEST_NAME, shared),
                sample_rate=_positive_int(entry, "sample_rate", label),
                channel_count=_positive_int(entry, "channel_count", label),
                sample_format=_one_of(entry, "sample_format", AUDIO_SAMPLE_FORMATS, label),
                frame_count=_non_negative_int(entry, "frame_count", label),
                anchors=_read_anchors(entry, label),
            )
        )
    return audio


def stem_measured_rate(stem: AudioStem) -> float | None:
    """Frames of the stem per second of plate time, between its first and last anchor.

    None when the stem has fewer than two anchors.
    """
    if len(stem.anchors) < 2:
        return None
    (first_frame, first_time), (last_frame, last_time) = stem.anchors[0], stem.anchors[-1]
    return (last_frame - first_frame) * 1.0e6 / (last_time - first_time)


def _name_of(entry: dict, label: str) -> str:
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ShotError(f"{label} has no valid 'name'.")
    return name


def _optional_string(entry: dict, key: str, label: str) -> str | None:
    value = entry.get(key)
    if value is not None and not isinstance(value, str):
        raise ShotError(f"{label} '{key}' is not a string.")
    return value


def _positive_number(entry: dict, key: str, label: str) -> float:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ShotError(f"{label} has no valid '{key}'.")
    return float(value)


def load_tracks(folder: Path, block, shared: Path | None = None) -> ShotTracks:
    """shot.json's tracks member, with the bytes of the file it names."""
    label = f"{MANIFEST_NAME} tracks"
    if not isinstance(block, dict):
        raise ShotError(f"{MANIFEST_NAME} has a malformed tracks member.")
    path = _member_path(folder, block.get("file", ""), MANIFEST_NAME, shared)
    frame_count = _positive_int(block, "frame_count", label)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ShotError(f"{path.name} could not be read: {error}") from None
    return ShotTracks(path=path, frame_count=frame_count, data=data)


def _read_track(entry: dict, name: str, label: str, tracks: ShotTracks | None, warnings: list):
    """The per frame matrices of an entry that has a track, or None for one that has none.

    An entry with a track in a shot that names no tracks file stays where its transform puts
    it, with a line added to warnings.
    """
    if "track" not in entry:
        return None
    track = entry["track"]
    if not isinstance(track, dict):
        raise ShotError(f"{label} has a malformed 'track'.")
    offset = _non_negative_int(track, "offset", f"{label} track")
    if tracks is None:
        warnings.append(
            f"'{name}' has a transform track and {MANIFEST_NAME} names no tracks file, so it stays where it "
            "stood when the shot began."
        )
        return None
    return tracks.read(offset, label)


TEXTURE_LAYOUT_COLOR_ALPHA = "color_alpha"
# The layouts the add-on reads. A texture without the key is an opaque colour movie.
TEXTURE_LAYOUTS = ("", TEXTURE_LAYOUT_COLOR_ALPHA)


def load_textures(folder: Path, block, shared: Path | None = None) -> list:
    """The texture movies shot.json's textures block names. A movie's file is not required to
    exist. A texture of a layout the add-on does not read is listed all the same, so the
    shapes that show it can be told from the ones naming a texture the shot does not list."""
    if not isinstance(block, list):
        raise ShotError(f"{MANIFEST_NAME} 'textures' is not a list.")
    textures = []
    for index, entry in enumerate(block):
        label = f"{MANIFEST_NAME} texture {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        name = _name_of(entry, label)
        if any(texture.name == name for texture in textures):
            raise ShotError(f"{MANIFEST_NAME} names the texture '{name}' more than once.")
        layout = entry.get("layout", "")
        if not isinstance(layout, str) or ("layout" in entry and not layout):
            raise ShotError(f"{label} has no valid 'layout'.")
        textures.append(
            ShotTexture(
                name=name,
                path=_path_in_folder(folder, entry.get("file", ""), MANIFEST_NAME, shared),
                width=_positive_int(entry, "width", label),
                height=_positive_int(entry, "height", label),
                frame_count=_non_negative_int(entry, "frame_count", label),
                layout=layout,
            )
        )
    return textures


SHAPE_KIND_QUAD = "quad"
SHAPE_KIND_BOX = "box"
SHAPE_KIND_MODEL = "model"
SHAPE_KIND_SURFACE = "surface"
SHAPE_KINDS = (SHAPE_KIND_QUAD, SHAPE_KIND_BOX, SHAPE_KIND_MODEL, SHAPE_KIND_SURFACE)
# The kinds whose entry names a mesh file
SHAPE_KINDS_WITH_A_MESH = (SHAPE_KIND_MODEL, SHAPE_KIND_SURFACE)

# A stencil's cull mode, by its project name. With an axis, the stencil draws only while the
# camera is on the positive side of that local axis.
CULL_MODES = ("none", "zAxis", "yAxis", "xAxis")


def _flag(entry: dict, key: str, default: bool, label: str) -> bool:
    value = entry.get(key, default)
    if not isinstance(value, bool):
        raise ShotError(f"{label} '{key}' is not true or false.")
    return value


def _cull_mode(entry: dict, label: str) -> str:
    """An entry's cull mode, "none" when it has none. A mode the add-on does not know is kept
    as it is written, since the import only reports it."""
    value = entry.get("cull_mode", "none")
    if not isinstance(value, str) or not value:
        raise ShotError(f"{label} 'cull_mode' is not a name.")
    return value


def load_shapes(
    folder: Path,
    block,
    textures: list,
    warnings: list,
    shared: Path | None = None,
    tracks: ShotTracks | None = None,
) -> ShotShapes:
    """The shapes shot.json's shapes block names that the add-on builds, each kind apart.

    A shape of a kind it does not build is skipped, and so is a surface or a model with no
    mesh, which is how the shot lists one it had no mesh for when the shot began. A shape
    naming a texture the shot does not list, or one of a layout the add-on does not read,
    keeps no picture. Each adds a line to warnings. A mesh file is not required to exist.
    A shape that moved carries its track, read from tracks.
    """
    if not isinstance(block, list):
        raise ShotError(f"{MANIFEST_NAME} 'shapes' is not a list.")
    layouts = {texture.name: texture.layout for texture in textures}
    shapes = ShotShapes()
    for index, entry in enumerate(block):
        label = f"{MANIFEST_NAME} shape {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        name = _name_of(entry, label)
        kind = entry.get("kind")
        if kind not in SHAPE_KINDS:
            warnings.append(f"The shape '{name}' is skipped: its kind {kind!r} is not one this add-on builds.")
            continue
        # A surface draws both faces unless the shot says otherwise, as the live one does
        double_sided = _flag(entry, "double_sided", kind == SHAPE_KIND_SURFACE, label)
        texture = _optional_string(entry, "texture", label)
        if texture is not None and texture not in layouts:
            warnings.append(
                f"The shape '{name}' names the texture '{texture}', which the shot does not list, so it has no picture."
            )
            texture = None
        if texture is not None and layouts[texture] not in TEXTURE_LAYOUTS:
            warnings.append(
                f"The shape '{name}' names the texture '{texture}', whose layout {layouts[texture]!r} is not one "
                "this add-on reads, so it has no picture."
            )
            texture = None
        common = dict(
            name=name,
            local_to_world=matrix_from_row_major(_require(entry, "transform", MANIFEST_NAME)),
            # A surface casts a shadow unless the shot says otherwise. The other kinds cast
            # none when the shot does not say, as the shots written before the key had it.
            casts_shadow=_flag(entry, "casts_shadow", kind == SHAPE_KIND_SURFACE, label),
            material=_optional_string(entry, "material", label) or "",
            sampler=_optional_string(entry, "sampler", label) or "",
            texture=texture,
        )
        if kind in SHAPE_KINDS_WITH_A_MESH and "mesh" not in entry:
            warnings.append(f"The shape '{name}' is skipped: the shot holds no mesh for it.")
            continue
        common["track"] = _read_track(entry, name, label, tracks, warnings)
        if kind == SHAPE_KIND_SURFACE:
            alpha_cutoff = _non_negative_number(entry, "alpha_cutoff", label) if "alpha_cutoff" in entry else 0.5
            if alpha_cutoff > 1.0:
                raise ShotError(f"{label} has no valid 'alpha_cutoff'.")
            shapes.surfaces.append(
                ShotSurface(
                    mesh_path=_path_in_folder(folder, entry.get("mesh", ""), MANIFEST_NAME, shared),
                    alpha_cutoff=alpha_cutoff,
                    double_sided=double_sided,
                    **common,
                )
            )
        elif kind == SHAPE_KIND_MODEL:
            shapes.models.append(
                ShotModelShape(
                    mesh_path=_path_in_folder(folder, entry.get("mesh", ""), MANIFEST_NAME, shared), **common
                )
            )
        elif kind == SHAPE_KIND_BOX:
            shapes.boxes.append(
                ShotBox(
                    size_x=_positive_number(entry, "size_x", label),
                    size_y=_positive_number(entry, "size_y", label),
                    size_z=_positive_number(entry, "size_z", label),
                    **common,
                )
            )
        else:
            shapes.quads.append(
                ShotShape(
                    kind=kind,
                    width=_positive_number(entry, "width", label),
                    height=_positive_number(entry, "height", label),
                    double_sided=double_sided,
                    **common,
                )
            )
    return shapes


STENCIL_KIND_QUAD = "quad"
STENCIL_KIND_BOX = "box"
STENCIL_KINDS = (STENCIL_KIND_QUAD, STENCIL_KIND_BOX)


def load_stencils(block, warnings: list, tracks: ShotTracks | None = None) -> list:
    """The quad and box stencils shot.json's stencils block names.

    A stencil of a kind the add-on does not build is skipped, with a line added to warnings.
    A stencil that moved carries its track, read from tracks.
    """
    if not isinstance(block, list):
        raise ShotError(f"{MANIFEST_NAME} 'stencils' is not a list.")
    stencils = []
    for index, entry in enumerate(block):
        label = f"{MANIFEST_NAME} stencil {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        name = _name_of(entry, label)
        kind = entry.get("kind")
        if kind not in STENCIL_KINDS:
            warnings.append(f"The stencil '{name}' is skipped: its kind {kind!r} is not one this add-on builds.")
            continue
        keys = ("width", "height") if kind == STENCIL_KIND_QUAD else ("size_x", "size_y", "size_z")
        stencils.append(
            ShotStencil(
                name=name,
                kind=kind,
                size=tuple(_positive_number(entry, key, label) for key in keys),
                local_to_world=matrix_from_row_major(_require(entry, "transform", MANIFEST_NAME)),
                double_sided=_flag(entry, "double_sided", False, label),
                cull_mode=_cull_mode(entry, label),
                track=_read_track(entry, name, label, tracks, warnings),
            )
        )
    return stencils


def _non_negative_number(entry: dict, key: str, label: str) -> float:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ShotError(f"{label} has no valid '{key}'.")
    return float(value)


def _read_light_keys(entry: dict, label: str) -> list:
    values = entry.get("keys")
    if not isinstance(values, list) or not values:
        raise ShotError(f"{label} has no 'keys'.")
    keys = []
    for value in values:
        if (
            not isinstance(value, list)
            or len(value) != 4
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            or value[0] < 0
            or not all(0 <= v <= 255 for v in value[1:])
        ):
            raise ShotError(f"{label} 'keys' holds an entry that is not a [frame, red, green, blue] key in bytes.")
        if keys and value[0] <= keys[-1][0]:
            raise ShotError(f"{label} has keys out of order.")
        keys.append(tuple(value))
    # A key holds until the next, so the light has a colour from the first frame only when
    # its first key is there
    if keys[0][0] != 0:
        raise ShotError(f"{label} has its first key on frame {keys[0][0]}, not on frame 0.")
    return keys


LIGHT_KIND_SPOT = "spot"
LIGHT_KIND_PIXEL_GRID = "pixel_grid"
LIGHT_KINDS = (LIGHT_KIND_SPOT, LIGHT_KIND_PIXEL_GRID)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(path: Path):
    """(width, height) of a PNG file from its header, or None for a file that is not one."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(24)
    except OSError:
        return None
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", header[16:24])


def _positive_numbers(entry: dict, key: str, count: int, label: str) -> tuple:
    values = entry.get(key)
    if not isinstance(values, list) or len(values) != count:
        raise ShotError(f"{label} '{key}' is not a list of {count} numbers.")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
            raise ShotError(f"{label} '{key}' holds a value that is not a number above 0.")
    return tuple(float(value) for value in values)


def _read_pixel_grid(
    folder: Path, entry: dict, name: str, label: str, file_name: str, frame_count: int, warnings: list, shared, tracks
):
    """A pixel grid of lights.json, or None with a line added to warnings for a grid whose
    image is missing, is not a PNG, or is not one column per pixel wide."""
    columns = _positive_int(entry, "columns", label)
    rows = _positive_int(entry, "rows", label)
    grid = ShotPixelGrid(
        name=name,
        local_to_world=matrix_from_row_major(_require(entry, "transform", file_name)),
        columns=columns,
        rows=rows,
        pixel_size_mm=_positive_numbers(entry, "pixel_size_mm", 3, label),
        pixel_separation_mm=_positive_numbers(entry, "pixel_separation_mm", 2, label),
        max_wattage=_non_negative_number(entry, "max_wattage", label),
        lumens_per_watt=_non_negative_number(entry, "lumens_per_watt", label),
        pixels_path=_path_in_folder(folder, entry.get("pixels", ""), file_name, shared),
        image_rows=0,
    )
    if not grid.pixels_path.is_file():
        warnings.append(
            f"The pixel grid '{name}' is skipped: its image '{grid.pixels_path.name}' is missing from the shot folder."
        )
        return None
    size = png_size(grid.pixels_path)
    if size is None:
        warnings.append(f"The pixel grid '{name}' is skipped: its image '{grid.pixels_path.name}' is not a PNG.")
        return None
    width, height = size
    if width != columns * rows or height < 1:
        warnings.append(
            f"The pixel grid '{name}' is skipped: its image '{grid.pixels_path.name}' is {width} by {height} pixels, "
            f"and a grid of {columns} by {rows} pixels has an image {columns * rows} wide."
        )
        return None
    if height != frame_count:
        warnings.append(
            f"The pixel grid '{name}' has an image of {height} rows, and {file_name} says the shot has {frame_count} "
            "frames. A plate frame past the last row shows the last row."
        )
    grid.image_rows = height
    grid.track = _read_track(entry, name, label, tracks, warnings)
    return grid


def load_lights(
    folder: Path, relative: str, warnings: list, shared: Path | None = None, tracks: ShotTracks | None = None
) -> ShotLights:
    """The lights that lights.json names that the add-on builds, the spots and the pixel grids
    apart.

    A light of a kind it does not build is skipped, and so is a pixel grid whose image the
    add-on cannot use. Each adds a line to warnings. A light that moved carries its track,
    read from tracks, the shot's own.
    """
    path = _member_path(folder, relative, MANIFEST_NAME, shared)
    table = _read_json(path)
    _check_format(table, LIGHTS_FORMAT, 1, path.name)
    frame_count = _non_negative_int(table, "frame_count", path.name)
    entries = _require(table, "lights", path.name)
    if not isinstance(entries, list):
        raise ShotError(f"{path.name} 'lights' is not a list.")

    lights = ShotLights()
    for index, entry in enumerate(entries):
        label = f"{path.name} light {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        name = _name_of(entry, label)
        kind = entry.get("kind")
        if kind not in LIGHT_KINDS:
            warnings.append(f"The light '{name}' is skipped: its kind {kind!r} is not one this add-on builds.")
            continue
        if kind == LIGHT_KIND_PIXEL_GRID:
            grid = _read_pixel_grid(folder, entry, name, label, path.name, frame_count, warnings, shared, tracks)
            if grid is not None:
                lights.pixel_grids.append(grid)
            continue
        lights.spots.append(
            ShotLight(
                name=name,
                kind=kind,
                local_to_world=matrix_from_row_major(_require(entry, "transform", path.name)),
                # The editor does not clamp either, so a light can carry a 0 for both
                cone_angle_degrees=_non_negative_number(entry, "cone_angle_degrees", label),
                cone_range_meters=_non_negative_number(entry, "cone_range_meters", label),
                max_wattage=_non_negative_number(entry, "max_wattage", label),
                lumens_per_watt=_non_negative_number(entry, "lumens_per_watt", label),
                keys=_read_light_keys(entry, label),
                track=_read_track(entry, name, label, tracks, warnings),
            )
        )
    return lights


def _read_lens_keys(block: dict, label: str) -> list:
    """The lens member's keys, each held to what the member's own two values are held to."""
    values = block.get("keys", [])
    if not isinstance(values, list):
        raise ShotError(f"{label} 'keys' is not a list.")
    keys = []
    for value in values:
        if (
            not isinstance(value, list)
            or len(value) != 3
            or isinstance(value[0], bool)
            or not isinstance(value[0], int)
            or value[0] < 0
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value[1:])
            or value[1] <= 0.0
            or value[2] < 0.0
        ):
            raise ShotError(
                f"{label} 'keys' holds an entry that is not a [frame, focus_distance, aperture_diameter_mm] key "
                "with a focus distance above 0 and an aperture of 0 or more."
            )
        if keys and value[0] <= keys[-1][0]:
            raise ShotError(f"{label} has keys out of order.")
        keys.append((value[0], float(value[1]), float(value[2])))
    # A key holds until the next, so the lens has its values from the first frame only when
    # its first key is there
    if keys and keys[0][0] != 0:
        raise ShotError(f"{label} has its first key on frame {keys[0][0]}, not on frame 0.")
    return keys


def load_lens(block) -> ShotLens:
    """shot.json's lens member. Both of its values are required, and its keys are not."""
    label = f"{MANIFEST_NAME} lens"
    if not isinstance(block, dict):
        raise ShotError(f"{MANIFEST_NAME} has a malformed lens.")
    return ShotLens(
        focus_distance=_positive_number(block, "focus_distance", label),
        aperture_diameter_mm=_non_negative_number(block, "aperture_diameter_mm", label),
        keys=_read_lens_keys(block, label),
    )


# A matte label's grey: the meshes cover the pixel and the real object does not, the meshes'
# answer stands, and the real object covers the pixel though the meshes do not
MATTE_LABEL_REMOVED = 0
MATTE_LABEL_KEEP = 128
MATTE_LABEL_ADDED = 255

# A file name with one whole number in it, as printf writes it
_MATTE_PATTERN = re.compile(r"[^%/\\]*%0?\d*d[^%/\\]*")


def load_matte(folder: Path, block, plate_frame_count: int, warnings: list) -> ShotMatte | None:
    """shot.json's matte member, or None with a line added to warnings for a matte whose
    images are not all there, are not PNG files, or are not the size the member gives."""
    label = f"{MANIFEST_NAME} matte"
    if not isinstance(block, dict):
        raise ShotError(f"{MANIFEST_NAME} has a malformed matte.")
    pattern = block.get("pattern")
    if not isinstance(pattern, str) or not _MATTE_PATTERN.fullmatch(pattern):
        raise ShotError(f"{label} 'pattern' is not a file name with one %d in it.")
    matte = ShotMatte(
        folder=_path_in_folder(folder, block.get("folder", ""), MANIFEST_NAME),
        pattern=pattern,
        width=_positive_int(block, "width", label),
        height=_positive_int(block, "height", label),
        frame_count=_positive_int(block, "frame_count", label),
        band_px=_non_negative_int(block, "band_px", label),
    )

    missing = [index for index in range(matte.frame_count) if not matte.image_path(index).is_file()]
    if missing:
        warnings.append(
            f"The occlusion matte is skipped: {len(missing)} of its {matte.frame_count} images are missing from "
            f"'{matte.folder.name}', the first '{matte.image_path(missing[0]).name}'."
        )
        return None
    for index in range(matte.frame_count):
        path = matte.image_path(index)
        size = png_size(path)
        if size is None:
            warnings.append(f"The occlusion matte is skipped: its image '{path.name}' is not a PNG.")
            return None
        if size != (matte.width, matte.height):
            warnings.append(
                f"The occlusion matte is skipped: its image '{path.name}' is {size[0]} by {size[1]} pixels, and "
                f"{MANIFEST_NAME} says the matte is {matte.width} by {matte.height}."
            )
            return None
    if matte.frame_count != plate_frame_count:
        warnings.append(
            f"The occlusion matte has {matte.frame_count} images, and the shot has {plate_frame_count} frames. "
            "A plate frame past the last image shows the last image."
        )
    return matte


def _read_recording_keys(manifest: dict, shot: Shot):
    """The keys a shot written as part of a recording carries. Each is optional."""
    recording_id = manifest.get("recording", "")
    if not isinstance(recording_id, str):
        raise ShotError(f"{MANIFEST_NAME} 'recording' is not a string.")
    shot.recording_id = recording_id

    if "shot_index" in manifest:
        shot.shot_index = _non_negative_int(manifest, "shot_index", MANIFEST_NAME)

    if "scene" in manifest:
        scene = manifest["scene"]
        if not isinstance(scene, dict):
            raise ShotError(f"{MANIFEST_NAME} has a malformed scene.")
        name = scene.get("name", "")
        scene_id = scene.get("id")
        if not isinstance(name, str):
            raise ShotError(f"{MANIFEST_NAME} scene 'name' is not a string.")
        if scene_id is not None and (isinstance(scene_id, bool) or not isinstance(scene_id, (int, str))):
            raise ShotError(f"{MANIFEST_NAME} scene 'id' is not a number or a string.")
        shot.scene_name = name
        shot.scene_id = scene_id


def resolve_shot_folder(path) -> Path:
    """Accepts the folder or its shot.json."""
    path = Path(path)
    if path.is_file() and path.name == MANIFEST_NAME:
        return path.parent
    return path


def load_shot(path) -> Shot:
    folder = resolve_shot_folder(path)
    if not folder.is_dir():
        raise ShotError(f"'{folder}' is not a folder.")

    manifest = _read_json(folder / MANIFEST_NAME)
    _check_format(manifest, SHOT_FORMAT, SHOT_VERSION, MANIFEST_NAME)
    version = manifest["version"]
    shared = shared_folder(folder, version)

    width = int(_require(manifest, "image_width", MANIFEST_NAME))
    height = int(_require(manifest, "image_height", MANIFEST_NAME))
    if width <= 0 or height <= 0:
        raise ShotError(f"{MANIFEST_NAME} has no image size.")

    source = manifest.get("source", {})
    shot = Shot(
        folder=folder,
        producer=str(manifest.get("producer", "")),
        capture_name=str(source.get("capture", "")),
        session_id=str(source.get("session_id", "")),
        image_width=width,
        image_height=height,
        frame_rate=float(manifest.get("frame_rate", 0.0) or 0.0),
        plate_path=_member_path(folder, _require(manifest, "plate", MANIFEST_NAME), MANIFEST_NAME, shared),
        version=version,
    )
    _read_recording_keys(manifest, shot)

    camera_path = _member_path(folder, _require(manifest, "camera", MANIFEST_NAME), MANIFEST_NAME, shared)
    shot.frames = load_camera_track(camera_path)

    if "lens" in manifest:
        shot.lens = load_lens(manifest["lens"])

    tracks = None
    if "tracks" in manifest:
        tracks = load_tracks(folder, manifest["tracks"], shared)
        if tracks.frame_count != shot.frame_count:
            shot.warnings.append(
                f"The transform tracks have {tracks.frame_count} records each, and the shot has {shot.frame_count} "
                "frames. A plate frame past a track's last record shows the last record."
            )

    for index, entry in enumerate(manifest.get("meshes", [])):
        label = f"{MANIFEST_NAME} mesh {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        mesh_path = _member_path(folder, entry.get("file", ""), MANIFEST_NAME, shared)
        name = str(entry.get("name") or mesh_path.stem)
        shot.meshes.append(
            ShotMesh(
                name=name,
                path=mesh_path,
                local_to_world=matrix_from_row_major(_require(entry, "transform", MANIFEST_NAME)),
                client_holdout=bool(entry.get("client_holdout", True)),
                cull_mode=_cull_mode(entry, label),
                track=_read_track(entry, name, label, tracks, shot.warnings),
            )
        )

    if "lighting" in manifest:
        lighting_path = _member_path(folder, manifest["lighting"], MANIFEST_NAME, shared)
        lighting = _read_json(lighting_path)
        _check_format(lighting, LIGHTING_FORMAT, 1, lighting_path.name)
        direction = lighting.get("key_light_direction_world", [0.0, 0.0, 0.0])
        if not isinstance(direction, list) or len(direction) != 3:
            raise ShotError(f"{lighting_path.name} has a malformed key light direction.")
        shot.lighting = ShotLighting(
            sh_coefficients=[float(v) for v in lighting.get("sh_coefficients", [])],
            directionality=float(lighting.get("directionality", 0.0)),
            key_light_direction_world=tuple(float(v) for v in direction),
        )

    if "environment" in manifest:
        environment = manifest["environment"]
        if not isinstance(environment, dict):
            raise ShotError(f"{MANIFEST_NAME} has a malformed environment.")
        shot.environment = ShotEnvironment(
            path=_member_path(folder, environment.get("file", ""), MANIFEST_NAME, shared),
            width=int(environment.get("width", 0)),
            height=int(environment.get("height", 0)),
        )

    if "avatars" in manifest:
        shot.avatars = load_avatars(folder, manifest["avatars"], shared)

    if "audio" in manifest:
        shot.audio = load_audio(folder, manifest["audio"], shared)

    if "textures" in manifest:
        shot.textures = load_textures(folder, manifest["textures"], shared)

    if "shapes" in manifest:
        shapes = load_shapes(folder, manifest["shapes"], shot.textures, shot.warnings, shared, tracks)
        shot.shapes, shot.boxes, shot.models, shot.surfaces = shapes.quads, shapes.boxes, shapes.models, shapes.surfaces

    if "stencils" in manifest:
        shot.stencils = load_stencils(manifest["stencils"], shot.warnings, tracks)

    if "lights" in manifest:
        lights = load_lights(folder, manifest["lights"], shot.warnings, shared, tracks)
        shot.lights, shot.pixel_grids = lights.spots, lights.pixel_grids

    if "matte" in manifest:
        shot.matte = load_matte(folder, manifest["matte"], shot.frame_count, shot.warnings)

    return shot


@dataclass
class RecordingShot:
    """One shot a recording lists, as recording.json describes it."""

    folder: Path
    shot_index: int
    scene: str = ""
    frame_count: int = 0
    frame_rate: float = 0.0
    duration_us: int = 0

    @property
    def name(self) -> str:
        return self.folder.name


@dataclass
class Recording:
    folder: Path
    producer: str
    created_utc: str
    recording_id: str
    # In shot_index order. Only the shots whose folders the recording holds.
    shots: list = field(default_factory=list)
    # What the user should know about the listing, such as a shot whose folder is missing
    warnings: list = field(default_factory=list)


def resolve_recording_folder(path) -> Path:
    """Accepts the folder or its recording.json."""
    path = Path(path)
    if path.is_file() and path.name == RECORDING_MANIFEST_NAME:
        return path.parent
    return path


def load_recording(path) -> Recording:
    """The shots recording.json lists, in shot_index order. It checks that each shot folder
    holds a shot.json and reads nothing else of a shot: load each with load_shot.

    A listed shot whose folder is missing is left out with a warning, since a shot may have
    failed to record. A shot folder without a shot.json is an error.
    """
    folder = resolve_recording_folder(path)
    if not folder.is_dir():
        raise ShotError(f"'{folder}' is not a folder.")

    file_name = RECORDING_MANIFEST_NAME
    manifest = _read_json(folder / file_name)
    _check_format(manifest, RECORDING_FORMAT, RECORDING_VERSION, file_name)

    recording_id = manifest.get("recording_id", "")
    if not isinstance(recording_id, str):
        raise ShotError(f"{file_name} 'recording_id' is not a string.")
    recording = Recording(
        folder=folder,
        producer=str(manifest.get("producer", "")),
        created_utc=str(manifest.get("created_utc", "")),
        recording_id=recording_id,
    )

    entries = _require(manifest, "shots", file_name)
    if not isinstance(entries, list):
        raise ShotError(f"{file_name} 'shots' is not a list.")

    shots = []
    for index, entry in enumerate(entries):
        label = f"{file_name} shot {index}"
        if not isinstance(entry, dict):
            raise ShotError(f"{label} is malformed.")
        relative = entry.get("folder", "")
        if not isinstance(relative, str) or not relative:
            raise ShotError(f"{label} has no valid 'folder'.")
        shot_folder = (folder / relative).resolve()
        # A shot folder sits directly in the recording folder
        if shot_folder.parent != folder.resolve():
            raise ShotError(f"{label} names '{relative}', which is not a folder of the recording's own.")
        # The scene is the same object a shot's own manifest carries
        scene_entry = entry.get("scene", {})
        if not isinstance(scene_entry, dict):
            raise ShotError(f"{label} 'scene' is malformed.")
        scene = scene_entry.get("name", "")
        if not isinstance(scene, str):
            raise ShotError(f"{label} 'scene' has no valid 'name'.")
        frame_rate = entry.get("frame_rate", 0.0)
        if isinstance(frame_rate, bool) or not isinstance(frame_rate, (int, float)) or frame_rate < 0.0:
            raise ShotError(f"{label} has no valid 'frame_rate'.")
        shot = RecordingShot(
            folder=shot_folder,
            shot_index=_non_negative_int(entry, "shot_index", label),
            scene=scene,
            frame_count=_non_negative_int(entry, "frame_count", label) if "frame_count" in entry else 0,
            frame_rate=float(frame_rate),
            duration_us=_non_negative_int(entry, "duration_us", label) if "duration_us" in entry else 0,
        )
        if not shot_folder.is_dir():
            recording.warnings.append(f"The shot '{relative}' is skipped: its folder is missing from the recording.")
            continue
        if not (shot_folder / MANIFEST_NAME).is_file():
            raise ShotError(f"The shot folder '{relative}' holds no {MANIFEST_NAME}.")
        shots.append(shot)

    names = [shot.name for shot in shots]
    for name in names:
        if names.count(name) > 1:
            raise ShotError(f"{file_name} lists the shot folder '{name}' more than once.")
    recording.shots = sorted(shots, key=lambda shot: shot.shot_index)
    return recording


def nominal_frame_rate(shot: Shot) -> float:
    """The manifest's rate, or the one the frame times imply when it has none."""
    if shot.frame_rate > 0.0:
        return shot.frame_rate
    if len(shot.frames) >= 2:
        periods = sorted(b.time_us - a.time_us for a, b in zip(shot.frames, shot.frames[1:]))
        median = periods[len(periods) // 2]
        if median > 0:
            return 1.0e6 / median
    return 30.0


def first_frame_showing(time_us: int, plate_rate: float) -> int:
    """The first 1-based Blender frame on which a movie clip shows the plate frame presented at time_us.

    Blender does not round a plate frame's time to a frame. Frame n of a clip looks for the
    time (n - 1) / rate, with the clip's own rate, and shows the latest plate frame presented
    at or before it. A plate frame whose time sits a few microseconds past that mark is
    therefore first seen a frame later than rounding would put it.
    """
    position = max(0, int(time_us * plate_rate / 1.0e6) - 1)
    while math.floor(position * 1.0e6 / plate_rate + 0.5) < time_us:
        position += 1
    return position + 1


def frame_numbers(shot: Shot, plate_rate: float = 0.0) -> list:
    """The 1-based Blender frame on which the plate first shows each camera record's frame.

    A record's time is its frame's presentation time in the plate, so the frame comes from
    the time, never from the record's position. plate_rate is the rate Blender reads from
    the plate, and the shot's own rate stands in when the plate is not loaded.
    """
    rate = plate_rate if plate_rate > 0.0 else nominal_frame_rate(shot)
    return [first_frame_showing(frame.time_us, rate) for frame in shot.frames]


def records_by_frame(shot: Shot, plate_rate: float = 0.0) -> list:
    """The camera record in view on each Blender frame, from frame 1 to the last record's frame.

    Blender holds a plate frame until the next one is due, so a frame between two records
    belongs to the earlier record. Two records due on one frame leave the later one in view.
    """
    held = _hold_by_frame(frame_numbers(shot, plate_rate), shot.frames, first_frame=1)
    return [record for _, record in held]


def _hold_by_frame(numbers: list, records: list, first_frame: int) -> list:
    """(frame, record) for every frame from first_frame to the last record's, each holding the
    latest record due on or before it."""
    first = {}
    for number, record in zip(numbers, records):
        first[number] = record
    held = []
    current = records[0]
    for number in range(first_frame, max(first) + 1):
        current = first.get(number, current)
        held.append((number, current))
    return held


def plate_frames_by_frame(shot: Shot, plate_rate: float = 0.0) -> list:
    """The index of the plate frame in view on each Blender frame, from frame 1 to the last
    record's frame: the index of the camera record records_by_frame gives for it."""
    held = _hold_by_frame(frame_numbers(shot, plate_rate), list(range(len(shot.frames))), first_frame=1)
    return [index for _, index in held]


def held_lens_values(lens: ShotLens, plate_frames: list) -> list:
    """(focus_distance, aperture_diameter_mm) for each plate frame index given: those of the
    latest key on or before that frame, or the lens's own two values when it has no keys."""
    if not lens.keys:
        return [(lens.focus_distance, lens.aperture_diameter_mm)] * len(plate_frames)
    held = []
    for plate_frame in plate_frames:
        current = lens.keys[0]
        for key in lens.keys:
            if key[0] > plate_frame:
                break
            current = key
        held.append((current[1], current[2]))
    return held


def lens_by_frame(shot: Shot, plate_rate: float = 0.0) -> list:
    """The (focus_distance, aperture_diameter_mm) in view on each Blender frame, from frame 1
    to the last record's frame. A lens key's plate frame is the camera record of that index,
    so the lens changes on the frame the plate shows the change, and a frame on which the
    plate repeats holds the lens as the camera holds its pose."""
    return held_lens_values(shot.lens, plate_frames_by_frame(shot, plate_rate))


def track_records(track: list, plate_frames: list) -> list:
    """A track's matrix for each plate frame index given. A plate frame past the track's last
    record reads the last record."""
    last = len(track) - 1
    return [track[min(max(plate_frame, 0), last)] for plate_frame in plate_frames]


def track_by_frame(shot: Shot, track: list, plate_rate: float = 0.0) -> list:
    """A track's matrix in view on each Blender frame, from frame 1 to the last record's
    frame: the record of the plate frame the camera is keyed on for that frame."""
    return track_records(track, plate_frames_by_frame(shot, plate_rate))


def light_keys_by_frame(shot: Shot, light: ShotLight, plate_rate: float = 0.0):
    """A light's keys as (Blender frame, red, green, blue), in frame order, and how many of
    them name a plate frame the shot does not have.

    A key's plate frame is the camera record of that index, so the key goes to the frame the
    camera keys that record on, and the light changes on the frame the plate shows the change.
    A key past the last record goes to the last record's frame. Two keys due on one frame
    leave the later one.
    """
    numbers = frame_numbers(shot, plate_rate)
    past_the_end = 0
    by_frame = {}
    for index, red, green, blue in light.keys:
        if index >= len(numbers):
            past_the_end += 1
            index = len(numbers) - 1
        by_frame[numbers[index]] = (red, green, blue)
    return [(number, *by_frame[number]) for number in sorted(by_frame)], past_the_end


def avatar_records_by_frame(shot: Shot, avatar: ShotAvatar, plate_rate: float = 0.0) -> list:
    """(frame, record) for every Blender frame from the avatar's first record to its last.

    An avatar record carries the time of the camera record it was joined to, so it goes to
    the frame that camera record goes to, and a frame on which the plate repeats holds it as
    the camera holds its pose.
    """
    if not avatar.records:
        return []
    rate = plate_rate if plate_rate > 0.0 else nominal_frame_rate(shot)
    numbers = [first_frame_showing(record.time_us, rate) for record in avatar.records]
    return _hold_by_frame(numbers, avatar.records, first_frame=min(numbers))
