"""Reads a Mikan shot folder (format "mikan-shot", version 1).

Pure Python with no bpy import, so it runs under plain pytest.
Everything returned is in Mikan's world space: right handed, +Y up, -Z forward, meters.
Matrices are 4x4 nested lists in row-major order, as they are stored on disk.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

SHOT_FORMAT = "mikan-shot"
SHOT_VERSION = 1
POSE_TRACK_FORMAT = "mikan-pose-track"
LIGHTING_FORMAT = "mikan-shot-lighting"
MANIFEST_NAME = "shot.json"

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


def _member_path(folder: Path, relative: str, file_name: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ShotError(f"{file_name} names an empty member.")
    candidate = (folder / relative).resolve()
    # A member has to stay inside the shot folder
    if folder.resolve() not in candidate.parents:
        raise ShotError(f"{file_name} names '{relative}', which is outside the shot folder.")
    if not candidate.is_file():
        raise ShotError(f"'{relative}' is missing from the shot folder.")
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
        plate_path=_member_path(folder, _require(manifest, "plate", MANIFEST_NAME), MANIFEST_NAME),
    )

    camera_path = _member_path(folder, _require(manifest, "camera", MANIFEST_NAME), MANIFEST_NAME)
    shot.frames = load_camera_track(camera_path)

    for index, entry in enumerate(manifest.get("meshes", [])):
        if not isinstance(entry, dict):
            raise ShotError(f"{MANIFEST_NAME} mesh {index} is malformed.")
        mesh_path = _member_path(folder, entry.get("file", ""), MANIFEST_NAME)
        shot.meshes.append(
            ShotMesh(
                name=str(entry.get("name") or mesh_path.stem),
                path=mesh_path,
                local_to_world=matrix_from_row_major(_require(entry, "transform", MANIFEST_NAME)),
                client_holdout=bool(entry.get("client_holdout", True)),
            )
        )

    if "lighting" in manifest:
        lighting_path = _member_path(folder, manifest["lighting"], MANIFEST_NAME)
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
            path=_member_path(folder, environment.get("file", ""), MANIFEST_NAME),
            width=int(environment.get("width", 0)),
            height=int(environment.get("height", 0)),
        )

    return shot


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
    first = {}
    for number, frame in zip(frame_numbers(shot, plate_rate), shot.frames):
        first[number] = frame
    records = []
    current = shot.frames[0]
    for number in range(1, max(first) + 1):
        current = first.get(number, current)
        records.append(current)
    return records
