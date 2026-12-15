"""Reads and writes the header of a WAV file of the kinds an audio stem is: integer PCM of
16, 24 or 32 bits and 32 bit float, plain or WAVE_FORMAT_EXTENSIBLE, RIFF or RF64.

Pure Python with no bpy import. The samples themselves are read and written by the caller,
from data_offset on, frame after frame, little endian.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

FORMAT_PCM = 1
FORMAT_FLOAT = 3
FORMAT_EXTENSIBLE = 0xFFFE

# What follows the two bytes of the format in a WAVE_FORMAT_EXTENSIBLE sub format GUID
_SUBFORMAT_TAIL = bytes.fromhex("000000001000800000aa00389b71")
# The size a 32 bit size field holds when the real one is in the ds64 chunk
_SIZE_IN_DS64 = 0xFFFFFFFF


class WavError(Exception):
    """A file that is not a WAV of a kind read here, with a message fit to show the user."""


@dataclass
class WavLayout:
    sample_rate: int
    channel_count: int
    # 16, 24 or 32
    bits: int
    is_float: bool
    # The frames the data chunk holds
    frame_count: int = 0
    # Where the first frame starts in the file
    data_offset: int = 0
    # A WAVE_FORMAT_EXTENSIBLE header, with its speaker mask
    extensible: bool = False
    channel_mask: int = 0

    @property
    def frame_bytes(self) -> int:
        return self.channel_count * self.bits // 8


def _read_format(body: bytes, name: str) -> WavLayout:
    if len(body) < 16:
        raise WavError(f"{name} has a format chunk that is too short.")
    tag, channel_count, sample_rate, _, block_align, bits = struct.unpack_from("<HHIIHH", body)
    extensible = tag == FORMAT_EXTENSIBLE
    channel_mask = 0
    if extensible:
        if len(body) < 40:
            raise WavError(f"{name} has an extensible format chunk that is too short.")
        channel_mask, tag = struct.unpack_from("<IH", body, 20)
    is_float = tag == FORMAT_FLOAT
    if not (tag == FORMAT_PCM and bits in (16, 24, 32)) and not (is_float and bits == 32):
        raise WavError(f"{name} holds samples of format {tag} at {bits} bits, which is not read.")
    if channel_count < 1 or sample_rate < 1 or block_align != channel_count * bits // 8:
        raise WavError(f"{name} has a format chunk that does not add up.")
    return WavLayout(sample_rate, channel_count, bits, is_float, extensible=extensible, channel_mask=channel_mask)


def read_layout(path: Path) -> WavLayout:
    """The sample format of a WAV file and where its frames are. Raises WavError for a file
    that is not a WAV of a kind read here, and OSError for one that cannot be opened."""
    name = f"'{path.name}'"
    file_size = path.stat().st_size
    with open(path, "rb") as handle:
        riff = handle.read(12)
        if len(riff) < 12 or riff[:4] not in (b"RIFF", b"RF64") or riff[8:12] != b"WAVE":
            raise WavError(f"{name} is not a WAV file.")
        layout = None
        long_data_size = None
        while True:
            head = handle.read(8)
            if len(head) < 8:
                raise WavError(f"{name} has no format chunk before its data." if layout is None else f"{name} has no data chunk.")
            chunk, size = head[:4], struct.unpack("<I", head[4:])[0]
            if chunk == b"ds64":
                body = handle.read(size)
                if len(body) < 16:
                    raise WavError(f"{name} has a ds64 chunk that is too short.")
                long_data_size = struct.unpack_from("<Q", body, 8)[0]
            elif chunk == b"fmt ":
                layout = _read_format(handle.read(size), name)
            elif chunk == b"data":
                if layout is None:
                    raise WavError(f"{name} has no format chunk before its data.")
                if size == _SIZE_IN_DS64 and long_data_size is not None:
                    size = long_data_size
                layout.data_offset = handle.tell()
                # A header whose size was never filled in is read to the end of the file
                size = min(size, file_size - layout.data_offset)
                layout.frame_count = size // layout.frame_bytes
                return layout
            else:
                handle.seek(size, 1)
            # A chunk of an odd size is followed by a pad byte
            if size % 2:
                handle.seek(1, 1)


def header(layout: WavLayout, frame_count: int, rf64: bool | None = None) -> bytes:
    """The bytes that go before frame_count frames of the layout's sample format: its header
    with the data chunk's own. RF64 when the file passes what RIFF's sizes hold, or when asked.
    Data of an odd size takes a pad byte after it, which the caller writes."""
    tag = FORMAT_FLOAT if layout.is_float else FORMAT_PCM
    frame_bytes = layout.frame_bytes
    base = struct.pack("<HIIHH", layout.channel_count, layout.sample_rate, layout.sample_rate * frame_bytes, frame_bytes, layout.bits)
    if layout.extensible:
        fmt = struct.pack("<H", FORMAT_EXTENSIBLE) + base + struct.pack("<HHIH", 22, layout.bits, layout.channel_mask, tag) + _SUBFORMAT_TAIL
    elif layout.is_float:
        fmt = struct.pack("<H", tag) + base + struct.pack("<H", 0)
    else:
        fmt = struct.pack("<H", tag) + base
    data_size = frame_count * frame_bytes
    padded = data_size + data_size % 2
    # What the RIFF size counts: "WAVE", the format chunk and the data chunk
    riff_size = 4 + 8 + len(fmt) + 8 + padded
    if rf64 is None:
        rf64 = riff_size > _SIZE_IN_DS64
    if not rf64:
        return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", data_size)
    ds64 = struct.pack("<QQQI", riff_size + 36, data_size, frame_count, 0)
    return (
        b"RF64" + struct.pack("<I", _SIZE_IN_DS64) + b"WAVE"
        + b"ds64" + struct.pack("<I", len(ds64)) + ds64
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", _SIZE_IN_DS64)
    )
