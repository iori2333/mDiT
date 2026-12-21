"""Index local SafeTensors files without loading their tensor payloads."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import prod
from os import fstat
from pathlib import Path
from typing import Literal, cast

type WeightDType = Literal["I8", "U8", "F8_E4M3", "F16", "BF16", "F32", "BOOL"]

_DTYPE_BYTES: dict[WeightDType, int] = {
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "BOOL": 1,
}
_MAX_HEADER_BYTES = 100_000_000


@dataclass(frozen=True, slots=True)
class TensorSpan:
    path: Path
    offset: int
    size: int
    shape: tuple[int, ...]
    dtype: WeightDType


def index_weights(path: Path) -> tuple[dict[str, TensorSpan], dict[str, str]]:
    """Read SafeTensors header and return (tensor_spans, metadata)."""
    with path.open("rb") as source:
        prefix = source.read(8)
        size = int.from_bytes(prefix, "little")
        file_size = fstat(source.fileno()).st_size
        if len(prefix) != 8 or not 0 < size <= min(_MAX_HEADER_BYTES, file_size - 8):
            raise ValueError(f"Invalid SafeTensors header size in {path}")
        header: object = json.loads(source.read(size))

    if not isinstance(header, dict):
        raise ValueError(f"Expected a SafeTensors header object in {path}")

    payload_start = 8 + size
    tensors: dict[str, TensorSpan] = {}
    metadata: dict[str, str] = {}
    for name, descriptor in cast(dict[str, object], header).items():
        if name == "__metadata__":
            if isinstance(descriptor, dict):
                metadata = {str(k): str(v) for k, v in descriptor.items()}
            continue

        match descriptor:
            case {
                "dtype": ("I8" | "U8" | "F8_E4M3" | "F16" | "BF16" | "F32" | "BOOL") as dtype,
                "shape": list() as shape,
                "data_offsets": [int() as start, int() as end],
            }:
                if any(type(d) is not int or d < 0 for d in shape):
                    raise ValueError(f"Invalid shape for {name} in {path}")
                dimensions = tuple(cast(list[int], shape))
            case _:
                raise ValueError(f"Unsupported tensor descriptor for {name} in {path}")

        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Invalid offsets for {name} in {path}")
        if end - start != prod(dimensions) * _DTYPE_BYTES[dtype]:
            raise ValueError(f"Invalid payload size for {name} in {path}")
        tensors[name] = TensorSpan(
            path, payload_start + start, end - start, dimensions, dtype
        )

    return tensors, metadata
