"""GPU-accelerated SafeTensors exporter producing ComfyUI-compatible NVFP4 weights."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import tempfile
import time
from typing import BinaryIO

from tqdm import tqdm

from . import _native
from .weights import TensorSpan, WeightDType, index_weights

_COPY_CHUNK = 16 * 1024 * 1024
_COMFY_NVFP4_QUANT_JSON = json.dumps({"format": "nvfp4"}).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ExportStats:
    output: Path
    source_bytes: int
    output_bytes: int
    quantized_layers: int
    copied_tensors: int
    min_snr_db: float
    mean_snr_db: float
    max_rel_l2_err: float
    wall_seconds: float


def _read_span(fp: BinaryIO, span: TensorSpan) -> bytes:
    fp.seek(span.offset)
    data = fp.read(span.size)
    if len(data) != span.size:
        raise IOError(f"Short read from {span.path} at offset {span.offset}")
    return data


def _is_quantizable_linear(
    name: str,
    span: TensorSpan,
    all_spans: dict[str, TensorSpan],
    skip_prefixes: tuple[str, ...],
) -> bool:
    if not name.endswith(".weight"):
        return False
    if len(span.shape) != 2:
        return False
    if any(name.startswith(p) for p in skip_prefixes):
        return False
    if "embed_tokens" in name or "lm_head" in name:
        return False
    rows, cols = span.shape
    if (rows % 16) != 0 or (cols % 16) != 0:
        return False
    if span.dtype == "F8_E4M3":
        scale_key = name[:-7] + ".weight_scale"
        return scale_key in all_spans
    return span.dtype == "BF16"


def export_comfy_nvfp4(
    src_path: Path,
    dst_path: Path,
    *,
    device_id: int = 0,
    skip_prefixes: tuple[str, ...] = ("model.visual.",),
    keep_skipped: bool = False,
) -> ExportStats:
    """Convert a BF16 or FP8 ComfyUI SafeTensors file to ComfyUI NVFP4 format."""
    t0 = time.perf_counter()
    spans, src_meta = index_weights(src_path)
    src_bytes = src_path.stat().st_size

    # Identify which tensors get converted vs copied vs dropped.
    quant_weights: list[str] = []
    consumed_keys: set[str] = set()
    for name, span in sorted(spans.items()):
        if _is_quantizable_linear(name, span, spans, skip_prefixes):
            quant_weights.append(name)
            prefix = name[:-7]
            consumed_keys.add(name)
            for suffix in (".weight_scale", ".weight_scale_2", ".comfy_quant", ".input_scale"):
                if (prefix + suffix) in spans:
                    consumed_keys.add(prefix + suffix)

    copied_keys: list[str] = []
    for name in sorted(spans.keys()):
        if name in consumed_keys:
            continue
        if not keep_skipped and any(name.startswith(p) for p in skip_prefixes):
            continue
        copied_keys.append(name)

    # Plan output tensors (materialize quantized payloads streamingly into temp file).
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    header_entries: dict[str, dict[str, object]] = {}
    out_meta = dict(src_meta)
    out_meta["mdit_format"] = "comfy_nvfp4"
    header_entries["__metadata__"] = out_meta

    snr_list: list[float] = []
    max_rel_l2 = 0.0

    # First pass: compute quantized payloads & write raw data into a temp payload file
    # so we know exact offsets before writing the final SafeTensors header.
    fd_pay, tmp_pay_str = tempfile.mkstemp(dir=dst_path.parent, prefix=".mdit_pay_")
    tmp_pay = Path(tmp_pay_str)
    cursor = 0
    try:
        with os.fdopen(fd_pay, "wb") as pay_out, src_path.open("rb") as src_fp:
            for name in tqdm(quant_weights, desc="Quantizing NVFP4", unit="layer"):
                span = spans[name]
                rows, cols = span.shape
                prefix = name[:-7]
                raw_w = _read_span(src_fp, span)
                if span.dtype == "F8_E4M3":
                    sc_span = spans[prefix + ".weight_scale"]
                    sc_raw = _read_span(src_fp, sc_span)
                    if sc_span.dtype != "F32" or sc_span.size != 4:
                        raise ValueError(f"Expected scalar F32 scale for {name}")
                    (w_scale,) = struct.unpack("<f", sc_raw)
                    res = _native.quantize_fp8_to_nvfp4(
                        device_id=device_id,
                        fp8_bytes=raw_w,
                        weight_scale=w_scale,
                        rows=rows,
                        cols=cols,
                        comfy_blocked_scales=True,
                    )
                else:
                    res = _native.quantize_bf16_to_nvfp4(
                        device_id=device_id,
                        bf16_bytes=raw_w,
                        rows=rows,
                        cols=cols,
                        comfy_blocked_scales=True,
                    )

                snr_list.append(float(res["snr_db"]))
                max_rel_l2 = max(max_rel_l2, float(res["rel_l2_err"]))

                packed: bytes = res["packed"]
                scales: bytes = res["scales_e4m3"]
                s2_bytes = struct.pack("<f", float(res["scale_2"]))
                padded_rows = ((rows + 127) // 128) * 128
                padded_cols = (((cols // 16) + 3) // 4) * 4

                entries: list[tuple[str, str, list[int], bytes]] = [
                    (name, "U8", [rows, cols // 2], packed),
                    (
                        prefix + ".weight_scale",
                        "F8_E4M3",
                        [padded_rows, padded_cols],
                        scales,
                    ),
                    (prefix + ".weight_scale_2", "F32", [], s2_bytes),
                    (
                        prefix + ".comfy_quant",
                        "U8",
                        [len(_COMFY_NVFP4_QUANT_JSON)],
                        _COMFY_NVFP4_QUANT_JSON,
                    ),
                ]
                for tname, tdtypes, tshape, tbytes in entries:
                    pay_out.write(tbytes)
                    header_entries[tname] = {
                        "dtype": tdtypes,
                        "shape": tshape,
                        "data_offsets": [cursor, cursor + len(tbytes)],
                    }
                    cursor += len(tbytes)

            for name in copied_keys:
                span = spans[name]
                src_fp.seek(span.offset)
                remaining = span.size
                while remaining > 0:
                    chunk = src_fp.read(min(_COPY_CHUNK, remaining))
                    if not chunk:
                        raise IOError(f"Unexpected EOF reading {name}")
                    pay_out.write(chunk)
                    remaining -= len(chunk)
                header_entries[name] = {
                    "dtype": span.dtype,
                    "shape": list(span.shape),
                    "data_offsets": [cursor, cursor + span.size],
                }
                cursor += span.size

        header_bytes = json.dumps(header_entries, separators=(",", ":")).encode("utf-8")
        # Pad header to 8-byte alignment with trailing spaces (standard SafeTensors).
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad

        fd_final, tmp_final_str = tempfile.mkstemp(dir=dst_path.parent, prefix=".mdit_out_")
        tmp_final = Path(tmp_final_str)
        try:
            with os.fdopen(fd_final, "wb") as out_fp, tmp_pay.open("rb") as pay_in:
                out_fp.write(struct.pack("<Q", len(header_bytes)))
                out_fp.write(header_bytes)
                while True:
                    chunk = pay_in.read(_COPY_CHUNK)
                    if not chunk:
                        break
                    out_fp.write(chunk)
            os.replace(tmp_final, dst_path)
        except BaseException:
            tmp_final.unlink(missing_ok=True)
            raise
    finally:
        tmp_pay.unlink(missing_ok=True)

    wall = time.perf_counter() - t0
    return ExportStats(
        output=dst_path,
        source_bytes=src_bytes,
        output_bytes=dst_path.stat().st_size,
        quantized_layers=len(quant_weights),
        copied_tensors=len(copied_keys),
        min_snr_db=min(snr_list) if snr_list else 0.0,
        mean_snr_db=(sum(snr_list) / len(snr_list)) if snr_list else 0.0,
        max_rel_l2_err=max_rel_l2,
        wall_seconds=wall,
    )
