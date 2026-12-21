"""Qwen3-VL / Qwen2 ByteLevel BPE tokenizer matching ComfyUI Krea2Tokenizer."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

KREA2_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

IM_START_ID = 151644
USER_TOKEN_ID = 872
NEWLINE_TOKEN_ID = 198

def _unicode_class_range(prefixes: tuple[str, ...]) -> str:
    """Build a compact regex character-class body for Unicode general categories."""
    ranges: list[str] = []
    start = -1
    prev = -1
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat and cat[0] in prefixes:
            if start < 0:
                start = prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append(f"{re.escape(chr(start))}-{re.escape(chr(prev))}" if prev > start else re.escape(chr(start)))
                start = prev = cp
    if start >= 0:
        ranges.append(f"{re.escape(chr(start))}-{re.escape(chr(prev))}" if prev > start else re.escape(chr(start)))
    return "".join(ranges)


def _compile_qwen2_split_re() -> re.Pattern[str]:
    letters = _unicode_class_range(("L",))
    numbers = _unicode_class_range(("N",))
    ln = letters + numbers
    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        rf"[^\r\n{ln}]?[{letters}]+|"
        rf"[{numbers}]|"
        rf" ?[^\s{ln}]+[\r\n]*|"
        r"\s*[\r\n]+|"
        r"\s+(?!\S)|"
        r"\s+"
    )
    return re.compile(pattern)


_QWEN2_SPLIT_RE: re.Pattern[str] | None = None


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def default_qwen_tokenizer_dir() -> Path:
    return Path(__file__).resolve().parent / "assets" / "qwen_tokenizer"


class Krea2Tokenizer:
    """Zero-PyTorch Qwen2/Qwen3 ByteLevel BPE tokenizer matching ComfyUI."""

    def __init__(self, assets_dir: Path | None = None) -> None:
        d = assets_dir or default_qwen_tokenizer_dir()
        with (d / "vocab.json").open("r", encoding="utf-8") as f:
            self._encoder: dict[str, int] = json.load(f)

        self._bpe_ranks: dict[tuple[str, str], int] = {}
        with (d / "merges.txt").open("r", encoding="utf-8") as f:
            rank = 0
            for line in f:
                line = line.rstrip("\r\n")
                if not line or line.startswith("#version:"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    self._bpe_ranks[(parts[0], parts[1])] = rank
                    rank += 1

        with (d / "tokenizer_config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        self._special: dict[str, int] = {}
        for tid_str, info in cfg.get("added_tokens_decoder", {}).items():
            self._special[info["content"]] = int(tid_str)

        # Match longest special tokens first.
        special_sorted = sorted(self._special.keys(), key=len, reverse=True)
        self._special_re = re.compile(
            "(" + "|".join(re.escape(t) for t in special_sorted) + ")"
        )
        global _QWEN2_SPLIT_RE
        if _QWEN2_SPLIT_RE is None:
            _QWEN2_SPLIT_RE = _compile_qwen2_split_re()
        self._split_re = _QWEN2_SPLIT_RE
        self._byte_encoder = _bytes_to_unicode()
        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            res = list(word)
            self._bpe_cache[token] = res
            return res

        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 1 << 60
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self._bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break

        res = list(word)
        self._bpe_cache[token] = res
        return res

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            sp = self._special.get(chunk)
            if sp is not None:
                ids.append(sp)
                continue
            for piece in self._split_re.findall(chunk):
                encoded = "".join(self._byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded):
                    ids.append(self._encoder[bpe_tok])
        return ids

    def encode_krea2(self, prompt: str) -> tuple[list[int], int]:
        """Return (token_ids, strip_prefix) matching ComfyUI Krea2TEModel."""
        formatted = KREA2_TEMPLATE.format(prompt)
        ids = self.encode(formatted)

        count_im_start = 0
        template_end = 0
        for i, tid in enumerate(ids):
            if tid == IM_START_ID and count_im_start < 2:
                template_end = i
                count_im_start += 1
        if len(ids) > template_end + 3:
            if ids[template_end + 1] == USER_TOKEN_ID and ids[template_end + 2] == NEWLINE_TOKEN_ID:
                template_end += 3

        return ids, template_end
