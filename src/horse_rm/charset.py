"""Charset definitions and PLM vocabulary derivation.

Default is the 36-symbol alphanumeric set (digits + A-Z). LP2025's Taiwanese dash
plates extend it with a hyphen (37 symbols) - the only per-dataset vocabulary
change. A ``Charset`` bundles the char<->index maps and the derived PLM special
tokens so one value flows through the datasets, decoder, and decoding helpers.

PLM vocabulary for N chars: EOS=0, chars 1..N, BOS=N+1, PAD=N+2; embedding size
N+3; recognition head outputs N+1 classes (EOS + chars; BOS/PAD are never emitted).
"""

ALPHANUMERIC_36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Charset:
    def __init__(self, chars, max_len=7):
        self.chars = chars
        self.max_len = max_len
        self.char2idx = {c: i + 1 for i, c in enumerate(chars)}   # 1..N
        self.idx2char = {i + 1: c for i, c in enumerate(chars)}
        self.idx2char[0] = ""
        self.num_chars = len(chars)
        self.eos_id = 0
        self.bos_id = self.num_chars + 1
        self.pad_id = self.num_chars + 2
        self.num_embed = self.num_chars + 3
        self.head_out = self.num_chars + 1

    def encode(self, plate):
        return [self.char2idx.get(c, 0) for c in plate.upper() if c in self.char2idx]


def build_charset(extra="", max_len=7):
    """36-symbol alphanumeric set, optionally extended (e.g. ``extra='-'`` -> 37)."""
    return Charset(ALPHANUMERIC_36 + extra, max_len=max_len)


CHARSET_36 = Charset(ALPHANUMERIC_36, max_len=7)
CHARSET_37_DASH = Charset(ALPHANUMERIC_36 + "-", max_len=8)
