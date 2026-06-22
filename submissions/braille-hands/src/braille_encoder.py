"""Grade-1 Braille encoding/decoding.

Cell dot numbering (standard Braille):

    1 4
    2 5
    3 6

A cell is represented as a frozenset of raised dot numbers (1..6).
We expose:
  - char -> dots        (encode, for building reading tiles + write targets)
  - dots -> char        (decode, for the tactile reader)
  - dot -> (col, row)   geometry within a cell (for scene + decoder geometry)

Pure data + functions. No MuJoCo dependency, so unit-testable in isolation.
"""

from __future__ import annotations

# Standard Grade-1 (uncontracted) Braille for a-z, space, and digits via
# number sign are out of scope; letters + space cover the demo cleanly.
_LETTER_DOTS: dict[str, frozenset[int]] = {
    "a": frozenset({1}),
    "b": frozenset({1, 2}),
    "c": frozenset({1, 4}),
    "d": frozenset({1, 4, 5}),
    "e": frozenset({1, 5}),
    "f": frozenset({1, 2, 4}),
    "g": frozenset({1, 2, 4, 5}),
    "h": frozenset({1, 2, 5}),
    "i": frozenset({2, 4}),
    "j": frozenset({2, 4, 5}),
    "k": frozenset({1, 3}),
    "l": frozenset({1, 2, 3}),
    "m": frozenset({1, 3, 4}),
    "n": frozenset({1, 3, 4, 5}),
    "o": frozenset({1, 3, 5}),
    "p": frozenset({1, 2, 3, 4}),
    "q": frozenset({1, 2, 3, 4, 5}),
    "r": frozenset({1, 2, 3, 5}),
    "s": frozenset({2, 3, 4}),
    "t": frozenset({2, 3, 4, 5}),
    "u": frozenset({1, 3, 6}),
    "v": frozenset({1, 2, 3, 6}),
    "w": frozenset({2, 4, 5, 6}),
    "x": frozenset({1, 3, 4, 6}),
    "y": frozenset({1, 3, 4, 5, 6}),
    "z": frozenset({1, 3, 5, 6}),
    " ": frozenset(),  # empty cell
}

_DOTS_TO_LETTER: dict[frozenset[int], str] = {v: k for k, v in _LETTER_DOTS.items()}

# Geometry of dots within a 2x3 cell, as (col, row) where
# col in {0,1} (left/right), row in {0,1,2} (top..bottom).
_DOT_GRID: dict[int, tuple[int, int]] = {
    1: (0, 0), 4: (1, 0),
    2: (0, 1), 5: (1, 1),
    3: (0, 2), 6: (1, 2),
}


def char_to_dots(ch: str) -> frozenset[int]:
    """Map a single character to its set of raised dot numbers."""
    ch = ch.lower()
    if ch not in _LETTER_DOTS:
        raise ValueError(f"unsupported Braille character: {ch!r}")
    return _LETTER_DOTS[ch]


def dots_to_char(dots: frozenset[int] | set[int]) -> str:
    """Map a set of raised dots back to a character. '?' if unknown."""
    return _DOTS_TO_LETTER.get(frozenset(dots), "?")


def text_to_cells(text: str) -> list[frozenset[int]]:
    """Encode a string into a list of Braille cells (dot sets)."""
    return [char_to_dots(c) for c in text]


def cells_to_text(cells: list[frozenset[int]]) -> str:
    """Decode a list of cells back to a string."""
    return "".join(dots_to_char(c) for c in cells)


def dot_offset(dot: int, dot_pitch: float) -> tuple[float, float]:
    """In-cell (x, y) offset of a dot center, in metres.

    x increases left->right (col), y increases top->bottom mapped to -y so the
    cell reads naturally when viewed from +z. dot_pitch is centre-to-centre
    spacing between adjacent dots.
    """
    col, row = _DOT_GRID[dot]
    x = col * dot_pitch
    y = -row * dot_pitch
    return x, y


def supported_chars() -> str:
    return "".join(sorted(c for c in _LETTER_DOTS if c != " ")) + " "


if __name__ == "__main__":
    # Round-trip self-test.
    sample = "hello world"
    cells = text_to_cells(sample)
    back = cells_to_text(cells)
    assert back == sample, f"round-trip failed: {back!r} != {sample!r}"
    # Every supported letter must round-trip uniquely.
    for c in supported_chars():
        assert dots_to_char(char_to_dots(c)) == c, f"ambiguous: {c!r}"
    print(f"OK round-trip: {sample!r} -> {[sorted(c) for c in cells]} -> {back!r}")
    print(f"supported: {supported_chars()!r}")
