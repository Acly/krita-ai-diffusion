"""Check ColorMatch's sample masks without running ComfyUI.

ExpandMask grows and feathers the canvas before any crop. One-pass inpaint and
region refinement resize that mask to the initial canvas. Two-pass inpaint
resizes the crop to the upscale pass. ColorMatch independently resizes this
mask to the reference and target. Both need at least one sample below 0.5.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from functools import lru_cache
from itertools import groupby
from typing import NamedTuple

from ..image import Bounds, Extent, Image
from .api import InpaintParams

_unmasked = re.compile(rb"[\x00-\x7f]+")


def _grow_mask(runs: Iterable[tuple[int, bytes]], extent: Extent, grow: int):
    # ExpandMask dilates *any* nonzero value by a square radius. Only the interiors
    # of zero runs survive. Pad with zeros to handle runs touching the canvas edge.
    width, height = extent
    full = b"\xff" * width
    pad = bytes(grow)
    result = [0] * height
    start = 0
    gap_pattern = re.compile(rb"\x00{%d,}" % (2 * grow + 1))
    for count, row in runs:
        first, last = max(0, start - grow), min(height, start + count + grow)
        overlap = min(last, start + grow)
        start += count
        expanded = bytearray(full)
        for gap in gap_pattern.finditer(pad + row + pad):
            length = gap.end() - gap.start() - 2 * grow
            expanded[gap.start() : gap.start() + length] = bytes(length)
        # Combine whole scanlines at once, including overlapping vertical runs.
        if value := int.from_bytes(expanded, "little"):
            if expanded == full:
                overlap = first
            for y in range(first, overlap):
                result[y] |= value
            result[overlap:last] = [value] * (last - overlap)
    for line, group in groupby(result):
        yield len(list(group)), line.to_bytes(width, "little")


def _feather_kernel(radius: int):
    # INPAINT_ExpandMask uses a box at size 3 and a mirrored linspace otherwise.
    if radius == 0:
        return [1.0]
    if radius == 1:
        return [1 / 3] * 3
    half = [(1 + i * (radius - 2) / (radius - 1)) / radius for i in range(radius)]
    kernel = half + [1.0] + half[::-1]
    total = sum(kernel)
    return [k / total for k in kernel]


class _MaskAxis(NamedTuple):
    size: int
    resized: int
    output: int
    offset: int
    limit: int
    kernel: list[float]

    def weights(self, index: int):
        size, resized, output, offset, limit, kernel = self
        # The workflow scales the crop to the denoise mask size. ColorMatch then
        # bilinearly resizes it to each image size (half-pixel centers).
        weights = {index: 1.0}
        for src, dst in ((resized, output), (size, resized)):
            if src == dst:
                continue
            scaled: dict[int, float] = {}
            for i, weight in weights.items():
                pos = min(max((i + 0.5) * src / dst - 0.5, 0), src - 1)
                left = int(pos)
                frac = pos - left
                scaled[left] = scaled.get(left, 0) + weight * (1 - frac)
                if frac:
                    scaled[left + 1] = scaled.get(left + 1, 0) + weight * frac
            weights = scaled

        # ExpandMask's linear kernel uses reflect padding before the crop.
        radius = len(kernel) // 2
        if not radius:
            return [(i + offset, w) for i, w in weights.items()]
        period = max(1, 2 * (limit - 1))
        result: dict[int, float] = {}
        for i, weight in weights.items():
            for j, k in enumerate(kernel, i + offset - radius):
                p = min(j % period, -j % period)
                result[p] = result.get(p, 0) + weight * k
        return list(result.items())

    def first_sample_end(self):
        return max(i for i, _ in self.weights(0)) + 1

    def candidates(self, spans: list[tuple[int, int]]):
        size, resized, output, offset, _, kernel = self
        radius = len(kernel) // 2
        # Only samples whose filter footprint overlaps a gap can fall below 0.5.
        previous = 0
        for start, stop in sorted(spans):
            start = max(0, start - offset - radius)
            stop = min(size, stop - offset + radius)
            for src, dst in ((size, resized), (resized, output)):
                if src != dst:
                    start = max(0, math.floor((start - 0.5) * dst / src + 0.5))
                    stop = min(dst, math.ceil((stop + 0.5) * dst / src - 0.5))
            yield from range(max(previous, start), stop)
            previous = max(previous, stop)


def mask_covers_reference(
    mask: Image,
    params: InpaintParams,
    reference: Extent,
    upscale: Extent | None = None,
    *,
    target: Extent | None = None,
):
    """Return True if either image has no usable pixels for ColorMatch."""
    canvas = Bounds.from_extent(mask.extent)
    bounds = params.target_bounds if upscale else canvas
    outputs = (reference, target) if target is not None and target != reference else (reference,)
    if bounds.is_zero or any(output.pixel_count == 0 for output in outputs):
        return True
    # WebP masks may be RGB. Convert once for all scans.
    mask = mask.to_grayscale()
    radius = params.feather // 2
    resized = upscale or reference
    direct = radius == 0 and bounds.extent == resized and outputs == (resized,)
    if direct and not params.grow:
        bounds = Bounds.restrict(bounds, canvas)
        if bounds.is_zero:
            return True
        first = mask.pixel(*bounds.offset)
        assert isinstance(first, int)
        if first < 128:
            return False
        solid = bytes([first]) * bounds.width
        return all(
            row == solid or _unmasked.search(row) is None for _, row in mask.mask_row_runs(bounds)
        )

    area = Bounds.restrict(Bounds.pad(bounds, radius, multiple=1), canvas)
    source = Bounds.restrict(Bounds.pad(area, params.grow, multiple=1), canvas)
    kernel = _feather_kernel(radius)
    x, y = area.x - source.x, area.y - source.y

    axes = [
        (
            _MaskAxis(
                bounds.width, resized.width, out.width, bounds.x - area.x, area.width, kernel
            ),
            _MaskAxis(
                bounds.height, resized.height, out.height, bounds.y - area.y, area.height, kernel
            ),
        )
        for out in outputs
    ]

    # A clear corner must cover the first sample's footprint in both images.
    w = max(horiz.first_sample_end() for horiz, _ in axes)
    h = max(vert.first_sample_end() for _, vert in axes)
    w = min(source.width, x + w + params.grow)
    h = min(source.height, y + h + params.grow)
    corner = Bounds(source.x, source.y, w, h)
    threshold = 1 if params.grow else 128
    if all(max(row) < threshold for _, row in mask.mask_row_runs(corner)):
        return False

    # Each solid row spans a strip of height 2*grow+1 after dilation. If the
    # strips cover the entire blur footprint, no other pixels can change it.
    grow = min(params.grow, (area.extent.shortest_side - 1) // 2)
    if grow > 0:
        inner = Bounds(area.x + grow, area.y, area.width - 2 * grow, area.height)
        if all(0 not in row for _, row in mask.mask_row_runs(inner, sample_radius=grow)):
            return True

    runs = mask.mask_row_runs(source)
    if params.grow:
        runs = _grow_mask(runs, source.extent, params.grow)
    rows: list[bytes] = []
    gaps: list[tuple[int, int]] = []
    for count, row in runs:
        row = row[x : x + area.width]
        length = max(0, min(count, y + area.height) - max(0, y))
        y -= count
        if length:
            if _unmasked.search(row):
                if direct:
                    return False
                gaps.append((len(rows), len(rows) + length))
            if not direct:
                rows.extend([row] * length)

    # All subsequent filters are weighted averages. Skip them if no sample
    # in their footprint is below ColorMatch's 0.5 threshold.
    if not gaps:
        return True

    return any(_covers_output(rows, gaps, h, v) for h, v in axes)


def _covers_output(
    rows: list[bytes], gaps: list[tuple[int, int]], horizontal: _MaskAxis, vertical: _MaskAxis
):
    x_weights = lru_cache(maxsize=512)(horizontal.weights)

    @lru_cache(maxsize=128)
    def row_gaps(row: bytes):
        return [m.span() for m in _unmasked.finditer(row)]

    @lru_cache(maxsize=128)
    def row_covered(lines: tuple[tuple[bytes, float], ...]):
        spans = [gap for row, _ in lines for gap in row_gaps(row)]
        for i in horizontal.candidates(spans):
            value = sum(w * sum(row[j] * k for j, k in x_weights(i)) for row, w in lines)
            if value < 127.5 - 1e-9:
                return False
        return True

    for i in vertical.candidates(gaps):
        combined: dict[bytes, float] = {}
        for j, w in vertical.weights(i):
            combined[rows[j]] = combined.get(rows[j], 0) + w
        if not row_covered(tuple(combined.items())):
            return False
    return True
