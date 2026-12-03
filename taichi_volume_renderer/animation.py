"""Animate an indexed sparse canvas using changes to its leaf bricks."""

from abc import ABC, abstractmethod
from itertools import product
from numbers import Integral
from pathlib import Path

import numpy as np

from .canvas import SparseCanvas
from .vxb import _vxb_writer, open_vxb_animation, save_vxb


class CanvasAnimation(ABC):
    """An animation with a fixed initial canvas and sequential frame access."""

    def __init__(self, canvas):
        self._initial = canvas._fork()

    @property
    def initial(self):
        return self._initial._fork()

    @abstractmethod
    def iter_frames(self):
        """Yield independent canvases in order, starting with the first frame."""

    def __iter__(self):
        return self.iter_frames()

    def _expand(self, frames):
        roots = self._initial._roots
        yield self.initial
        for changes in frames:
            roots = SparseCanvas._update(roots, ((root, slot, values)
                                                for (root, slot), values in changes.items()))
            yield self._initial._fork(roots)


def _difference(before, after):
    changes = {}
    for root in before.keys() | after.keys():
        old, new = before.get(root, {}), after.get(root, {})
        if old is new:
            continue
        for slot in old.keys() | new.keys():
            previous, current = old.get(slot), new.get(slot)
            if previous != current:
                changes[root, slot] = current
    return changes


def _write_changes(write_frame, changes):
    replacements = {}
    for (root, slot), values in changes.items():
        replacements.setdefault(root, {})[slot] = 0 if values is None else values
    write_frame(replacements, replacements=True)


class _EditableAnimation(CanvasAnimation):
    def __init__(self, canvas):
        super().__init__(canvas)
        self._tail = self._initial._roots
        self._editor = None

    def new_frame(self):
        """Commit the current frame and start an editable copy of the last frame."""
        self.finish_frame()
        return self._edit(self._tail, {})

    def append_frame(self, canvas):
        """Commit the current frame and start an editable copy of canvas."""
        canvas._require_active()
        if (canvas._fields, canvas._materials) != (self._initial._fields, self._initial._materials):
            raise ValueError("All frames must use the initial canvas's material table")
        roots = canvas._roots
        self.finish_frame()
        return self._edit(roots, _difference(self._tail, roots))

    def _edit(self, roots, changes):
        self._editor = self._initial._fork(roots)
        self._editor._changes = changes
        self._tail = None
        return self._editor

    def finish_frame(self):
        """Commit the current frame and retire its editable canvas."""
        editor = self._editor
        if editor is not None:
            self._store(editor._changes)
            self._tail = editor._roots
            self._retire_editor()

    def _retire_editor(self):
        if self._editor is not None:
            self._editor._roots = self._editor._changes = None
            self._editor = None

    @abstractmethod
    def _store(self, changes):
        """Store the touched leaves and their final values."""


class ComputedAnimation(_EditableAnimation):
    """Keep the initial canvas and committed changes in memory."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self._frames = []

    def _store(self, changes):
        self._frames.append(changes)

    def iter_frames(self):
        self.finish_frame()
        return self._expand(tuple(self._frames))

    def save_vxb(self, path, *, camera=None, fps=24.):
        self.finish_frame()
        with _vxb_writer(path, self._initial.to_vxb_scene(camera=camera), fps) as write_frame:
            for changes in self._frames:
                _write_changes(write_frame, changes)


class VxbStreamAnimation(_EditableAnimation):
    """Write each committed frame to a VXB file. Use as a context manager."""

    def __init__(self, canvas, path, *, camera=None, fps=24.):
        super().__init__(canvas)
        self._path = Path(path)
        self._camera = camera
        self._fps = fps
        self._writer = None
        self._saved = False

    def __enter__(self):
        if self._writer is not None or self._saved:
            raise RuntimeError("This VXB stream has already been opened")
        context = _vxb_writer(self._path, self._initial.to_vxb_scene(camera=self._camera), self._fps)
        self._writer = context.__enter__()
        self._context = context
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                try:
                    self.finish_frame()
                except BaseException as error:
                    self._context.__exit__(type(error), error, error.__traceback__)
                    raise
            self._context.__exit__(exc_type, exc, traceback)
            self._saved = exc_type is None
        finally:
            self._writer = None
            self._tail = self._initial._roots
            self._retire_editor()

    def _edit(self, roots, changes):
        if self._writer is None:
            raise RuntimeError("Edit the VXB stream inside its context")
        return super()._edit(roots, changes)

    def _store(self, changes):
        _write_changes(self._writer, changes)

    def iter_frames(self):
        if not self._saved:
            raise RuntimeError("Finish writing the VXB stream before reading frames")
        with open_vxb_animation(self._path) as animation:
            for scene in animation.frames:
                yield self._initial._fork(scene.bricks)


class IteratorAnimation(CanvasAnimation):
    """Produce changes on demand from an iterable supplied by the caller.

    Each item maps (root XYZ, leaf slot) to a replacement brick, or None
    to erase it. An iterator source permits a single pass over the changes.
    """

    def __init__(self, canvas, changes):
        super().__init__(canvas)
        self._changes = changes

    def iter_frames(self):
        return self._expand(self._changes)

    def save_vxb(self, path, *, camera=None, fps=24.):
        frames = self.iter_frames()
        initial = next(frames).to_vxb_scene(camera=camera)
        save_vxb(path, initial, frames=(frame._roots for frame in frames), fps=fps)

    @classmethod
    def from_first_hits(cls, canvas, origin, first_frames, *, material, frame_count):
        """Compile a ZYX array of one-based first-hit frames at an XYZ origin."""
        base = canvas._fork()
        return cls(base, _first_hit_changes(base, origin, first_frames, material, frame_count))


def _first_hit_changes(canvas, origin, first_frames, material, frame_count):
    canvas._check_material(material)
    if not isinstance(frame_count, Integral) or frame_count < 1:
        raise ValueError("Expected a positive integer frame count")
    frame_count = int(frame_count)
    arrival, origin = np.asarray(first_frames), np.asarray(origin)
    if (arrival.ndim != 3 or arrival.dtype.kind not in "iu" or np.any(arrival < 1)
            or origin.shape != (3,) or origin.dtype.kind not in "iu"):
        raise ValueError("Expected a ZYX frame array and an integer XYZ origin")
    before = origin[::-1] % 8
    after = -(before + arrival.shape) % 8
    if before.any() or after.any():
        dtype = np.promote_types(arrival.dtype, np.min_scalar_type(frame_count + 1))
        arrival = np.pad(arrival.astype(dtype, copy=False), tuple(zip(before, after)),
                         constant_values=frame_count + 1)
    lower = origin // 8
    changes = [{} for _ in range(frame_count)]
    for z, y, x in product(*(range(0, size, 8) for size in arrival.shape)):
        block = arrival[z:z + 8, y:y + 8, x:x + 8].ravel()
        root, slot = canvas._leaf_slot(*(lower + (x // 8, y // 8, z // 8)))
        previous = canvas._roots.get(root, {}).get(slot)
        base = canvas._leaf_values(root, slot).ravel() if previous is not None else 0
        for frame in np.unique(block):
            if frame <= frame_count:
                values = canvas._encode(np.where(block <= frame, material, base))
                changes[frame - 1][root, slot] = values
    yield from changes
