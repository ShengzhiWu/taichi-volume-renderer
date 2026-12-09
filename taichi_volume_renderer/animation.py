"""Animate a sparse canvas using changes to its leaf bricks."""

from abc import ABC, abstractmethod
from itertools import product
from numbers import Integral
from pathlib import Path

import numpy as np

from ._sparse_store import Brick

class CanvasAnimation(ABC):
    """An animation with a fixed initial canvas and sequential frame access."""

    def __init__(self, canvas):
        self._initial = canvas._fork()

    @property
    def initial(self):
        return self._initial._fork()

    @property
    def mode(self):
        return self._initial.mode

    @abstractmethod
    def iter_frames(self):
        """Yield one canvas updated in order. Use each frame before advancing."""

    def __iter__(self):
        return self.iter_frames()

    def save_vxb(self, path, *, camera=None, fps=24., mode=None, max_materials=None):
        """Export the animation, optionally converting its storage mode."""
        from .vxb_scene import save_canvases

        save_canvases(path, self, camera=camera, fps=fps, mode=mode, max_materials=max_materials)

    def _expand(self, frames, roots=None):
        canvas = self._initial._fork(roots)
        if roots is None:
            yield canvas
        for changes in frames:
            canvas._roots = canvas._apply(canvas._roots, ((root, slot, row) for (root, slot), row
                                                         in canvas._upload(self._copy_changes(changes)).items()))
            yield canvas

    def _copy_changes(self, changes):
        copies = self._initial._store.copy(row for row in changes.values() if isinstance(row, Brick))
        return {key: copies[row] if isinstance(row, Brick) else row for key, row in changes.items()}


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


class _EditableAnimation(CanvasAnimation):
    def __init__(self, canvas):
        super().__init__(canvas)
        self._tail = canvas._copy_tree()
        self._editor = None

    def new_frame(self):
        """Commit the current frame and start an editable copy of the last frame."""
        self.finish_frame()
        return self._edit(self._tail, {})

    def append_frame(self, canvas):
        """Commit the current frame and start an editable copy of canvas."""
        canvas._require_active()
        if canvas.mode != self.mode:
            raise ValueError("The canvas storage mode must match the animation")
        if self.mode == "indexed":
            if canvas.material_table is not self._initial.material_table:
                raise ValueError("Indexed frames must share the same material table object")
        elif (tuple((field.name, field.type) for field in canvas.fields)
              != tuple((field.name, field.type) for field in self._initial.fields)):
            raise ValueError("Direct frames must have the same channel names, types and order")
        if (canvas._store is not self._initial._store or canvas.brick_sizes != self._initial.brick_sizes
                or canvas._import_layout is not None or self._initial._import_layout is not None):
            raise ValueError("Append requires canvases with the same drawing store and brick layout")
        roots = canvas._roots
        self.finish_frame()
        changes = self._copy_changes(_difference(self._tail, roots))
        return self._edit(canvas._apply(self._tail, ((root, slot, row) for (root, slot), row in changes.items())),
                          changes)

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
        self._frames.append(self._copy_changes(changes))

    def iter_frames(self):
        self.finish_frame()
        return self._expand(tuple(self._frames))

    def save_vxb(self, path, *, camera=None, fps=24., mode=None, max_materials=None):
        from .vxb_scene import canvas_vxb_writer

        if (self._initial._import_layout is not None or max_materials is not None
                or mode is not None and mode != self.mode):
            return super().save_vxb(path, camera=camera, fps=fps, mode=mode, max_materials=max_materials)
        self.finish_frame()
        with canvas_vxb_writer(path, self._initial, camera, fps) as write_changes:
            for changes in self._frames:
                write_changes(changes)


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
        from .vxb_scene import canvas_vxb_writer

        if self._writer is not None or self._saved:
            raise RuntimeError("This VXB stream has already been opened")
        context = canvas_vxb_writer(self._path, self._initial, self._camera, self._fps)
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
            self._tail = None if self._saved else self._initial._copy_tree()
            self._retire_editor()

    def _edit(self, roots, changes):
        if self._writer is None:
            raise RuntimeError("Edit the VXB stream inside its context")
        return super()._edit(roots, changes)

    def _store(self, changes):
        self._writer(self._editor if self._initial._import_layout is not None else changes)

    def iter_frames(self):
        from .vxb_scene import read_canvas_bricks

        if not self._saved:
            raise RuntimeError("Finish writing the VXB stream before reading frames")
        if self._initial._import_layout is not None:
            yield from type(self._initial).iter_vxb_frames(self._path)
            return
        def changes():
            previous = {}
            for roots in read_canvas_bricks(self._path, self._initial):
                yield _difference(previous, roots)
                previous = roots

        yield from self._expand(changes(), {})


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

    @classmethod
    def from_first_hits(cls, canvas, origin, first_frames, *, material, frame_count):
        """Compile a ZYX array of one-based first-hit frames at an XYZ origin."""
        animation = cls(canvas, ())
        animation._changes = _first_hit_changes(animation._initial, origin, first_frames, material, frame_count)
        return animation


def _first_hit_changes(canvas, origin, first_frames, material, frame_count):
    material = canvas._paint_value(material)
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
    specs, hits = [], []
    for z, y, x in product(*(range(0, size, 8) for size in arrival.shape)):
        block = arrival[z:z + 8, y:y + 8, x:x + 8].ravel()
        frames = [int(frame) for frame in np.unique(block) if frame <= frame_count]
        if frames:
            root, slot = canvas._leaf_slot(*(lower + (x // 8, y // 8, z // 8)))
            specs.extend((root, slot, (len(hits), frame)) for frame in frames)
            hits.append(np.minimum(block, frame_count + 1))
    rows = canvas._paint_rows(specs, np.atleast_1d(material), "hits", data=np.asarray(hits, np.int32),
                              keep_empty=material != canvas._air)
    for (root, slot, (_, frame)), row in zip(specs, rows):
        changes[frame - 1][root, slot] = row
    yield from changes
