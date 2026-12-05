"""Import file data into the GPU store used by sparse editing and rendering."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._ground import _thicken_ground
from ._sparse_store import Brick, BrickStore
from .materials import MaterialField, MaterialTable


RHO = (MaterialField("density", "f32"),)
RGBA = tuple(MaterialField(name, "f32") for name in ("r", "g", "b")) + RHO


@lru_cache(maxsize=4)
def cxw_table(density):
    from .cxw import packed_color_materials

    return MaterialTable(RGBA, packed_color_materials(density).tolist())


def load_canvas(cls, path, frame, grid_name, density, thicken_ground):
    suffix = Path(path).suffix.lower()
    if frame != 0 and suffix != ".vxb":
        raise ValueError("Frame selection requires a VXB file")
    if grid_name is not None and suffix != ".vdb":
        raise ValueError("grid_name applies only to VDB files")
    if suffix == ".vxb":
        from .vxb_scene import load_vxb_volume

        data, fields, rows, camera = load_vxb_volume(path, density, frame=frame, editable=True)
        return _from_vxb_data(cls, data, fields, rows, camera, thicken_ground)
    if suffix == ".cxw":
        from .cxw import load_cxw

        return _from_blocks(cls, _thicken_ground(load_cxw(path), thicken_ground), RGBA, cxw_table(density))
    if suffix == ".vdb":
        from .vdb import load_vdb

        return _from_blocks(cls, _thicken_ground(load_vdb(path, grid_name=grid_name), thicken_ground), RHO)
    raise ValueError("Expected a .cxw, .vdb, or .vxb file")


def import_vxb(cls, scene, density, thicken_ground, store=None):
    from .vxb_scene import build_vxb_frame

    data, fields, rows, camera = build_vxb_frame(scene, density, editable=True)
    return _from_vxb_data(cls, data, fields, rows, camera, thicken_ground, store)


def _from_vxb_data(cls, data, fields, rows, camera, ground, store=None):
    table = MaterialTable(fields, rows) if rows is not None else None
    channel = None if table is not None else next((i for i, f in enumerate(fields) if f.name == "density"), -1)
    return _from_blocks(cls, _thicken_ground(data, ground, channel=channel), fields, table, camera, store)


def _from_blocks(cls, data, fields, table=None, camera=None, store=None):
    blocks = data.blocks
    packed = table is not None
    count = len(blocks)
    active_refraction = None
    valid_optical_values = True
    if packed:
        ior = next((i for i, field in enumerate(fields) if field.name == "ior"), None)
        if ior is not None:
            refractive = np.asarray([material[ior] != 1. for material in table.rows], dtype=bool)
            refractive[0] = False
            active_refraction = bool(refractive.any() and any(refractive[blocks[i:i + 8192]].any()
                                                              for i in range(0, count, 8192)))
    else:
        optical_fields = ("density",) if blocks.ndim == 2 else ("r", "g", "b", "density")
        values = blocks.reshape(count, 512, len(fields))
        for i, field in enumerate(fields):
            if field.name in optical_fields and field.type == "f32":
                channel = values[..., i].view(np.float32)
                valid_optical_values &= bool(np.isfinite(channel).all() and (channel >= 0.).all())
    store_values = np.ascontiguousarray(blocks).view(np.uint32) if packed else blocks.reshape(count, 512, len(fields))
    handles = None
    if store is None:
        store = BrickStore.from_host(store_values, packed=packed)
    else:
        handles = store.reserve(count)
        store.transfer(handles, store_values)
    uniform_values = {}
    for _, _, _, _, row in data.uniform_bricks:
        value = blocks[row, 0]
        if packed:
            uniform_values[row] = int(value)
        elif blocks.dtype == np.float32:
            uniform_values[row] = tuple(value.tolist())
        else:
            types = {"f32": np.float32, "i32": np.int32, "bool": np.uint32}
            uniform_values[row] = tuple(bool(v) if f.type == "bool" else v.view(types[f.type]).item()
                                        for v, f in zip(value, fields))

    if data.hierarchy is None:
        uniform = np.empty(count, dtype=bool)
        for start in range(0, count, 8192):
            batch = blocks[start:start + 8192]
            uniform[start:start + len(batch)] = np.all(batch == batch[:, :1], axis=tuple(range(1, batch.ndim)))
        data = replace(data, uniform_mixed=uniform)
    data = replace(data, blocks=None, voxel_rows=count, active_refraction=active_refraction,
                   valid_optical_values=valid_optical_values)

    @lru_cache(maxsize=None)
    def row_ref(row):
        brick = Brick(store, row) if handles is None else handles[row]
        brick.uniform = uniform_values.get(row)
        return brick

    if data.hierarchy is not None:
        nodes = data.hierarchy.nodes

        def tree(i):
            _, start, length = nodes[i]
            if start < 0:
                return row_ref(int(~start))
            return {int(nodes[j, 0]): tree(j) for j in range(start, start + length)}

    layers = []
    for entity in data.entities:
        layer = cls(mode="direct", fields=fields) if table is None else cls(mode="indexed", material_table=table)
        layer._sizes = data.hierarchy.sizes if data.hierarchy is not None else (128, 8)
        layer._store = store
        layer._transform = entity.position, entity.rotation
        layer._camera, layer._pose = camera, data.player_pose
        start, end = entity.first_sector, entity.end_sector
        @lru_cache(maxsize=1)
        def roots(start=start, end=end):
            if data.hierarchy is None:
                return {tuple(data.sectors[i]): {int(slot): row_ref(int(codes[slot]))
                                                 for slot in np.flatnonzero(codes >= 0)}
                        for i, codes in enumerate(data.brick_ids[start:end], start)}
            return {tuple(data.sectors[i]): tree(i) for i in range(start, end)}

        layer._roots = roots
        layers.append(layer)
    canvas = layers[0]
    canvas._layers = tuple(layers[1:])
    canvas._import_layout = tuple(layer._root_data for layer in layers), data if handles is None else None
    return canvas


def iter_vxb_canvases(cls, path, start, stop, density, ground):
    from itertools import islice

    from .vxb import open_vxb_animation

    with open_vxb_animation(path) as animation:
        end = animation.frame_count if stop is None else stop
        if not 0 <= start < end <= animation.frame_count:
            raise ValueError("Invalid VXB animation frame range")
        store = None
        for scene in islice(animation.frames, start, end):
            if store is None:
                packed = scene.materials is not None
                dtype = np.uint32 if packed or any(f.type != "f32" for f in scene.fields) else np.float32
                store = BrickStore(1 if packed else len(scene.fields), dtype, packed, 512)
            yield import_vxb(cls, scene, density, ground, store)
