# VXB sparse voxel scenes

VXB (`.vxb`) is the sparse voxel scene format developed for taichi-volume-renderer. A VXB file contains a static Z-up world grid or an animation on that grid, with a shared material schema, brick hierarchy, and optional initial camera pose. The library provides a [Python codec](../taichi_volume_renderer/vxb.py), and the [VXB v2 specification](vxb-v2.md) describes the byte-level layout.

## Material storage

Each file declares its material fields by name and type. Fields can be 32-bit floats, signed 32-bit integers, or booleans. A typical volume uses linear `r`, `g`, `b`, and `density`. The codec preserves custom fields with supported types, and each renderer can use the fields it understands.

| Mode | What a voxel stores | When to use it |
| --- | --- | --- |
| Indexed | A bit-packed index into the material table in the same file. Index 0 is air. | Many voxels share a limited set of materials. A table with 300 entries needs 9 bits per index. |
| Direct | One row of field values in the declared order. An all-zero row is air. | Values vary continuously and relatively few voxels share a material. |

The file header selects the mode. Both modes use the same brick layout.

Canvas scene and animation exports preserve the source storage mode by default. Pass `mode="direct"` or `mode="indexed"` to `canvas.to_vxb_scene()` or `animation.save_vxb()` to choose the output format. Direct-to-indexed export deduplicates equal rows and uses one table for the entire animation. An optional positive `max_materials` limits the number of non-air entries by clustering floating-point channels when needed. A VXB stream writes in its source mode while open and can be converted after it closes.

## Brick hierarchy

The file declares its brick sizes from largest to smallest. For example, a file can use `[128, 8]` or `[128, 32, 8]`. Missing bricks represent air. A uniform brick stores one material for its entire volume. A brick with children lists only the child slots it uses. Dense bricks at the smallest level store values for all 512 voxels in an 8³ grid, even if all voxels share a material.

Use uniform bricks only where the material and expected lighting are both spatially smooth. A uniform brick saves storage and speeds up rendering by caching one light sample at its center. A dense brick caches light per voxel. Merging a same-material dense brick can therefore change the rendered result wherever lighting varies across it. VXB read and write operations preserve the chosen representation.

A directory gives the offset and sizes of each top-level brick in a frame. Each top-level brick and its descendants are compressed as an independent raw Deflate stream, so a reader can access one top-level brick without inflating the others. An [annotated sample file](vxb-v2.md#decoder-reference) illustrates the hierarchy, uniform bricks, and cross-byte indices.

## Animation

The first frame stores the initial grid. Later frames record changes relative to the previous frame, including whole-brick replacements and updates to individual voxels. Missing entries retain their previous values. An explicit air value clears a brick or voxel. Indexed animations share one material table.

Pass `frames` to `save_vxb(path, scene, frames=frames, fps=24)` as an iterable of complete top-level brick mappings after the initial scene. The writer computes the differences as it consumes the iterable. Use `open_vxb_animation(path)` as a context manager and iterate over its `.frames` to read reconstructed `VxbScene` objects. Treat their brick mappings as read-only since unchanged subtrees are shared. The context also exposes `.fps` and `.frame_count`. To reach a later frame, apply the preceding deltas in order.

`load_vxb()` and the sparse viewer open the first frame. Version 2 readers expect version 2 files.

## Open a scene

Run the sparse viewer from the repository root.

```bash
python -m examples.sparse_smoke "path/to/world.vxb"
```

Add `--camera saved` to start from the file's camera pose when there is one. The Python entry point is `DisplayWindow.from_file()`.

The current sparse renderer accepts the basic volume fields in either mode. Indexed materials can also supply the following properties:

| Fields | Meaning |
| --- | --- |
| `ior` | Index of refraction |
| `normal_x`, `normal_y`, `normal_z` | World-space interface normal. A zero vector uses the renderer's estimate. |
| `emission_r`, `emission_g`, `emission_b` | Linear outgoing radiance added after ordinary lighting. This can carry baked caustics. |

These rendering fields use `f32`. The importer accepts up to 65536 indexed material rows and preserves the file's brick levels and leaf sizes. The renderer computes one cached light value at the center of each uniform leaf and caches light per voxel in dense leaves.

## Convert an existing CXW scene

The repository includes a converter for packed-color CXW v7/v8 scenes with one untransformed occupied entity.

```bash
python -m scripts.cxw_to_vxb "path/to/world.cxw" "path/to/world.vxb"
```

The converter preserves the occupied voxels, original material codes, packed emission, and saved camera pose. It uses the CXW importer's RGB and density defaults and prints the file sizes for comparison. VXB has no CXW preview records or auxiliary voxel slots.
