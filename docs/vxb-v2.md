# VXB version 2

VXB stores one or more frames of a sparse, Z-up world grid. A static scene has one frame. Version 2 replaces version 1. Voxels contain either material indices or direct material values, as selected by the file header. All frames share the material schema, material table if present, brick hierarchy, and optional initial camera pose.

For the design overview and viewer instructions, see [VXB sparse voxel scenes](vxb.md).

All multi-byte integers and IEEE 754 floats are little-endian. Sizes and offsets are in bytes. World coordinates are in voxel units. The unit voxel at integer coordinate `(x, y, z)` has center `(x + 0.5, y + 0.5, z + 0.5)`.

## File order

1. Fixed header.
2. Brick size exponents, one byte per level.
3. Camera pose, if present.
4. Material field descriptors, followed by the material table rows in indexed mode.
5. Frame records, in playback order.
6. Frame directory, one absolute u64 offset per frame, pointing to the start of its record. The directory ends at EOF.

### Header

| Offset | Type | Value |
|---:|---|---|
| 0 | 4 bytes | `56 58 42 00` (`VXB\0`) |
| 4 | u16 | Version, `2` |
| 6 | u8 | Flags. Bit 0 indicates a camera pose. Bit 1 selects direct material values when set and a material table when clear. Bits 2–7 are zero |
| 7 | u8 | Number of brick levels, 1–28 |
| 8 | u32 | Number of material table rows. At least 1, including air, in indexed mode. Zero in direct mode |
| 12 | u16 | Number of fields per material, at least 1 |
| 14 | u32 | Number of frames, at least 1 |
| 18 | f64 | Frames per second, finite and positive |

Each exponent `e` encodes a brick side length of `2**e` voxels. Exponents strictly decrease, range from 3 to 30, and end in 3. Consecutive exponents differ by at most 10, so child slot numbers fit in a `u32`. For example, bytes `07 03` select sizes 128 and 8. Bytes `07 05 03` select sizes 128, 32, and 8. A decoder uses the file's list for all bricks.

The optional camera has seven finite `f64` values in the order `px, py, pz, qx, qy, qz, qw`. The position is world-space. The quaternion rotates camera-local +X (right), +Y (up), and −Z (forward) into world space. Its length must be nonzero. Normalize it when using it to construct a rotation.

### Materials

Each field descriptor is a `u16` UTF-8 byte count, a `u8` type tag, then that many name bytes. Names are nonempty and unique, with byte-for-byte, case-sensitive comparison. A material row stores one value per field, in descriptor order, with no padding. In indexed mode, all rows of the material table immediately follow the descriptors. In direct mode, material rows appear only in brick payloads.

| Tag | Type | Representation |
|---:|---|---|
| 0 | `f32` | Finite IEEE 754 binary32 |
| 1 | `i32` | Signed 32-bit integer |
| 2 | `bool` | One byte, exactly 0 or 1 |

In indexed mode, material indices are zero-based row numbers. Index 0 is always air. Its row follows the same layout as other rows, and its values are ignored when interpreting the scene. In direct mode, a row whose numeric fields all equal zero and whose boolean fields are all false represents air. VXB codecs preserve unrecognized field names with recognized types in both modes.

The basic volume fields are `r`, `g`, `b`, and `density`, all `f32`. The first three give linear RGB and `density` is nonnegative extinction density per voxel unit. Applications can agree on more fields, such as an `ior` float, world-space `normal_x`, `normal_y`, and `normal_z` floats, or a `use_voxel_face_normal` boolean. The wire format assigns no additional layout to these fields.

In indexed mode, for `M` material rows, the index width `w` is the smallest nonnegative integer with `2**w >= M`. For example, 300 rows use 9 bits. With one row, the scene is all air and the top-level brick count is zero. In direct mode, the row size `R` is the sum of the field sizes (4 bytes per `f32` or `i32`, 1 per `bool`).

### Frame records

Each frame begins with its top-level brick count (u32), then contains its compressed payloads and brick directory. The first frame starts immediately after the schema and any material table. Each frame ends at the next frame offset or, for the last frame, at the start of the frame directory. Its brick directory occupies the final 28 bytes per brick. An empty frame contains just the zero count.

Each 28-byte entry has this layout:

| Type | Field |
|---|---|
| i32 × 3 | Top-level brick coordinates `(bx, by, bz)` |
| u64 | Absolute offset of the compressed payload |
| u32 | Compressed byte count |
| u32 | Decompressed byte count |

Coordinates are signed brick coordinates, so their product with the top-level side length gives the minimum voxel coordinate of that brick. Entries are unique and sorted lexicographically by `(bx, by, bz)`. Payloads are consecutive, beginning after the brick count and ending at the brick directory. Both sizes are positive. Each payload is one independent raw Deflate stream, without a zlib or gzip wrapper. A decompressor must obtain exactly the stated decompressed size.

### Brick records

A decompressed payload contains exactly one top-level brick record. Every brick begins with a `u8` tag.

| Tag | Indexed payload | Direct payload | Allowed levels |
|---:|---|---|---|
| 0 | One material index in `ceil(w/8)` unsigned little-endian bytes | One material row (`R` bytes) | Any |
| 1 | Positive `u32` child count, then one `u32` child slot and one brick record per child | Same as indexed mode | Any except the smallest |
| 2 | 512 material indices, packed at `w` bits per index | 512 consecutive material rows (`512*R` bytes) | Smallest, first frame only |
| 3 | Voxel slots followed by replacement indices packed at w bits per index | Voxel slots followed by replacement material rows | Smallest, later frames only |

In the first frame, missing top-level bricks and child slots represent air. A uniform brick must contain a non-air material.

Later frames apply updates to the previous frame. Missing roots and child slots keep their previous values. Tag 0 overwrites a whole brick, and an air value clears it. Tag 1 applies its child records to the previous brick and preserves the child hierarchy. If the previous brick was uniform, every child initially inherits that material. Tag 3 changes only the listed voxels, inheriting the previous brick's values, and produces a dense brick even if all resulting values are equal. Its payload begins with a u16 count from 1 to 512, then that many sorted, unique u16 voxel slots, then the new values in slot order. An empty update repeats the previous frame.

If the next level fits `n` bricks along one axis, child coordinates `(x, y, z)` in `[0, n)` use slot `x + n*(y + n*z)`. Child slots are unique and written in ascending order. The same ordering applies to voxels in a dense brick, with `n = 8`. A dense brick may contain 512 copies of the same material. Encoders and decoders preserve the specified brick representation, since choosing uniform bricks can affect rendering as well as storage size.

In indexed mode, pack dense-brick and replacement indices least-significant bit first, with no gaps. Equivalently, index `i` starts at bit `i*w` of the little-endian bit stream. For 3-bit indices, the first four values `1, 2, 3, 4` contribute `D1 08` to the first two bytes if the next value is zero. A dense indexed brick consumes exactly `64*w` bytes after the tag. For k replacement indices, the stream occupies ceil(k*w/8) bytes, with zero padding in the high bits of the last byte.

## Decoder reference

Read the header, sizes, optional camera, and field descriptors. Read the table rows in indexed mode. Use the frame count to locate the frame directory at EOF. For each frame, read its brick directory, inflate each listed payload, and parse one brick. Apply frames in order to reconstruct the requested frame. On a child record, read a slot number and recursively parse at the next level. No external palette or scene metadata is needed.

The library's [Python reference codec](../taichi_volume_renderer/vxb.py) is available as `taichi_volume_renderer.vxb`. To write direct values, pass `materials=None` to `VxbScene`. A direct uniform brick is one tuple of field values, and a direct dense brick is a tuple of 512 such tuples. The renderer's existing CXW and OpenVDB loaders are separate.

The [sample file](../tests/fixtures/vxb-v2.vxb) has levels `[128, 32, 8]`, five materials including air, and 3-bit indices. Its camera position is `(1.25, -2, 3)` with an identity quaternion. The top-level brick at `(-1, 0, 0)` is entirely material 1. The brick at `(0, 0, 0)` has child slot 0 uniformly filled with material 2, and child slot 1 has its own child slot 0 containing a dense brick. That brick starts with `1, 2, 3, 4` and is otherwise air. The child slot at `(0, 1, 0)` of the top-level brick is absent, so voxel `(0, 32, 0)` is air.
