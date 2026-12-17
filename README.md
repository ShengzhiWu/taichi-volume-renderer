# taichi-volume-renderer
Taichi-volume-renderer is a python package for real-time **GPU** volume rendering based on [taichi](https://github.com/taichi-dev/taichi).

You don't need to understand Taichi to use this package. For the simplest application — visualizing a 3D scalar NumPy array `a` as volume smoke — you can do it with just one line of code:

```python
import taichi_volume_renderer

taichi_volume_renderer.plot_volume(a)
```

## Installation

```bash
pip install taichi-volume-renderer
```

## Usage

### Dense Scenes

The simplest example would be rendering a static scene, with smoke density, color, and lighting all specified by a few NumPy arrays. See `examples/example.py`.

![0](images/0.jpg)

Volume rendering provides an impressive capability to display faintly visible objects with indistinct boundaries. The following example visualizes a Lorenz attractor. See `examples/strange_attractor.py`.

![lorenz-attractor](images/lorenz-attractor.jpg)

### Sparse Scenes

The sparse renderer groups 8³ voxel bricks into 128³ sectors and allocates voxel data only for occupied bricks. During ray marching, a missing sector lets the ray skip directly toward that sector's exit. Inside an allocated sector, the ray can skip missing bricks the same way.

A sparse scene can contain multiple entities, each with its own voxel grid, position, and rotation. Ray marching samples each grid in its local coordinates and adds densities where entities overlap. An empty-space jump stops at the earliest next sample across the entities.

We tested the interactive GPU viewer with a scene spanning 4224 × 3840 × 640 voxels. Its bounding box covers over 10 billion voxel positions, with about 726k allocated bricks. Interaction and rendering are real-time (about 40 FPS). Frame rate varies with the hardware, viewport size, and rendering settings.

#### OpenVDB

OpenVDB (`.vdb`) is an interchange format for sparse volumes. The sparse viewer imports active voxels into a compact brick hierarchy and preserves constant-value tiles at their native levels. Install the OpenVDB Python binding (`openvdb` or `pyopenvdb`) and run the viewer from a source checkout.

```bash
python -m examples.sparse_smoke "path/to/cloud.vdb"
```

The importer loads one nonnegative `FloatGrid` with zero background and uniform voxel size as a single entity and preserves its transform. It looks for a grid named `density` first. Use `--grid NAME` to select another grid. The [OpenVDB notebook](examples/openvdb.ipynb) shows how to render a grid after expanding it to a dense array.

![cloud](images/cloud.jpg)

#### VXB (recommended)

VDB readers typically rely on the OpenVDB library. A general reader needs to handle several grid types, file versions, and compression options, which makes a standalone decoder more involved. We developed VXB (`.vxb`) so developers can write a decoder for their own language or runtime from a short byte-level specification.

A VXB file stores a static Z-up world grid or a sequence of frames on that grid. Frames share the material schema and brick hierarchy. Animation frames after the first store sparse changes, and each top-level payload uses standard Deflate. VXB supports uniform bricks and a choice of indexed or direct material values. The library provides a Python reference codec. See the [VXB format overview](docs/vxb.md) and [VXB v2 binary specification](docs/vxb-v2.md).

Open a VXB scene with the sparse viewer.

```bash
python -m examples.sparse_smoke "path/to/world.vxb" --camera saved
```

To save a scene, build a `VxbScene` and pass it to `save_vxb()`. This example writes one uniform 8³ brick at the origin. Material index `0` is reserved for air.

```python
from taichi_volume_renderer.materials import MaterialField
from taichi_volume_renderer.vxb import VxbScene, save_vxb

scene = VxbScene(
    fields=(MaterialField("density", "f32"),),
    materials=((0.0,), (0.5,)),
    brick_sizes=(8,),
    bricks={(0, 0, 0): 1},
)
save_vxb("world.vxb", scene)
```

For scenes with solid, opaque objects, `optimize_hidden_regions(scene, target_materials)` can substantially reduce VXB file size by simplifying hidden interiors before saving. Import it from `taichi_volume_renderer.vxb_optimize` and pass one or more target palette indices or direct material rows. The function estimates transmission from the selected region's boundary using voxel densities, replaces selected voxels below the default threshold of `0.01` with the most common hidden material, and collapses fully hidden regions into uniform bricks. Pass the returned scene to `save_vxb()`.

#### Fountain Example

The procedural fountain in `examples/fountain` generates carved limestone, water jets, and foam. By default, it builds the scene in memory and opens the interactive window with the fountain camera, pool-surface normals, and caustics. Pass `--no-merge-hidden-materials` to preserve interior stone colors.

![Procedural limestone fountain rendered with the default settings](images/fountain.jpg)

From a source checkout, install the project, then open the fountain.

```bash
python -m pip install -e .
python -m examples.fountain
```

Use `--resolution N` to set the paving width in voxels. The default is 301 and the suggested range is 10–1016. The generator scales the fountain and water trajectories to that grid. Paver joints stay one voxel wide where there is room for them.

Pass an output path to export a VXB. You can open that file later with the sparse viewer using the same camera, lighting, and display settings.

```bash
python -m examples.fountain "path/to/fountain.vxb"
python -m examples.sparse_smoke "path/to/fountain.vxb" --arch cuda --camera saved --resolution 1024 607 --fixed-resolution --vertical-fov 37 --step 0.52 --light-step 1.4 --light-direction -0.71 -0.53 0.45 --light-rgb 1.33 1.20 1.03 --ambient-light 0.60 0.65 0.73 --highlight-shoulder 0.76 --refractive-shadow-passthrough 0.5 --caustic-multiplier 4 --caustic-dispersion 0.05
```

#### CXW

The sparse viewer imports packed-color CXW (`.cxw`) v7/v8 scenes and preserves their separate entities and transforms.

```bash
python -m examples.sparse_smoke "path/to/world.cxw" --camera saved
```

In Python, use `DisplayWindow.from_file()` or `DisplayWindow.from_cxw()`. The CXW reader converts Y-up entity transforms and the saved player pose to Z-up at import. Brick indices stay in entity-local coordinates.

CXW v7/v8 stores 16-bit block codes. Direct float storage is a renderer option. The importer reads packed RGB colors, uses zero density for air, and assigns occupied voxels a default density of 0.22. Use `--density` to change the occupied voxel density. The default `--storage auto` keeps the block codes as indices. In Python, pass `storage=` to either loading method to select another storage mode.

Use `--density-factor` in the sparse viewer or pass `smoke_density_factor=` when creating a scene to multiply every voxel's density, including densities stored in VXB files. The default factor is `1`. After setting `scene.smoke_density_factor` on an existing scene, refresh lighting and caustics before rendering.

For CXW, either `--refraction-mode interface` or `--refraction-mode gradient` enables refraction with preset indices for air and water (palette ID 3) and a low density for water.

##### Convert CXW to VXB

Convert a packed-color CXW v7/v8 file with one untransformed occupied entity from the repository root.

```bash
python -m scripts.cxw_to_vxb "path/to/world.cxw" "path/to/world.vxb"
```

The converter preserves occupied voxels, original block codes, packed surface emission, and the saved camera pose. It uses the CXW importer's RGB and density defaults for the renderable material values. CXW previews and auxiliary slots are omitted.

#### Render GPU-resident sparse bricks

`SparseScene.from_gpu_bricks(coordinates, values)` renders directly from a Taichi field shared with your drawing or simulation kernels. Register the XYZ brick coordinates once in units of 8³ bricks. Each coordinate maps to the same row in a zero-based `ti.Vector.field(4, ti.f32, shape=(brick_count, 512))`. The channels are linear RGB and density, and the local slot is `x + 8*y + 64*z`. Reserve the brick coordinates you may write during the animation. A zero density leaves a voxel empty, so a registered brick can start empty or be cleared later.

```python
import taichi as ti
from taichi_volume_renderer.sparse_scene import SparseScene

ti.init(arch=ti.cuda)
values = ti.Vector.field(4, ti.f32, shape=(2, 512))
pixels = ti.Vector.field(3, ti.f32, shape=(640, 480))
scene = SparseScene.from_gpu_bricks(
    [(0, 0, 0), (1, 0, 0)], values,
    directional_light=((0, 0, 1), (1, 1, 1)),
)

@ti.kernel
def paint(active_brick: ti.i32):
    for brick, slot in values:
        values[brick, slot] = ti.Vector([.2, .6, .9, .25 * (brick == active_brick)])

for active_brick in range(2):
    paint(active_brick)
    scene.update_light()
    scene.render(pixels)
```

Only the brick layout is uploaded at construction. The drawing, lighting, and rendering kernels share the field throughout the animation, so the voxel values need no per-frame CPU transfer. Keep the field alive in the same Taichi runtime as the scene.

#### Renderer Details

Use `--thicken-ground N` or `thicken_ground=N` in `DisplayWindow.from_file()` to extend the lowest non-air voxel of each column downward by `N` voxels. The grid needs an axis parallel to world Z. The default is `0` (disabled). Ground thickening can significantly slow loading for large scenes.

Use `--camera saved` when the file contains a camera pose, or omit it for an overview. Run `python -m examples.sparse_smoke --help` to list all command-line options.

Indexed VXB materials can supply their own `ior`. The indexed Python API also accepts a 65536-element `index_of_refraction=` table for scenes loaded from other sources.

For an indexed VXB interface, a nonzero world-space normal supplied as `normal_x`, `normal_y`, and `normal_z` overrides the estimate. The ray first tries the destination refractive material, then the incident refractive material. Indexed VXB also supports `emission_r`, `emission_g`, and `emission_b` as linear outgoing radiance added after ordinary lighting.

```python
from taichi_volume_renderer import DisplayWindow

window = DisplayWindow.from_file("path/to/world.vxb")
window.show()
```

The VXB renderer follows the brick hierarchy declared in the file. Uniform bricks retain their original size. Mixed bricks cache outgoing radiance per voxel. Uniform bricks share one cached value, with direct lighting sampled at the center and caustic energy averaged over the brick. Straight rays and gradient refraction preserve the sample positions during a jump. In interface mode, camera rays can cross an empty cell or a uniform leaf in a single span, up to its boundary. In mixed bricks they sample at a fixed step.

##### Sparse brick topology

The sparse canvas uses an editable tree to map spatial brick locations to rows in a GPU brick pool. Each dense row stores the 512 voxel values of one 8³ brick. `canvas.copy()` creates a separate tree and copies the voxel data into new rows in the same pool, so each canvas can be edited independently. Edits update existing dense rows in place and insert or remove children locally. In-memory animation commits copy the changed rows.

The renderer uses two GPU lookup layouts.

- **Compact hierarchy** (VXB, VDB, and ordinary canvas scenes, recommended). Each node's children occupy a contiguous range. A ray directly indexes a full group or binary-searches a partially occupied one. Large empty regions can be skipped at their own level, and uniform bricks can occupy any level.
- **Sector brick table** (for scenes loaded directly from CXW). Each occupied 128³-voxel sector has 4096 entries for its 8³ bricks. After locating the sector, the renderer uses the local brick coordinates for a single table lookup. Empty regions can be skipped by sector or by 8³ brick.

Maintaining contiguous child ranges during frequent insertions and deletions could require moving nodes and updating references. The renderer therefore prepares a lookup table from the canvas topology when rendering a scene or frame. Sequential rendering and `from_canvas()` borrow the current GPU rows. Keep a borrowed canvas unchanged for the lifetime of the scene. Use `from_canvas(canvas, copy=True)` when you need to keep rendering the scene as it was before subsequent edits to the original canvas.

Changes to the brick topology or its GPU row references require updating the renderer's lookup tables. Animation playback updates one canvas in order. `iter_canvas_frames()` consumes and indexes one frame at a time, reusing the renderer while its buffers have room. Render each frame before advancing. Rendering a static scene repeatedly reuses its tables. A field registered through `from_gpu_bricks()` also reuses its tables as voxel values change in place at fixed brick coordinates.

##### Voxel value storage

| Sparse storage mode | Behavior |
| --- | --- |
| `auto` (default) | Follows the VXB file's storage mode, uses `indexed` for CXW block codes, and uses `direct` for VDB densities. |
| `indexed` | A 16-bit code into a `(65536, 4)` RGB-density material table. Code zero is air. |
| `direct` | A float32 density with uniform white color, or float32 RGB plus density. |

The renderer reads `r`, `g`, `b`, and `density` from VXB and supports up to 65536 material rows in indexed mode.

Use `--storage direct` to force float storage or `--storage indexed` to force material indices. Indexed storage reserves code 0 for air and fails if there are more than 65535 distinct non-air values. The same options are available as `storage=` in `DisplayWindow.from_file()`.

Other importers can pass float densities shaped `(brick_count, 512)` or float RGB-density values shaped `(brick_count, 512, 4)` as `SparseVolumeData.blocks`.

In Python, construct a window around an existing renderer with `DisplayWindow.from_scene(scene)`. The scene and window share the current Taichi runtime. For an in-memory `VxbScene`, use `SparseScene.from_vxb_scene(model, camera="saved")` to construct the renderer before attaching the window.

### Real-Time Visualization

The taichi-volume-renderer is built to work flawlessly with Taichi, enabling dynamic scene visualization. The following example solves a partial differential equation (PDE), specifically the Gray-Scott model, while visualizing the system's evolution in real-time. The script also saves an `.gif` animation. See `examples/pde.py`.

![pde](images/pde.gif)

I also made a video demonstrating the dazzlingly complex behavior of this system through parameter changes. Check it out at https://www.bilibili.com/video/BV1g7LVzVEQW/

### Canvas

#### Dense

You can use `taichi_volume_renderer.canvas` to draw in 3D space. This module offers rich and user-friendly drawing functionalities.

Note that these drawing methods fundamentally differ from traditional 3D mesh creation in conventional modeling software—here, objects are rendered as bitmaps in a 3D voxel array. This relationship is analogous to how SVG vector graphics differ from BMP raster images in 2D. Such an approach unlocks possibilities for entirely new 3D design workflows.

See `examples/canvas.py` for drawing on dense fields.

`draw_particles(density, voxels, shape=shape)` adds one per hit at integer XYZ voxel indices in a Taichi `i32` ndarray of shape `(N, 3)`. The shape defaults to the density field's dimensions, and out-of-bounds rows are ignored. Pass floating-point positions with `draw_particles(density, positions, antialias=True)` to use antialiased splatting. In single-voxel mode, an optional color field accumulates density-weighted RGB. Divide that field by density after the last batch to obtain mean colors.

![canvas](images/canvas.jpg)

#### Sparse

The sparse canvas allocates Taichi bricks wherever you paint. Initialize Taichi before drawing. Choose indexed mode for a shared material table or direct mode for per-voxel channel values.

```python
import taichi as ti
from taichi_volume_renderer.canvas import SparseCanvas
from taichi_volume_renderer.materials import MaterialField, MaterialTable

ti.init(arch=ti.gpu)
fields = [MaterialField("density", "f32")]  # One column of 32-bit float densities
materials = [(0.0,), (1.0,), (0.1,)]  # Rows 0, 1, and 2. Use row 0 (air) to erase
table = MaterialTable(fields, materials)  # Share this object across indexed frames
canvas = SparseCanvas(mode="indexed", material_table=table)  # No resolution required
canvas.fill_box((-16, -16, -8), (32, 32, 8), material=1)  # XYZ start and size in voxel units
```

```python
from taichi_volume_renderer.canvas import SparseCanvas

smoke = SparseCanvas(mode="direct", fields=fields)
smoke.fill_box((0, 0, 0), (8, 8, 8), material=(0.2,))  # Write density directly
smoke.paint_values((0, 0, 0), [[[(0.1,), (0.3,)]]])  # Replace two neighboring voxels with a ZYXC patch
smoke.draw_lines([(1, 1, 1, 12, 9, 5, 2)], material=(0.3,))
```

Each row passed to `draw_lines` gives the start XYZ, end XYZ, and radius of a round-ended line. Antialiasing is enabled by default and requires direct `f32` fields including `density`. Set `antialias=False` to paint by voxel center, including in indexed mode.

Use `fill_rotated_box(center, size, rotation, material=...)` to paint a box with an XYZ center and local side lengths in voxel units. The 3×3 rotation matrix maps local axes to world axes. Antialiasing is enabled by default and requires direct `f32` fields including `density`. Set `antialias=False` to paint by voxel center, including in indexed mode.

Use `fill_sphere(center, radius, material=...)` to fill a sphere with the given XYZ center and radius in voxels. Antialiasing is enabled by default and requires direct `f32` fields including `density`. Set `antialias=False` to paint by voxel center, including in indexed mode.

Use `fill_mesh(vertices, faces, material=...)` to paint the interior of a closed mesh by voxel center. Give XYZ vertices in voxel units and list the zero-based vertex indices of each triangular or planar polygonal face in boundary order. The odd-even fill works in direct and indexed modes and does not require consistent face winding. The [torus mesh example](examples/fill_torus_mesh.py) builds a closed mesh with NumPy, fills it on a sparse canvas, and saves a JPEG. Run it from the repository root with `python -m examples.fill_torus_mesh`.

`taichi_volume_renderer.mesh.load_stl` reads binary or ASCII STL into NumPy arrays. Scale or position the vertices as needed before passing them to an existing canvas. STL coordinates are preserved as stored.

```python
from taichi_volume_renderer.mesh import load_stl, transform_mesh

vertices, faces = load_stl("path/to/mesh.stl")
vertices = transform_mesh(vertices, scale=2., translation=(8., 0., 0.))
smoke.fill_mesh(vertices, faces, material=(0.3,))
```

`transform_mesh` returns new vertices in the original order, so you can reuse the face indices. It applies a scalar or XYZ scale, an optional local-to-world 3×3 rotation, and an XYZ translation in that order. Scaling and rotation are about the origin.

Use `draw_stamps` on a direct `f32` canvas with a `density` channel to paint soft spheres. Radius and peak density can be shared scalars or one value per center. By default, density compositing at each voxel takes the maximum of the existing density and all stamp contributions. Overlapping stamps do not accumulate density. The material with the highest density wins, and the existing material stays on ties. A texture can extend the edge of the sphere, so give `texture_bound` an upper bound on the texture's output in the same call.

To paint a continuous curve, sample points at fixed intervals along its arc length and pass them to `draw_stamps` as stamp centers. A spacing of **3 voxels** is a good starting point. Use closer spacing for small stamps if the stroke shows gaps.

```python
from taichi_volume_renderer.noise import value_noise_3d

@ti.func
def stamp_texture(point, params: ti.template()):
    scale, strength = params[0], params[1]
    return strength * value_noise_3d(point / scale)

smoke.draw_stamps([(0, 0, 0), (8, 0, 0)], 10., [0.3, 0.2], material=(0.,),
                  texture=stamp_texture, texture_params=[4., 0.25], texture_bound=0.25)
```

The [cloud example](examples/cloud.py) uses textured stamps to paint a cloud. Run it with `python -m examples.cloud`.

Use `SparseScene.from_canvas(smoke)` or `SparseScene.iter_canvas_frames(animation)` to render using the existing Taichi voxel rows. Use `canvas.to_vxb_scene()` to export voxel values to the host.

`SparseCanvas.from_file(path)` opens VXB, CXW, or VDB as editable GPU bricks. Pass `frame=` to select a VXB animation frame, or use `SparseCanvas.iter_vxb_frames(path)` to obtain editable frames in order. Use `SparseScene.from_canvas(canvas)` to render after editing. Imported positions are entity-local voxel coordinates. For a scene with multiple transformed entities, edit each canvas through `canvas.layers`. To render a file directly, use `SparseScene.from_file(path)` or `DisplayWindow.from_file(path)`.

After initializing Taichi, use `blurred = smoke.gaussian_blur(1.5)` to return a new direct-value canvas. The standard deviation is in voxels. The normalized kernel is separable and defaults to a per-axis radius of `ceil(3 * sigma)`. The operation keeps the input tree's levels and locally expands around material boundaries. It takes only floating-point value fields. When RGB and density are present, it blurs the density and density-weighted color together.

For a custom in-memory hierarchy, call `taichi_volume_renderer.canvas.gaussian_blur(bricks, brick_sizes, fields=fields, mode="direct", sigma=1.5)`. The returned hierarchy uses the same brick sizes. Keep the branches as mappings from x-fastest child slots to bricks, uniform bricks as material tuples, and dense leaves as x-fastest tuples of material tuples.

##### Animation

```python
from taichi_volume_renderer.animation import ComputedAnimation

animation = ComputedAnimation(canvas)  # Capture the canvas as the first frame
frame = animation.new_frame()  # Edit a copy of the last frame
frame.fill_box((0, 0, 0), (4, 4, 8), material=2)  # Paint with material row 2
animation.finish_frame()  # Commit changed bricks and retire this editor
```

The animation inherits the initial canvas's mode. `append_frame(canvas)` accepts an indexed canvas that shares the same material table object or a direct canvas whose channel names, types, and order match. Starting another frame also commits the current editor. Iterate over the animation to read the complete canvases in order, starting with the initial canvas.

`ComputedAnimation` keeps the initial canvas and the changes in memory. Use `VxbStreamAnimation(canvas, path)` as a context manager to write each committed frame as it is completed. Exiting normally commits the last frame and finalizes the file. `IteratorAnimation` accepts a custom source of frame changes for sequential playback.

The [glass brush cube example](examples/glass_brush/paint_cube_animation.py) draws a cube's edges and face diagonals over 200 frames. Run it from the repository root and pass an output directory. The default workflow saves a VXB and renders it to JPEG with Taichi CUDA and Pillow. Pass `--in-memory` to render the Canvas animation directly to JPEG while preserving the indexed glass and caustics.

```sh
python -m examples.glass_brush.paint_cube_animation "path/to/output" --in-memory
python -m examples.glass_brush.paint_cube_animation "path/to/output" --generate-only
```

### Lighting

The Python API defaults to point lighting. To use a directional light, pass the direction toward the source and its RGB intensity. For example, `directional_light=((0, 0, 1), (8, 8, 8))` gives white light from above. Set `ambient_light=(R, G, B)` to add unshadowed light. Its default is `(0, 0, 0)`.

Lighting is sampled at voxel centers in mixed bricks and at brick centers in uniform bricks. The sparse renderer caches outgoing radiance after applying material color and adding emission. For a grayscale scene lit only by a directional light, set its RGB intensity components equal to use a single-channel cache automatically, provided emission and caustics are absent. This reduces GPU memory for cached radiance values to one third of the RGB cache. Light rays advance three voxel widths per step by default.

The sparse CLI viewer defaults to an overhead directional light with RGB intensity `(8, 8, 8)`. Use `--light-type point` for point lighting, `--no-lighting` for uniform illumination, or `--ambient-light R G B` to set the ambient light.

#### Environment reflections

The sparse Python API accepts `reflection_environment=(sky_rgb, sun_rgb)` as a render-time option. The default is `None`, which uses the background color for the Fresnel reflection. Setting it requires `lighting=True` and a `directional_light`. Supply finite, nonnegative linear RGB values for `sky_rgb` and `sun_rgb`.

- `sky_rgb` is the added radiance for a reflection pointing straight up (+Z). Reflections pointing toward the horizon or below it receive zero sky contribution.
- `sun_rgb` is the added radiance for a reflection pointing straight toward the directional light. The light's direction is normalized, and the highlight falls off as `max(0, dot(mirror, light_direction))**58`. The exponent is fixed. The directional light's RGB intensity controls direct illumination, and `sun_rgb` controls the reflected highlight independently.

The renderer adds these terms to the background color for the reflected portion of an interface interaction and weights the result by Fresnel reflectance and the ray's remaining transmittance. Rays that escape the scene still see the plain background. The option is supplied at render time for any sparse input format.

#### Bake caustics

Caustics are enabled by default for VXB scenes with directional lighting and a material whose `ior` differs from `1`.

- `--no-caustics` disables caustics.
- `--caustic-photon-density N` sets the number of photons per square voxel of projected area. The default is `6`.
- `--caustic-multiplier N` scales the caustic radiance added to the cache. The default is `1`. Use a finite, nonnegative value.
- `--caustic-dispersion D` sets the refractive index at wavelength `w` (in nm) to `n + (n - 1) * D * (550 - w) / 100`. The default is `0`.
- `--caustic-spectral-samples N` sets the number of ray branches at each photon's first refractive interface when dispersion is enabled. Each branch independently samples a wavelength between 380 and 720 nm. The renderer interpolates linear RGB weights from 35 samples of the CIE 1931 standard observer, normalized to a mean of one per RGB channel. The default is `3`.
- `--refractive-shadow-passthrough auto|N` controls directional shadows when refraction is enabled. At `0`, refractive voxels block direct light. At `1`, they cast ordinary volume shadows. Values between `0` and `1` blend the two shadow results. The default, `auto`, uses `0` when caustics are enabled and `1` otherwise. An explicit number overrides `auto`.

The renderer multiplies deposited light by the receiving material's RGB reflectance and adds it to the outgoing radiance cache.

The Python equivalents are `caustics`, `caustic_photon_density`, `caustic_multiplier`, `caustic_dispersion`, `caustic_spectral_samples`, and `refractive_shadow_passthrough`. Pass them to `DisplayWindow.from_file()` or `SparseScene.from_file()`.

### Off-Screen Rendering

Off-screen rendering runs directly from Python without opening a viewer window. With a static scene and fixed lighting, load the scene and precompute lighting once, then reuse the same scene and pixel buffer for each frame.

```python
import taichi as ti
from taichi_volume_renderer import DisplayWindow

window = DisplayWindow.from_file("path/to/world.vxb")
scene = window.scene
scene.update_light()
scene.update_caustics()

for frame in range(60):
    scene.render(window.pixels)
    ti.tools.imwrite(window.pixels.to_numpy(), f"frame_{frame:03d}.png")
    scene.move_camera(forward=1, right=0, up=0)
```

### Details

Use WASD to move, Q/E to descend or ascend, Shift to move faster, and R to restore the opening view. In first-person mode, drag with the left mouse button to turn in place. Drag with the middle mouse button to pan in the view plane. W/S and the mouse wheel in the Tkinter viewer move forward and backward along the view direction. In the Tkinter viewer, right-click to copy or paste a camera pose as JSON.

World coordinates are **Z-up**, and uniform scaling preserves the scene's proportions.

The viewer defaults to a resizable 1280×720 Vulkan + GGUI window with a fixed long-edge field of view. When a viewer creates its own Taichi runtime, it uses Vulkan by default. For `DisplayWindow.from_scene()`, initialize Taichi with `ti.vulkan` before building the scene. Pass `resize=False` to keep a fixed resolution. GGUI passes a Taichi ndarray to image-processing callbacks. With Tkinter, an image-processing callback receives a field by default, or an ndarray if you pass `resize=True`.

Set `gamma` when creating a scene or display window in Python, or pass it to `plot_volume()`. Gamma is the exponent applied to each material RGB component. Values below the default of `1.0` brighten midtones, and values above it darken them.

Camera rays advance one voxel width per step by default.

## Gaussian Splatting

**Gaussian splatting** is a technique proposed in 2023 for reconstructing 3D models from photos or videos, delivering unprecedented realism. taichi_volume_renderer provides functionality to parse Gaussian splatting data from PLY files and to render Gaussian ellipsoid clouds into volumes.  We captured an video of a traditional Chinese building with a camera and reconstructed it using [**Jawset Postshot**](https://www.jawset.com/) (an application based on Gaussian splatting), then exported it as a `.ply` file. Subsequently, we parsed and rendered the data using taichi_volume_renderer. See `examples/gaussian_splatting.py`. Gaussian splatting files usually range in the hundreds of megabytes, we are not providing the file here.

![gaussian_splatting](images/gaussian_splatting.jpg)

Why does the rendered Gaussian splatting scene appear dimmer and less vibrant compared to what is displayed in Jawset Postshot? This is because Gaussian splatting incorporates scene lighting in the following way: Objects are composed of numerous Gaussian ellipsoids, and each ellipsoid can exhibit different colors when viewed from different angles (this anisotropy is generated by higher-order coefficients of spherical harmonics). This allows for rich visual effects, such as reflections that shift with the viewpoint.

Currently, our renderer only supports isotropic volumes, meaning we can only use the base colors of these Gaussian ellipsoids—essentially an average of their colors across all viewing angles. Consider a red object. While it appears red from most angles, it may look bright white under direct reflection or darker in backlit conditions. Averaging these colors results in a desaturated red.

Although fully restoring the scene's original dynamic range and lighting details is impossible, we can compensate for some of this color loss by adjusting the gamma value (as done in our demo).

## Refraction

To enable refraction, supply an index of refraction (IOR). For dense `DisplayWindow(...)` and `plot_volume()`, pass an `index_of_refraction` field with the same shape as the density field. Sparse inputs supply IOR through the material data or the indexed Python API described under [Sparse Scenes](#sparse-scenes).

With refraction enabled, camera rays are limited to 10000 steps by default. Straight rays have no default step limit. To set the limit explicitly, use `ray_tracing_max_steps=N` for dense scenes or `max_steps=N` for sparse scenes in Python. The sparse CLI uses `--max-steps N`. The sparse renderer counts steps skipped through empty space toward the limit.

### Interface Refraction

Interface mode is the default (`refraction_mode="interface"`) and suits materials with distinct boundaries, such as glass and water. It uses the IOR on each side of a sampled boundary and estimates the normal from nearby voxels. By default, Fresnel reflection samples the scene background. At total internal reflection, the ray continues along the reflected direction. After 19 interface interactions, the ray continues without further interface interactions.

To produce smooth refraction and caustics, the renderer estimates the interface normal from the distribution of IOR values in nearby voxels. This lets the normal vary smoothly across a surface represented by axis-aligned voxel faces. Sparse camera rays in interface mode and caustic photons share the same voxel face normal estimator. The option `--interface-normal-neighborhood "3*3*2"` (the default) uses 18 voxels. Use `"2*2*2"` for the trilinear gradient from eight voxels, or `"5*5*4"` and `"11*11*8"` for wider smoothing with 100 and 968 voxels respectively. The Python argument is `interface_normal_neighborhood`. Material-supplied normals take precedence.

**Turn off antialiasing when drawing the IOR field for interface mode.** For example, to model a piece of glass with a sharp boundary in air, use exactly two voxel IOR values, `1.0` for air and `1.5` for glass. Do not assign values between them, even at the boundary. Intermediate values can cause the renderer to treat a single boundary as several interfaces, incorrectly applying refraction and reflection multiple times.

The [Fountain Example](#fountain-example) uses interface refraction for the water.

### Gradient Refraction

Use `refraction_mode="gradient"` for a continuous index field. This mode bends the ray according to the local IOR gradient and ends it at total internal reflection.

The examples pictured below explicitly use `refraction_mode="gradient"` to reproduce the illustrated continuous-gradient behavior. Run the glass ball with `python -m examples.refraction`, the fluid example with `python -m examples.pbf3d`, or the mirage with `python -m examples.mirage`.

![refraction](images/refraction.jpg)

The following example uses the Position Based Fluids (PBF) algorithm (Macklin, M. and Müller, M., 2013) to simulate fluids in real-time and renders them as a transparent material. The code is adapted from Ye Kuang's Taichi demo, [pbf2d.py](https://github.com/taichi-dev/taichi/blob/master/python/taichi/examples/simulation/pbf2d.py). Since no meshing is required, the entire pipeline can be executed on the GPU. See `examples/pbf3d.py`.

![pbf3d](images/pbf3d.gif)

Continuous distribution of refractive indices is supported, allowing simulating phenomena such as heat haze or mirages. See `examples/mirage.py`.

![mirage](images/mirage.jpg)

## Technical Details and Design Choices

The window backend affects input responsiveness and frame rate. We compared the backends using the same scene on Windows.

| Window backend | Observed behavior on Windows | Input and widgets | Best suited for |
| --- | --- | --- | --- |
| GGUI (with Vulkan) (default) | Responsive interaction and about **three times Tk's frame rate** in testing. | Provides panels, buttons, sliders, and checkboxes. Mouse-wheel events, editable text fields, and context menus are unavailable (Dec. 2026). | General-purpose viewing. |
| Tk | Responsive interaction, with additional overhead from copying frames to the CPU. | **Covers nearly all common widgets** and interactions and makes it easy to build custom widgets. | Applications with complex interaction requirements. |

The sparse command-line viewer defaults to Vulkan and GGUI. Pass `--no-ggui` or choose a non-Vulkan compute backend to use Tkinter. In Python, pass `ggui=False` to `DisplayWindow.show()` or `plot_volume()` to use Tkinter. If you need a different compute backend, select it with `taichi_arch` when the viewer initializes Taichi, or initialize Taichi yourself before creating the scene.

Set `gamma` in Python or use `--gamma` on the sparse command line to adjust material colors. For half-voxel camera steps, set `ray_tracing_step_size_factor=0.5` for dense scenes or `step_length=0.5` for sparse fixed-step marching in Python. The sparse command-line equivalent is `--step 0.5`. Sparse interface refraction also uses this step as the reference length for opacity across uniform bricks.

Select a [refraction mode](#refraction) with `refraction_mode="gradient"` or `refraction_mode="interface"` in Python. The sparse command line accepts `--refraction-mode gradient` or `--refraction-mode interface`. See [Lighting](#lighting) for light controls.

## TODOs

- Evaluate 3D DCT and quantization for compressing direct-value bricks, measuring file size, decode time, and rendering artifacts
- Default lights
- Background images
- Ray intersection with the scene
- More features of canvas
- Reflection
- Anisotropic volume based on spherical harmonics
- Secondary scattering
