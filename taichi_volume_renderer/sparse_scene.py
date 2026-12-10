"""Taichi smoke ray marching over sparse 8³ voxel bricks."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import taichi as ti

from . import _OrbitScene
from ._sparse_store import value_field
from .materials import renderer_materials, renderer_pose
from .cxw import load_cxw, packed_color_materials
from ._ground import _thicken_ground
from .sparse_data import SparseVolumeData, brick_layout, canvas_layout, index_brick_values
from ._smoke import (INTERFACE_ENTRY_OFFSET, REFRACTIVE_MAX_STEPS, ambient_light_parameters, apply_rgb_gamma,
                     composite_sample, crosses_refractive_interface, directional_light_parameters,
                     intersect_box, light_cache_channels, refract_at_interface,
                     refract_from_gradient, validate_gamma)


@ti.func
def _distance_to_cell_exit(point, direction, cell, width):
    distance = 1e30
    for axis in ti.static(range(3)):
        if direction[axis] != 0:
            edge = (cell[axis] + int(direction[axis] > 0)) * width
            distance = ti.min(distance, (edge - point[axis]) / direction[axis])
    return ti.max(0.0, distance)


def _upload_lookup_field(values, components=None, builder=None):
    values = np.ascontiguousarray(values, dtype=np.float32 if values.dtype.kind == "f" else np.int32)
    shape = values.shape if components is None else (len(values),)
    kwargs = {"shape": shape} if builder is None else {}
    if isinstance(components, tuple):
        field = ti.Matrix.field(*components, ti.f32, **kwargs)
    elif components is None:
        field = ti.field(ti.f32 if values.dtype.kind == "f" else ti.i32, **kwargs)
    else:
        field = ti.Vector.field(components, ti.f32 if values.dtype.kind == "f" else ti.i32, **kwargs)
    if builder is not None:
        builder.dense(ti.axes(*range(len(shape))), shape).place(field)
        return field, values
    field.from_numpy(values)
    return field


@ti.data_oriented
class SparseScene(_OrbitScene):
    """Sparse volume renderer. Initialize Taichi before construction."""

    @classmethod
    def from_cxw(cls, path, *, gamma=1.0, thicken_ground=0, **options):
        """Load a CXW file directly into the renderer."""
        return cls(_thicken_ground(load_cxw(path), thicken_ground), gamma=gamma, **options)

    @classmethod
    def from_gpu_bricks(cls, coordinates, values, *, emission_field=None, material_ids=None, **options):
        """Borrow a Taichi f32 RGBA vector field of shape (brick_count, 512).

        Each row corresponds to one XYZ coordinate in units of 8³ bricks. The
        field is zero-based, with x-fastest voxel slots. Use finite nonnegative
        linear RGB and density values. Zero density represents air.

        The registered coordinates stay fixed. Update the field with Taichi
        kernels and call update_light() before rendering changed values.
        An optional f32 RGB emission field has the same brick and voxel axes.
        An optional i32 material ID field indexes the lighting pass masks.
        """
        if (not isinstance(values, ti.MatrixField) or values.n != 4 or values.m != 1
                or values.dtype != ti.f32 or len(values.shape) != 2 or values.shape[1] != 512):
            raise ValueError("Expected a Taichi f32 four-component vector field of shape (N, 512)")
        if (options.get("storage") not in (None, "auto", "direct")
                or options.get("gamma", 1.) != 1. or options.get("materials") is not None):
            raise ValueError("GPU bricks require direct linear RGBA values")
        data = brick_layout(coordinates)
        if values.shape[0] != len(data.hierarchy.mixed_origins):
            raise ValueError("Expected one field row per brick coordinate")
        if emission_field is not None and (
                not isinstance(emission_field, ti.MatrixField) or emission_field.n != 3 or emission_field.m != 1
                or emission_field.dtype != ti.f32 or emission_field.shape != values.shape):
            raise ValueError("Expected an f32 RGB emission field matching the GPU brick shape")
        if material_ids is not None and (not isinstance(material_ids, ti.ScalarField)
                                         or material_ids.dtype != ti.i32 or material_ids.shape != values.shape):
            raise ValueError("Expected an i32 material ID field matching the GPU brick shape")
        return cls(data, _gpu_values=values, _gpu_emission=emission_field, _gpu_material_ids=material_ids, **options)

    @classmethod
    def from_file(cls, path, *, grid_name=None, thicken_ground=0,
                  caustics=True, caustic_photon_density=None, frame=0, **options):
        """Load a volume directly into the renderer, optionally selecting a VXB frame."""
        suffix = Path(path).suffix.lower()
        if suffix not in (".cxw", ".vdb", ".vxb"):
            raise ValueError("Expected a .cxw, .vdb, or .vxb file")
        if frame != 0 and suffix != ".vxb":
            raise ValueError("Frame selection requires a VXB file")
        if caustic_photon_density is not None and suffix != ".vxb":
            raise ValueError("Caustic baking requires a VXB file")
        if grid_name is not None and suffix != ".vdb":
            raise ValueError("grid_name applies only to VDB files")
        if suffix == ".cxw":
            return cls.from_cxw(path, thicken_ground=thicken_ground, **options)
        if suffix == ".vdb":
            from .vdb import load_vdb

            return cls(_thicken_ground(load_vdb(path, grid_name=grid_name), thicken_ground), **options)
        from .vxb_scene import load_vxb_volume

        data, *optics = load_vxb_volume(path, options.get("density", .22), frame=frame)
        return cls._from_vxb_data(_thicken_ground(data, thicken_ground), *optics, caustics,
                                  caustic_photon_density, **options)

    @classmethod
    def from_vxb_scene(cls, scene, *, thicken_ground=0, caustics=True, caustic_photon_density=None, **options):
        """Create a sparse renderer from an in-memory VxbScene."""
        from .canvas import SparseCanvas

        if options.get("storage") in (None, "auto", "direct" if scene.materials is None else "indexed"):
            canvas = SparseCanvas.from_vxb_scene(scene, density=options.get("density", .22),
                                                 thicken_ground=thicken_ground)
            return cls.from_canvas(canvas, caustics=caustics, caustic_photon_density=caustic_photon_density, **options)
        from .vxb_scene import build_vxb_frame

        data, *optics = build_vxb_frame(scene, options.get("density", .22))
        return cls._from_vxb_data(_thicken_ground(data, thicken_ground), *optics, caustics,
                                  caustic_photon_density, **options)

    @property
    def canvas(self):
        """Return an independently editable snapshot of the current source canvas."""
        if getattr(self, "_canvas", None) is None:
            raise ValueError("This renderer was constructed without an editable canvas")
        return self._canvas._fork()

    @classmethod
    def from_canvas(cls, canvas, *, copy=False, saved_camera=None, caustics=True, caustic_photon_density=None, **options):
        """Borrow the canvas's GPU rows, or render an independent snapshot with copy=True.

        Keep a borrowed canvas unchanged for the lifetime of the scene.
        """
        canvas._require_active()
        if canvas._import_layout is not None and not canvas_layout(canvas).valid_optical_values:
            raise ValueError("Direct optical values must be finite and nonnegative")
        if copy:
            canvas = canvas._fork()
        optics, schema = cls._canvas_materials(canvas, options)
        data = canvas_layout(canvas, compact=not copy and canvas._import_layout is not None)
        if saved_camera is not None:
            data = replace(data, player_pose=renderer_pose(saved_camera))
        scene = cls._from_vxb_data(data, *optics, caustics, caustic_photon_density,
                                   _gpu_values=canvas._store.field, _gpu_schema=schema, **options)
        scene._canvas = canvas
        if scene._caustic_density is not None:
            scene._bake_frame_caustics = (scene._canvas_refraction(data) if data.active_refraction is None
                                          else data.active_refraction)
        return scene

    @staticmethod
    def _canvas_materials(canvas, options):
        if options.get("storage") not in (None, "auto", canvas.mode):
            raise ValueError("Renderer storage must match the canvas mode")
        table = canvas.material_table
        columns, optics = renderer_materials(canvas.fields, table.rows if table else None, options.get("density", .22))
        schema = tuple(columns.get(name, -1) for name in ("r", "g", "b", "density"))
        if (len(canvas.fields), schema) == (1, (-1, -1, -1, 0)) or (
                options.get("gamma", 1.) == 1. and (len(canvas.fields), schema) == (4, (0, 1, 2, 3))):
            schema = None
        return optics, schema

    @classmethod
    def iter_canvas_frames(cls, frames, *, saved_camera=None, caustics=True,
                           caustic_photon_density=None, **options):
        """Consume canvases one at a time. Render each scene before advancing."""
        scene = signature = layout = None
        capacity = dict.fromkeys(("sectors", "nodes", "bricks", "mixed", "uniform"), 0)
        for frame in frames:
            current = frame._store, frame.fields, frame.material_table
            if signature is None:
                signature, (optics, schema) = current, cls._canvas_materials(frame, options)
            elif current != signature:
                raise ValueError("Canvas frames must share a material schema")
            data = canvas_layout(frame, compact=frame._import_layout is not None)
            if frame._store.field is None:
                frame._store.reserve(0)  # Materialize the air row for an empty first frame.
            pool = frame._store.field
            next_layout = id(pool), len(data.entities), data.hierarchy.sizes, data.gpu_rows is not None
            sizes = (len(data.sectors), len(data.hierarchy.nodes), cls._row_count(data),
                     len(data.hierarchy.mixed_origins), len(data.uniform_bricks))
            if next_layout != layout or any(size > limit for size, limit in zip(sizes, capacity.values())):
                capacity = {key: max(size, 2 * limit) if size > limit else limit
                            for size, (key, limit) in zip(sizes, capacity.items())}
                if saved_camera is not None:
                    data = replace(data, player_pose=renderer_pose(saved_camera))
                view = (scene.get_camera_pose(), scene.get_vertical_field_of_view()) if scene else None
                scene = cls._from_vxb_data(data, *optics, caustics, caustic_photon_density,
                                           _frame_capacity=capacity, _gpu_values=pool, _gpu_schema=schema, **options)
                if view is not None:
                    scene.set_camera_pose(view[0])
                    scene.set_vertical_field_of_view(view[1])
                layout = next_layout
            else:
                scene._load_frame(data)
            scene._canvas = frame
            if scene._caustic_density is not None:
                scene._bake_frame_caustics = scene._canvas_refraction(data)
            yield scene
        if scene is None:
            raise ValueError("Expected at least one canvas frame")

    @staticmethod
    def _row_count(data):
        if data.voxel_rows is not None:
            return data.voxel_rows
        if data.blocks is not None:
            return len(data.blocks)
        return len(data.hierarchy.mixed_origins) + len(data.uniform_bricks)

    def _canvas_refraction(self, data):
        ids = data.material_rows if data.material_rows is not None else data.gpu_rows
        if ids is None:
            ids = np.arange(self.brick_count, dtype=np.int32)
        return bool(self._contains_refraction(np.ascontiguousarray(ids)))

    @staticmethod
    def _has_refractive_voxels(data, indices):
        if indices is None:
            return False
        refractive = indices != 1.
        return any(refractive[data.blocks[start:start + 8192]].any()
                   for start in range(0, len(data.blocks), 8192))

    @classmethod
    def _from_vxb_data(cls, data, palette, indices, normals, emission, caustics, photon_density, *,
                       _frame_capacity=None, **options):
        if any(name in options for name in ("materials", "index_of_refraction", "interface_normals", "emission")):
            raise ValueError("VXB supplies material values and optical properties from the file")
        if caustics and options.get("directional_light") is not None and options.get("lighting", True):
            has_refraction = indices is not None
            if _frame_capacity is None:
                if data.blocks is not None:
                    has_refraction = cls._has_refractive_voxels(data, indices)
                elif data.active_refraction is not None:
                    has_refraction = data.active_refraction
            if has_refraction:
                from .caustics import DEFAULT_PHOTON_DENSITY

                options["caustic_photon_density"] = DEFAULT_PHOTON_DENSITY if photon_density is None else photon_density
        return cls(data, materials=palette, index_of_refraction=indices, interface_normals=normals,
                   emission=emission, _frame_capacity=_frame_capacity, **options)

    @classmethod
    def iter_vxb_frames(cls, path, *, start=0, stop=None, caustics=True, caustic_photon_density=None,
                        thicken_ground=0, **options):
        """Yield one reusable scene for VXB frames in [start, stop).

        Storage defaults to the file's mode. An explicit storage mode must match it.
        Consume each frame before advancing. Refresh lighting and caustics after each yield.
        """
        from .vxb import open_vxb_animation

        @contextmanager
        def frames():
            with open_vxb_animation(path) as animation:
                end = animation.frame_count if stop is None else stop
                if not 0 <= start < end <= animation.frame_count:
                    raise ValueError("Invalid VXB animation frame range")
                yield islice(animation.frames, start, end)

        yield from cls._iter_scene_frames(frames, caustics, caustic_photon_density, thicken_ground, options)

    @classmethod
    def iter_scene_frames(cls, frames, *, caustics=True, caustic_photon_density=None, thicken_ground=0, **options):
        """Yield one reusable renderer for an iterable of in-memory VxbScene frames.

        Frame snapshots must share a schema, palette, brick levels, and saved
        camera. Snapshots are retained for capacity planning. Refresh lighting
        and caustics and render each yielded state before advancing.
        """
        snapshots = tuple(frames)
        if not snapshots:
            raise ValueError("Expected at least one scene frame")
        first = snapshots[0]
        for frame in islice(snapshots, 1, None):
            if (frame.fields, frame.materials, frame.brick_sizes, frame.camera) != (
                    first.fields, first.materials, first.brick_sizes, first.camera):
                raise ValueError("Scene frames must share a schema, palette, brick levels, and camera")
        yield from cls._iter_scene_frames(lambda: nullcontext(snapshots), caustics, caustic_photon_density,
                                          thicken_ground, options)

    @classmethod
    def _iter_scene_frames(cls, open_frames, caustics, caustic_photon_density, thicken_ground, options):
        from .vxb_scene import build_vxb_frame, vxb_frame_counts

        storage = options.get("storage")
        if storage not in (None, "auto", "indexed", "direct"):
            raise ValueError("storage must be 'auto', 'indexed', or 'direct'")
        density = options.get("density", .22)
        unmodified = (isinstance(thicken_ground, (int, np.integer))
                      and not isinstance(thicken_ground, bool) and thicken_ground == 0)

        def load_frame(frame):
            data, *optics = build_vxb_frame(frame, density)
            return _thicken_ground(data, thicken_ground), optics

        capacity = dict.fromkeys(("sectors", "nodes", "bricks", "mixed", "uniform"), 0)
        with open_frames() as frames:
            for frame in frames:
                frame_storage = "direct" if frame.materials is None else "indexed"
                if storage not in (None, "auto", frame_storage):
                    raise ValueError(f"Reusable scene frames require {frame_storage} storage")
                if unmodified:
                    sizes = vxb_frame_counts(frame)
                else:
                    data, _ = load_frame(frame)
                    sizes = (len(data.sectors), len(data.hierarchy.nodes), len(data.blocks),
                             len(data.hierarchy.mixed_origins), len(data.uniform_bricks))
                for key, size in zip(capacity, sizes):
                    capacity[key] = max(capacity[key], size)

        with open_frames() as frames:
            scene = None
            for frame in frames:
                data, optics = load_frame(frame)
                if scene is None:
                    scene = cls._from_vxb_data(data, *optics, caustics, caustics_photon_density,
                                               _frame_capacity=capacity, **options)
                else:
                    scene._load_frame(data)
                if scene._caustic_density is not None:
                    scene._bake_frame_caustics = cls._has_refractive_voxels(data, optics[1])
                yield scene

    def __init__(
        self, data: SparseVolumeData, background=(0.2, 0.2, 0.2), camera="overview",
        density=0.22, step_length=1.0, light_step_length=3.0,
        lighting=True, point_lights_pos=None, point_lights_intensity=None,
        materials=None, stop_threshold=0.01, max_steps=None, gamma=1.0,
        directional_light=None, ambient_light=(0.0, 0.0, 0.0), storage="auto",
        index_of_refraction=None, refraction_mode="interface", interface_normals=None, emission=None,
        reflection_environment=None, refractive_shadow_passthrough="auto", caustic_photon_density=None,
        caustic_multiplier=1.0, caustic_dispersion=0.0, caustic_spectral_samples=3,
        interface_normal_neighborhood="3*3*2", *, smoke_density_factor=1., _frame_capacity=None,
        _gpu_values=None, _gpu_schema=None, _gpu_emission=None, _gpu_material_ids=None,
    ):
        """Use voxel units for ray steps and the dense scene's units for point lights.

        A directional light is (direction towards the source in Z-up world axes, RGB intensity).
        Ambient light is a constant RGB intensity added at every occupied voxel.
        smoke_density_factor scales all voxel densities at render time.
        index_of_refraction is an optional 65,536-entry lookup table for indexed storage.
        Entry 0 is the ambient medium, including air outside allocated bricks.
        refraction_mode selects the dense gradient step or discrete interface optics.
        Nonzero Z-up interface_normals override the estimated normal in interface mode.
        interface_normal_neighborhood selects the voxel support for estimated normals.
        emission is an optional 65,536-entry RGB table of linear outgoing radiance.
        reflection_environment optionally adds (sky RGB, sun RGB) to interface reflections.
        refractive_shadow_passthrough blends opaque refractive shadows (0) with ordinary shadows (1).
        Auto uses 0 when caustics are enabled and 1 otherwise.
        It applies to directional lighting when refraction is enabled.
        """
        for name, value in (("step_length", step_length), ("light_step_length", light_step_length)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(density) or density < 0:
            raise ValueError("density must be finite and nonnegative")
        if not np.isfinite(smoke_density_factor) or not 0 <= smoke_density_factor <= np.finfo(np.float32).max:
            raise ValueError("smoke_density_factor must be a finite nonnegative float32")
        validate_gamma(gamma)
        ambient = ambient_light_parameters(ambient_light)
        if not 0 < stop_threshold < 1:
            raise ValueError("stop_threshold must be between 0 and 1")
        self._step = float(step_length)
        self._light_step = float(light_step_length)
        self._stop_threshold = float(stop_threshold)
        self._lighting = bool(lighting)
        self._directional = directional_light is not None
        self._point_lit = not self._directional or point_lights_pos is not None or point_lights_intensity is not None
        self._use_reflection_environment = reflection_environment is not None
        if self._use_reflection_environment:
            if not self._lighting or not self._directional:
                raise ValueError("Interface reflection lighting requires a directional light")
            sky, sun = reflection_environment
            self._reflection_environment = (
                tuple(ambient_light_parameters(sky)), tuple(ambient_light_parameters(sun)),
            )
        if max_steps is not None and (
            not isinstance(max_steps, (int, np.integer)) or not 0 < max_steps <= 2**31 - 1
        ):
            raise ValueError("max_steps must be None or a positive 32-bit integer")
        if refraction_mode not in ("gradient", "interface"):
            raise ValueError("refraction_mode must be 'gradient' or 'interface'")
        normal_stencils = {
            "2*2*2": (2, (1.,)),
            "3*3*2": (3, (1.,)),
            "5*5*4": (5, (.75, .25)),
            "11*11*8": (11, (.4, .3, .2, .1)),
        }
        if interface_normal_neighborhood not in normal_stencils:
            raise ValueError("interface_normal_neighborhood must be '2*2*2', '3*3*2', '5*5*4', or '11*11*8'")
        self._normal_stencil_width, self._normal_pair_weights = normal_stencils[interface_normal_neighborhood]
        self._normal_stencil_layers = 2 * len(self._normal_pair_weights)
        self._refractive = index_of_refraction is not None
        if not np.isfinite(caustic_multiplier) or caustic_multiplier < 0:
            raise ValueError("caustic_multiplier must be finite and nonnegative")
        self._caustic_multiplier = float(caustic_multiplier)
        if not np.isfinite(caustic_dispersion) or caustic_dispersion < 0:
            raise ValueError("caustic_dispersion must be finite and nonnegative")
        self._caustic_dispersion = float(caustic_dispersion)
        if (isinstance(caustic_spectral_samples, bool) or not isinstance(caustic_spectral_samples, (int, np.integer))
                or caustic_spectral_samples < 1):
            raise ValueError("caustic_spectral_samples must be a positive integer")
        self._caustic_spectral_samples = caustic_spectral_samples
        self._caustic_density = caustic_photon_density
        self._bake_frame_caustics = True
        self._frame_capacity = _frame_capacity
        self._mutable_volume = _frame_capacity is not None
        if self._caustic_density is not None:
            if not np.isfinite(self._caustic_density) or self._caustic_density <= 0:
                raise ValueError("caustic_photon_density must be finite and positive")
            if not (self._lighting and self._directional and self._refractive and len(data.entities) == 1):
                raise ValueError("Caustics require one indexed refractive entity and directional lighting")
            self._caustic_entity = data.entities[0]
            self._caustic_uniform_bricks = data.uniform_bricks
        mix = (float(self._caustic_density is None) if refractive_shadow_passthrough == "auto"
               else float(refractive_shadow_passthrough))
        if not 0. <= mix <= 1.:
            raise ValueError("refractive_shadow_passthrough must be auto or a number between 0 and 1")
        self._refractive_shadow_passthrough = mix if self._directional and self._refractive else 1.
        self._interface = self._refractive and refraction_mode == "interface"
        self._has_interface_normals = interface_normals is not None and (self._interface or self._caustic_density is not None)
        self._use_interface_normals = self._interface and self._has_interface_normals
        self._gpu_emission = _gpu_emission
        self._has_gpu_emission = _gpu_emission is not None
        self._gpu_material_ids = _gpu_material_ids
        self._has_gpu_material_ids = _gpu_material_ids is not None
        self._emissive = emission is not None or self._has_gpu_emission
        default_max_steps = REFRACTIVE_MAX_STEPS if self._refractive else 0
        self._max_steps = default_max_steps if max_steps is None else int(max_steps)
        super().__init__(background, smoke_density_factor)
        self._shared_rows = data.gpu_rows is not None
        self._mapped_rows = data.material_rows is not None
        self._init_lookup(data)
        self._has_gpu_schema = _gpu_schema is not None
        if _gpu_values is None:
            self._load_voxels(data.blocks, materials, density, gamma, storage)
        elif materials is not None:
            self._blocks = _gpu_values
            self._direct = False
            self._load_palette(materials, gamma)
        else:
            self._values = _gpu_values
            self._value_channels = _gpu_values.n
            self._direct = True
            self._gray_materials = _gpu_values.n == 1 and _gpu_schema is None
            self._gpu_schema, self._gpu_defaults, self._gpu_gamma = _gpu_schema, (1., 1., 1., density), gamma
        if self._shared_rows:
            self._gpu_row_capacity = _gpu_values.shape[0]
        if emission is not None:
            if self._direct or data.blocks is not None and data.blocks.dtype != np.uint16:
                raise ValueError("Emission requires indexed uint16 material codes")
            emitted = np.asarray(emission, dtype=np.float32)
            if (emitted.shape != (65536, 3) or not np.all(np.isfinite(emitted)) or np.any(emitted < 0.)):
                raise ValueError("Expected one finite, nonnegative RGB emission value per material code")
            self._emission = ti.Vector.field(3, dtype=ti.f32, shape=65536)
            self._emission.from_numpy(np.ascontiguousarray(emitted))
        if self._refractive:
            if self._direct or data.blocks is not None and data.blocks.dtype != np.uint16:
                raise ValueError("Refraction requires indexed uint16 material codes")
            indices = np.asarray(index_of_refraction,dtype=np.float32)
            if indices.shape != (65536,) or not np.all(np.isfinite(indices) & (indices > 0)):
                raise ValueError("Expected a positive finite index of refraction for each material code")
            if self._caustic_density is not None and self._caustic_dispersion:
                spread = 1.7 * self._caustic_dispersion * np.abs(indices.astype(np.float64) - 1.)
                if np.any((indices - spread <= 0.) | (indices + spread > np.finfo(np.float32).max)):
                    raise ValueError("caustic_dispersion produces an out-of-range index of refraction")
            self._ior = ti.field(ti.f32,shape=65536)
            self._ior.from_numpy(indices)
        if self._has_interface_normals:
            normals = np.array(interface_normals, dtype=np.float32)
            if normals.shape != (65536, 3) or not np.all(np.isfinite(normals)):
                raise ValueError("Expected one finite interface normal per material code")
            lengths = np.linalg.norm(normals.astype(np.float64), axis=1)
            present = lengths != 0.
            normals[present] /= lengths[present, None]
            self._interface_normals = ti.Vector.field(3, dtype=ti.f32, shape=65536)
            self._interface_normals.from_numpy(normals)

        self._world_extent = ti.Vector.field(3, dtype=ti.f32, shape=())
        self._world_center = ti.Vector.field(3, dtype=ti.f32, shape=())
        self._set_world_bounds(data)
        light_colors = [ambient[None, :]]
        if self._lighting:
            self._ambient = ti.Vector.field(3, dtype=ti.f32, shape=())
            self._ambient[None] = ambient
        if self._lighting and self._directional:
            direction, intensity = directional_light_parameters(directional_light)
            self._light_direction = ti.Vector.field(3, dtype=ti.f32, shape=())
            self._light_direction[None] = direction
            self._light_color = ti.Vector.field(3, dtype=ti.f32, shape=())
            self._light_color[None] = intensity
            light_colors.append(intensity[None, :])
        if self._lighting and self._point_lit:
            if point_lights_pos is None:
                point_lights_pos = [[0, 0, 5]]
            positions = np.asarray(point_lights_pos, dtype=np.float32)
            if point_lights_intensity is None:
                point_lights_intensity = [[50, 50, 50]]
            intensities = np.asarray(point_lights_intensity, dtype=np.float32)
            if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
                    or positions.shape != intensities.shape or not np.all(np.isfinite(positions))
                    or not np.all(np.isfinite(intensities)) or np.any(intensities < 0)):
                raise ValueError("point lights need matching, finite Nx3 positions and nonnegative intensities")
            self._lights_pos = ti.Vector.field(3, dtype=ti.f32, shape=len(positions))
            self._lights_intensity = ti.Vector.field(3, dtype=ti.f32, shape=len(positions))
            self._lights_pos.from_numpy(np.ascontiguousarray(positions))
            self._lights_intensity.from_numpy(intensities)
            light_colors.append(intensities)
        if self._lighting:
            self._init_light_cache(data, np.concatenate(light_colors))
        self._saved_camera_pose = data.player_pose
        self.set_view(camera)
        self.render = self._make_render()

    def _set_world_bounds(self, data):
        bounds = []
        for entity in data.entities:
            center = (entity.lower + entity.upper) * 0.5
            half = np.abs(entity.rotation) @ ((entity.upper - entity.lower) * 0.5)
            center = entity.position + entity.rotation @ center
            bounds.append((center - half, center + half))
        lower, upper = np.min([pair[0] for pair in bounds], axis=0), np.max([pair[1] for pair in bounds], axis=0)
        self._center = (lower + upper) * 0.5
        extent = upper - lower
        self._scale = float(extent.max())
        self._world_extent[None] = extent
        self._world_center[None] = self._center

    def _load_frame(self, data):
        self._init_lookup(data)
        if data.blocks is not None:
            if self._direct:
                self._upload_direct_voxels(data.blocks)
            else:
                packed = np.ascontiguousarray(data.blocks).view(np.uint32)
                self._blocks.from_numpy(self._pad_rows(packed, "bricks"))
        scale = self._scale
        self._set_world_bounds(data)
        if self._scale != scale:
            self.camera_distance *= scale / self._scale
        if self._lighting:
            self._set_light_layout(data)
        if self._caustic_density is not None:
            self._caustic_entity = data.entities[0]
            self._caustic_uniform_bricks = data.uniform_bricks

    def _capacity(self, kind, count):
        return count if self._frame_capacity is None else self._frame_capacity[kind]

    def _pad_rows(self, values, kind):
        size = self._capacity(kind, len(values)) if kind is not None else len(values)
        if size != len(values):
            padded = np.zeros((size, *values.shape[1:]), dtype=values.dtype)
            padded[:len(values)] = values
            return padded
        return values

    def _set_volume_field(self, name, values, components=None, *, capacity=None):
        values = np.ascontiguousarray(values, dtype=np.float32 if values.dtype.kind == "f" else np.int32)
        values = self._pad_rows(values, capacity)
        field = getattr(self, name, None)
        if field is None:
            setattr(self, name, _upload_lookup_field(values, components))
        else:
            field.from_numpy(values)

    def _init_lookup(self, data):
        self.entity_count = len(data.entities)
        self.sector_count = len(data.sectors)
        self.brick_count = self._row_count(data)
        self._regular_brick_count = self.brick_count - len(data.uniform_bricks)
        self._has_uniform_bricks = bool(data.uniform_bricks)
        self._native_hierarchy = data.hierarchy is not None
        if self._native_hierarchy and self._mutable_volume:
            if not hasattr(self, "_uniform_leaf_start"):
                self._uniform_leaf_start = ti.field(ti.i32, shape=())
            self._uniform_leaf_start[None] = self._regular_brick_count
        self._root_shift = data.hierarchy.sizes[0].bit_length() - 1 if self._native_hierarchy else 7
        if self.sector_count:
            self._set_volume_field("_sectors", data.sectors, 3, capacity="sectors")
        if self._native_hierarchy:
            self._set_volume_field("_hierarchy_nodes", data.hierarchy.nodes, 3, capacity="nodes")
            if not hasattr(self, "_hierarchy_shifts"):
                shifts = np.asarray([size.bit_length() - 1 for size in data.hierarchy.sizes])
                self._hierarchy_shifts = _upload_lookup_field(shifts)
        elif self.sector_count:
            self._brick_ids = _upload_lookup_field(np.asarray(data.brick_ids, dtype=np.int32))
        if self._has_uniform_bricks and not self._native_hierarchy:
            if self.entity_count != 1:
                raise ValueError("Large uniform bricks require a single sparse entity")
            uniform = np.asarray(data.uniform_bricks, dtype=np.int32)
            levels, starts = np.unique(uniform[:, 0], return_index=True)
            ends = np.append(starts[1:], len(uniform))
            self._uniform_ranges = _upload_lookup_field(np.column_stack((levels, starts, ends)), 3)
            self._uniform_coords = _upload_lookup_field(uniform[:, 1:4], 3)
            self._uniform_rows = _upload_lookup_field(uniform[:, 4])
        if self._mapped_rows:
            self._set_volume_field("_material_rows", data.material_rows, capacity="bricks")
        if not hasattr(self, "_positions"):
            self._positions = _upload_lookup_field(np.array([entity.position for entity in data.entities], dtype=np.float32), 3)
            self._rotations = _upload_lookup_field(np.array([entity.rotation for entity in data.entities], dtype=np.float32), (3, 3))
        root_width = 1 << self._root_shift
        self._set_volume_field("_lower", np.array([entity.lower // root_width for entity in data.entities]), 3)
        self._set_volume_field("_upper", np.array([(entity.upper - 1) // root_width + 1 for entity in data.entities]), 3)
        self._set_volume_field("_ranges", np.array([
            [entity.first_sector, entity.end_sector] for entity in data.entities
        ]), 2)

    def set_view(self, camera):
        """Reset to the overview or to the saved player view, when provided."""
        if camera == "overview":
            self._target[None] = self._center
            self.camera_distance = 3
            self.set_camera_phi(0)
            self.set_camera_theta(0)
        elif camera == "saved" and self._saved_camera_pose is not None:
            position, rotation = self._saved_camera_pose
            forward = rotation[:, 2]
            self.camera_distance = 64.0 / self._scale
            self._target[None] = position + 64.0 * forward
            self._set_camera_direction(-forward)
        else:
            raise ValueError("Expected 'overview' or an available 'saved' camera pose")

    def _load_palette(self, palette, gamma, fields=None, packed=None):
        palette = np.asarray(palette, dtype=np.float32)
        if palette.shape not in ((65536, 1), (65536, 4)) or not np.all(np.isfinite(palette)) or np.any(palette < 0):
            raise ValueError("materials must be a finite, nonnegative (65536, 1) density or (65536, 4) RGB-density array")
        channels = palette.shape[1]
        if gamma != 1.0 and channels == 4:
            palette = palette.copy()
            palette[:, :3] = apply_rgb_gamma(palette[:, :3], gamma)
        self._gray_materials = bool(channels == 1 or np.all(palette[:, :3] == palette[:, :1]))
        tree = None
        if fields is None:
            self._materials = ti.Vector.field(channels, ti.f32, shape=65536)
        else:
            self._materials = ti.Vector.field(channels, ti.f32)
            fields.dense(ti.i, 65536).place(self._materials)
            tree = fields.finalize()
            self._blocks.from_numpy(packed)
        self._materials.from_numpy(palette)
        return tree

    def _load_voxels(self, blocks, materials, density, gamma, storage):
        blocks = np.asarray(blocks)
        shape = (self.brick_count, 512)
        indexed_input = blocks.dtype == np.uint16 and blocks.shape == shape
        if storage in (None, "auto"):
            storage = "indexed" if indexed_input else "direct"
        if storage not in ("indexed", "direct"):
            raise ValueError("storage must be 'auto', 'indexed', or 'direct'")
        self._direct = storage == "direct"

        if not indexed_input:
            if not np.issubdtype(blocks.dtype, np.floating) or blocks.shape not in (shape, (*shape, 4)):
                raise ValueError("Expected uint16 indices, float densities, or float RGB-density bricks")
            if materials is not None:
                raise ValueError("Float bricks already contain their own voxel values")
            if not self._direct:
                if not np.all(np.isfinite(blocks)) or np.any(blocks < 0):
                    raise ValueError("Voxel values must be finite and nonnegative")
                density_only = blocks.ndim == 2
                blocks, materials = index_brick_values(blocks)
                if density_only:
                    materials = materials[:, 3:]
                indexed_input = True

        if indexed_input:
            palette = packed_color_materials(density) if materials is None else np.asarray(materials, dtype=np.float32)
            packed = self._pad_rows(np.ascontiguousarray(blocks).view(np.uint32), "bricks")
            fields = ti.FieldsBuilder()
            self._blocks = ti.field(ti.u32)
            fields.dense(ti.ij, packed.shape).place(self._blocks)
            indexed_tree = self._load_palette(palette, gamma, fields, packed)

            if self._direct:
                self._value_channels = self._materials.n
                self._values = value_field(self.brick_count, self._value_channels)
                self._expand_indexed_voxels()
                ti.sync()
                indexed_tree.destroy()
            return

        self._value_channels = blocks.shape[2] if blocks.ndim == 3 else 1
        self._gray_materials = self._value_channels == 1
        self._values = value_field(self._capacity("bricks", self.brick_count), self._value_channels)
        self._direct_gamma = gamma
        self._upload_direct_voxels(blocks)

    def _upload_direct_voxels(self, blocks):
        if blocks.ndim == 2:
            blocks = blocks[..., None]
        for channel in range(self._value_channels):
            values = np.ascontiguousarray(blocks[..., channel], dtype=np.float32)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("Direct voxel values must be finite and nonnegative")
            if channel < self._value_channels - 1:
                values = apply_rgb_gamma(values, self._direct_gamma)
            self._values.get_scalar_field(channel).from_numpy(self._pad_rows(values, "bricks"))

    @ti.kernel
    def _expand_indexed_voxels(self):
        for brick, voxel in self._blocks:
            for offset in ti.static(range(2)):
                index = 2 * voxel + offset
                code = self._block_code(brick, index)
                if code != 0:
                    self._values[brick, index] = self._materials[code]

    def _init_light_cache(self, data, intensities):
        # A scalar still suffices when both the light and the outgoing color are gray.
        self._light_channels = (light_cache_channels(intensities)
                                if self._gray_materials and not self._emissive and self._caustic_density is None
                                else 3)
        self._set_light_layout(data)

    def _set_light_layout(self, data):
        locations = np.full((self._regular_brick_count, 4), -1, dtype=np.int32)
        uniform = np.zeros(self._regular_brick_count, dtype=bool)
        if self._native_hierarchy:
            locations[:, :3] = data.hierarchy.mixed_origins
            locations[:, 3] = 0 if data.hierarchy.mixed_entities is None else data.hierarchy.mixed_entities
        else:
            for entity_id, entity in enumerate(data.entities):
                rows = slice(entity.first_sector, entity.end_sector)
                sector_ids, absolute_bricks = np.nonzero(data.brick_ids[rows] >= 0)
                brick_ids = data.brick_ids[rows][sector_ids, absolute_bricks]
                local = np.column_stack((absolute_bricks & 15, (absolute_bricks >> 4) & 15, absolute_bricks >> 8))
                locations[brick_ids, :3] = data.sectors[rows][sector_ids] * 128 + local * 8
                locations[brick_ids, 3] = entity_id
            if data.uniform_mixed is not None:
                uniform[:] = data.uniform_mixed[:len(uniform)]
            else:
                regular = data.blocks[:self._regular_brick_count]
                for start in range(0, len(regular), 8192):
                    bricks = regular[start:start + 8192]
                    uniform[start:start + len(bricks)] = np.all(bricks == bricks[:, :1],
                                                                axis=tuple(range(1, regular.ndim)))
            uniform &= locations[:, 3] >= 0

        # A nonnegative row addresses the per-voxel cache. A negative row
        # addresses the per-brick cache.
        light_rows = np.zeros(self._gpu_row_capacity if self._shared_rows else self.brick_count, dtype=np.int32)
        shared = np.flatnonzero(uniform)
        light_rows[shared] = -(1 + np.arange(len(shared), dtype=np.int32))
        centers = locations[shared].astype(np.float64)
        centers[:, :3] += 4.
        if self._has_uniform_bricks:
            bricks = np.asarray(data.uniform_bricks, dtype=np.int32)
            width = np.exp2(bricks[:, :1].astype(np.float64))
            native_centers = (bricks[:, 1:4] + .5) * width
            light_rows[bricks[:, 4]] = -(len(shared) + 1 + np.arange(len(bricks), dtype=np.int32))
            centers = np.concatenate((centers, np.column_stack((native_centers, np.zeros(len(bricks))))))
            shared = np.concatenate((shared, bricks[:, 4]))
        self._uniform_light_count = len(centers)
        uniform_capacity = self._capacity("uniform", self._uniform_light_count)
        self._has_uniform_light = uniform_capacity > 0
        if self._has_uniform_light:
            entity_ids = centers[:, 3].astype(np.intp)
            rotations = np.asarray([entity.rotation for entity in data.entities], dtype=np.float32)
            positions = np.asarray([entity.position for entity in data.entities], dtype=np.float32)
            world_centers = np.einsum("nij,nj->ni", rotations[entity_ids], centers[:, :3]) + positions[entity_ids]
            self._set_volume_field("_uniform_light_centers", world_centers, 3, capacity="uniform")
            self._set_volume_field("_uniform_light_bricks", shared, capacity="uniform")
            if not hasattr(self, "_uniform_light_cache"):
                self._uniform_light_cache = ti.Vector.field(self._light_channels, dtype=ti.f32,
                                                            shape=uniform_capacity)

        mixed = np.flatnonzero(~uniform).astype(np.int32)
        self._mixed_light_count = len(mixed)
        mixed_capacity = self._capacity("mixed", self._mixed_light_count)
        self._has_mixed_light = mixed_capacity > 0
        if self._has_mixed_light:
            bricks = data.gpu_rows[mixed] if self._shared_rows else mixed
            light_rows[bricks] = np.arange(self._mixed_light_count, dtype=np.int32)
            if not hasattr(self, "_light_cache"):
                self._light_cache = value_field(mixed_capacity, self._light_channels)
            self._set_volume_field("_brick_locations", locations[mixed], 4, capacity="mixed")
            self._set_volume_field("_mixed_light_bricks", bricks, capacity="mixed")
        if self._has_uniform_light or self._shared_rows:
            self._set_volume_field("_light_rows", light_rows, capacity=None if self._shared_rows else "bricks")

    def update_light(self, *, directional=True, ambient=True, point_lights=None,
                     casts_shadow=None, receives_light=None, accumulate=False):
        """Compute a lighting pass and optionally add it to the radiance cache.

        Boolean point_lights entries follow constructor order. Material masks
        use material IDs 0–65535 and default to True for omitted IDs. Direct
        bricks without a material ID field use ID zero. A fresh pass resets
        the cache and adds material emission once, including for nonreceivers.
        """
        if self._lighting:
            selected = not directional or not ambient or point_lights is not None or accumulate
            masked = casts_shadow is not None or receives_light is not None
            if selected or masked:
                count = self._lights_pos.shape[0] if self._point_lit else 0
                points = np.ones(count, dtype=np.int32) if point_lights is None else np.asarray(point_lights)
                if points.shape != (count,) or np.any((points != 0) & (points != 1)):
                    raise ValueError("Expected one boolean per configured point light")
                if not hasattr(self, "_pass_options"):
                    self._pass_options = ti.Vector.field(4, ti.i32, shape=())
                    self._pass_points = ti.field(ti.i32, shape=max(1, count))
                self._pass_options[None] = (directional, ambient, accumulate, points.any())
                if count:
                    self._pass_points.from_numpy(np.ascontiguousarray(points, dtype=np.int32))
                if masked:
                    masks = np.ones((65536, 2), dtype=np.int32)
                    for column, mask in enumerate((casts_shadow, receives_light)):
                        if mask is not None:
                            mask = np.asarray(mask)
                            if mask.ndim != 1 or len(mask) > 65536 or np.any((mask != 0) & (mask != 1)):
                                raise ValueError("Expected a boolean array of up to 65536 material flags")
                            masks[:len(mask), column] = mask
                    if not hasattr(self, "_pass_materials"):
                        self._pass_materials = ti.Vector.field(2, ti.i32, shape=65536)
                    self._pass_materials.from_numpy(masks)
            # Use short launches for desktop GPUs that enforce a kernel timeout.
            batch_size = 512
            if selected and self._point_lit:
                batch_size = max(1, 4096 // max(8, int(points.sum())))
            for first in range(0, self._mixed_light_count, batch_size):
                self._cache_lighting(first, min(first + batch_size, self._mixed_light_count), selected, masked)
            uniform_batch_size = 8192
            for first in range(0, self._uniform_light_count, uniform_batch_size):
                self._cache_uniform_lighting(first, min(first + uniform_batch_size, self._uniform_light_count),
                                             selected, masked)
            ti.sync()

    def update_caustics(self):
        """Trace and add caustics for the current light. Call after update_light()."""
        if self._caustic_density is not None and self._bake_frame_caustics:
            from .caustics import _caustic_power

            for addresses, power in _caustic_power(
                self, self._caustic_entity, self._caustic_uniform_bricks, -self._light_direction[None].to_numpy(),
                self._caustic_density, self._caustic_dispersion, self._caustic_spectral_samples,
            ):
                if len(power):
                    self._add_caustic_radiance(addresses, power)
            ti.sync()

    @ti.func
    def _outgoing_radiance(self, brick, voxel, albedo, incident):
        radiance = albedo * incident
        if ti.static(self._has_gpu_emission):
            radiance += self._gpu_emission[brick, voxel]
        elif ti.static(self._emissive):
            radiance += self._emission[self._block_code(brick, voxel)]
        return radiance

    @ti.func
    def _lighting_material(self, brick, voxel):
        code = 0
        if ti.static(self._has_gpu_material_ids):
            code = self._gpu_material_ids[brick, voxel]
        elif ti.static(not self._direct):
            code = self._block_code(brick, voxel)
        return code

    @ti.func
    def _casts_shadow(self, brick, voxel, masked: ti.template()):
        casts = True
        if ti.static(masked):
            casts = self._pass_materials[self._lighting_material(brick, voxel)].x != 0
        return casts

    @ti.func
    def _pass_radiance(self, brick, voxel, material, center, selected: ti.template(), masked: ti.template()):
        incident = ti.Vector.zero(ti.f32, 3)
        receives = True
        if ti.static(masked):
            receives = self._pass_materials[self._lighting_material(brick, voxel)].y != 0
        if receives:
            incident = self._sample_light(center, selected, masked)
        radiance = material.xyz * incident
        include_emission = True
        if ti.static(selected):
            include_emission = self._pass_options[None].z == 0
        if include_emission:
            radiance = self._outgoing_radiance(brick, voxel, material.xyz, incident)
        return radiance

    @ti.kernel
    def _cache_lighting(self, first: ti.i32, end: ti.i32, selected: ti.template(), masked: ti.template()):
        for row, voxel in ti.ndrange((first, end), 512):
            location = self._brick_locations[row]
            brick = self._mixed_light_bricks[row]
            material = self._sample_voxel(brick, voxel, True)
            if location.w >= 0 and material.w != 0:
                coordinates = location.xyz + ti.Vector([voxel & 7, (voxel >> 3) & 7, voxel >> 6])
                entity = location.w
                center = self._positions[entity] + self._rotations[entity] @ (ti.cast(coordinates, ti.f32) + 0.5)
                light = self._pass_radiance(brick, voxel, material, center, selected, masked)
                for channel in ti.static(range(self._light_channels)):
                    if ti.static(selected):
                        if self._pass_options[None].z != 0:
                            light[channel] += self._light_cache[row, voxel][channel]
                    self._light_cache[row, voxel][channel] = light[channel]

    @ti.kernel
    def _cache_uniform_lighting(self, first: ti.i32, end: ti.i32, selected: ti.template(), masked: ti.template()):
        for row in range(first, end):
            brick = self._uniform_light_bricks[row]
            material = self._sample_voxel(brick, 0, True)
            light = self._pass_radiance(brick, 0, material, self._uniform_light_centers[row], selected, masked)
            for channel in ti.static(range(self._light_channels)):
                if ti.static(selected):
                    if self._pass_options[None].z != 0:
                        light[channel] += self._uniform_light_cache[row][channel]
                self._uniform_light_cache[row][channel] = light[channel]

    @ti.kernel
    def _add_caustic_radiance(self, addresses: ti.types.ndarray(dtype=ti.i32, ndim=2),
                              power: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
        for hit in range(power.shape[0]):
            brick, voxel = addresses[hit, 0], addresses[hit, 1]
            row = brick
            if ti.static(self._has_uniform_light or self._shared_rows):
                row = self._light_rows[brick]
            albedo = self._sample_voxel(brick, voxel, True).xyz
            radiance = (power[hit] * self._caustic_multiplier) * self._light_color[None] * albedo
            if ti.static(self._has_uniform_light):
                if row < 0:
                    self._uniform_light_cache[-row - 1] += radiance
            if ti.static(self._has_mixed_light):
                if row >= 0:
                    self._light_cache[row, voxel] += radiance

    @ti.kernel
    def _contains_refraction(self, ids: ti.types.ndarray(dtype=ti.i32, ndim=1)) -> ti.i32:
        found = 0
        for row, slot in ti.ndrange(ids.shape[0], 256):
            pair = self._blocks[ids[row], slot]
            if self._ior[ti.cast(pair & ti.u32(65535), ti.i32)] != 1. or self._ior[ti.cast(pair >> 16, ti.i32)] != 1.:
                ti.atomic_or(found, 1)
        return found

    @ti.func
    def _block_code(self, brick, voxel):
        if ti.static(self._mapped_rows):
            brick = self._material_rows[brick]
        pair = self._blocks[brick, voxel >> 1]
        return int((pair >> ((voxel & 1) * 16)) & ti.u32(0xffff))

    @ti.func
    def _sample_voxel(self, brick, voxel, with_color: ti.template()):
        sample = ti.Vector.zero(ti.f32, 4)
        if ti.static(self._direct):
            if ti.static(self._mapped_rows):
                brick = self._material_rows[brick]
            if ti.static(self._has_gpu_schema):
                values = self._values[brick, voxel]
                if (values != 0).any():
                    for c in ti.static(range(4)):
                        if ti.static(with_color or c == 3):
                            column = ti.static(self._gpu_schema[c])
                            sample[c] = self._gpu_defaults[c]
                            if ti.static(column >= 0):
                                sample[c] = ti.bit_cast(values[column], ti.f32)
                            if ti.static(c < 3 and self._gpu_gamma != 1.):
                                sample[c] = sample[c] ** self._gpu_gamma
            elif ti.static(with_color and self._value_channels == 4):
                sample = self._values[brick, voxel]
            else:
                sample.w = self._values[brick, voxel][self._value_channels - 1]
                if ti.static(with_color):
                    sample.xyz = ti.Vector([1.0, 1.0, 1.0])
        else:
            code = self._block_code(brick, voxel)
            if code != 0:
                if ti.static(self._materials.n == 1):
                    sample.w = self._materials[code][0]
                    if ti.static(with_color):
                        sample.xyz = ti.Vector([1., 1., 1.])
                else:
                    sample = self._materials[code]
        sample.w *= self._smoke_density_factor[None]
        return sample

    @ti.func
    def _voxel_radiance(self, brick, index):
        light = ti.Vector([1.0, 1.0, 1.0])
        if ti.static(self._lighting):
            row = brick
            value = ti.Vector.zero(ti.f32, self._light_channels)
            if ti.static(self._has_uniform_light or self._shared_rows):
                row = self._light_rows[brick]
            if ti.static(self._has_uniform_light):
                if row < 0:
                    value = self._uniform_light_cache[-row - 1]
            if ti.static(self._has_mixed_light):
                if row >= 0:
                    value = self._light_cache[row, index]
            if ti.static(self._light_channels == 1):
                light *= value[0]
            else:
                light = value
        return light

    @ti.func
    def _find_coord(self, coords: ti.template(), coord, bounds):
        lo, hi = bounds[0], bounds[1]
        found = -1
        while lo < hi:
            mid = lo + (hi - lo) // 2
            other = coords[mid]
            if (coord == other).all():
                found = mid
                break
            if (other.x < coord.x or
                (other.x == coord.x and (other.y < coord.y or
                 (other.y == coord.y and other.z < coord.z)))):
                lo = mid + 1
            else:
                hi = mid
        return found

    @ti.func
    def _native_brick(self, root, voxel):
        node = root
        brick, index, shift = -1, 0, ti.static(self._root_shift)
        for level in range(self._hierarchy_shifts.shape[0]):
            entry = self._hierarchy_nodes[node]
            if entry.y < 0:
                brick = ~entry.y
                if shift == 3:
                    local = voxel & 7
                    index = local.x + 8 * local.y + 64 * local.z
                break
            child_shift = self._hierarchy_shifts[level + 1]
            ratio = 1 << (shift - child_shift)
            shift = child_shift
            local = (voxel >> shift) & (ratio - 1)
            slot = local.x + ratio * (local.y + ratio * local.z)
            node = -1
            if entry.z == ratio * ratio * ratio:
                node = entry.y + slot
            else:
                lo, hi = entry.y, entry.y + entry.z
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    other = self._hierarchy_nodes[mid].x
                    if slot == other:
                        node = mid
                        break
                    if other < slot:
                        lo = mid + 1
                    else:
                        hi = mid
            if node < 0:
                break
        return brick, index, shift

    @ti.func
    def _lookup(self, origin, direction, t, end, entity, exact_voxel: ti.template() = False,
                forward_voxel: ti.template() = False, interface_step: ti.template() = False):
        rotation = self._rotations[entity]
        position = self._positions[entity]
        local_direction = rotation.transpose() @ direction
        local_origin = rotation.transpose() @ (origin - position)
        p = local_origin + local_direction * t
        lower, upper = self._lower[entity], self._upper[entity]
        root_width = ti.static(1 << self._root_shift)
        voxel_lower = lower * root_width
        relative = p - voxel_lower
        if ti.static(forward_voxel):
            # At a boundary, sample the voxel the ray is about to enter.
            lower_edge = ti.floor(relative)
            relative = lower_edge - ti.cast((relative == lower_edge) & (local_direction < 0), ti.f32)
        elif ti.static(self._interface or exact_voxel):
            relative = ti.floor(relative)
        voxel = voxel_lower + ti.cast(relative, ti.i32)
        sector_cell = voxel >> ti.static(self._root_shift)
        next_sample = t
        brick, index = -1, 0
        leaf_shift = 0
        if (sector_cell >= lower).all() and (sector_cell < upper).all():
            sector = -1
            if ti.static(self.sector_count):
                sector = self._find_coord(self._sectors, sector_cell, self._ranges[entity])
                if sector >= 0:
                    if ti.static(self._native_hierarchy):
                        brick, index, leaf_shift = self._native_brick(sector, voxel)
                        if brick < 0:
                            next_sample += _distance_to_cell_exit(
                                p, local_direction, voxel >> leaf_shift, 1 << leaf_shift,
                            )
                    else:
                        brick_cell = voxel >> 3
                        local_brick = brick_cell - sector_cell * 16
                        brick = self._brick_ids[sector, local_brick.x + 16 * local_brick.y + 256 * local_brick.z]
                        if brick < 0:
                            next_sample += _distance_to_cell_exit(p, local_direction, brick_cell, 8)
                        else:
                            local_voxel = voxel - brick_cell * 8
                            index = local_voxel.x + 8 * local_voxel.y + 64 * local_voxel.z
            if sector < 0:
                if ti.static(self._has_uniform_bricks and not self._native_hierarchy):
                    for level in range(self._uniform_ranges.shape[0]):
                        level_range = self._uniform_ranges[level]
                        coord = voxel >> level_range[0]
                        found = self._find_coord(self._uniform_coords, coord, level_range.yz)
                        if found >= 0:
                            brick = self._uniform_rows[found]
                            break
                if brick < 0:
                    next_sample += _distance_to_cell_exit(p, local_direction, sector_cell, root_width)
        else:
            box_lower = voxel_lower - ti.static(0.0 if self._interface else 1.0)
            entry, exit = intersect_box(local_origin, local_direction, box_lower, upper * (1.0 * root_width), t, end)
            next_sample = end
            if entry < exit:
                next_sample = entry
        span_shift = 0
        if ti.static(interface_step):
            if brick >= 0:
                if ti.static(self._native_hierarchy and self.entity_count == 1 and not self._shared_rows):
                    first_uniform = self._regular_brick_count
                    if ti.static(self._mutable_volume):
                        first_uniform = self._uniform_leaf_start[None]
                    if brick >= first_uniform:
                        span_shift = leaf_shift
                next_sample = self._step
                if span_shift != 0:
                    next_sample = t + _distance_to_cell_exit(p, local_direction, voxel >> span_shift, 1 << span_shift)
        return next_sample, brick, index, voxel, span_shift

    @ti.func
    def _advance(self, t, next_sample, step):
        # Round down to stay on the sample lattice without stepping past the next occupied region.
        return ti.max(1.0, ti.floor((next_sample - t) / step))

    @ti.func
    def _volume_interval(self, origin, direction):
        half_extent = self._world_extent[None] * 0.5
        center = self._world_center[None]
        return intersect_box(origin, direction, center - half_extent, center + half_extent, 0.0, 1e30)

    @ti.func
    def _refractive_shadow(self, origin, direction, end, masked: ti.template(), light_distance):
        blocked, t = False, 0.
        while t <= end and t < light_distance and not blocked:
            next_sample = 1e30
            for entity in range(self.entity_count):
                next_entity, brick, index, voxel, _ = self._lookup(origin, direction, t, 1e30, entity, True)
                if brick >= 0:
                    if (self._casts_shadow(brick, index, masked)
                            and self._ior[self._block_code(brick, index)] != self._ior[0]):
                        blocked = True
                        break
                    rotation = self._rotations[entity].transpose()
                    local_ray = rotation @ direction
                    local_pos = rotation @ (origin - self._positions[entity]) + local_ray * t
                    next_entity = t + _distance_to_cell_exit(local_pos, local_ray, voxel, 1)
                next_sample = ti.min(next_sample, next_entity)
            if next_sample > end:
                break
            next_t = next_sample + INTERFACE_ENTRY_OFFSET
            if next_t <= t:
                break
            t = next_t
        return blocked

    @ti.func
    def _light_transmittance(self, origin, direction, masked: ti.template() = False, light_distance=1e30):
        transmittance, t = 1.0, 0.0
        _, end = self._volume_interval(origin, direction)
        end = ti.min(end, light_distance)
        shadow_weight = 1.
        if ti.static(self._refractive_shadow_passthrough < 1.):
            if self._refractive_shadow(origin, direction, end, masked, light_distance):
                # The opaque endpoint contributes zero direct light at this voxel.
                shadow_weight *= self._refractive_shadow_passthrough
        if shadow_weight == 0.:
            transmittance = 0.
        while t <= end and t < light_distance and transmittance != 0.0:
            remaining = light_distance - t
            sample_t = t
            if t != 0.:
                sample_t += .5 * ti.min(self._light_step, remaining)
            if sample_t > end:
                break
            density, next_sample = 0.0, 1e30
            for entity in range(self.entity_count):
                next_entity_sample, brick, voxel, _, _ = self._lookup(
                    origin, direction, sample_t, 1e30, entity, forward_voxel=True,
                )
                next_sample = ti.min(next_sample, next_entity_sample)
                if brick >= 0 and self._casts_shadow(brick, voxel, masked):
                    density += self._sample_voxel(brick, voxel, False).w
            if next_sample > end:
                break
            step = self._light_step
            next_t = t
            if t == 0.0:
                step = 0.5
                next_t = step
            else:
                next_t += ti.min(self._advance(sample_t, next_sample, step), 2**24) * step
            transmittance *= 1.0 - density * ti.min(step, remaining)
            if next_t <= t:
                break
            t = next_t
        return transmittance * shadow_weight

    @ti.func
    def _sample_refractive_index(self, origin, direction, t, exact_voxel: ti.template() = False):
        ambient_ior = self._ior[0]
        index, next_sample = ambient_ior, 1e30
        for entity in range(self.entity_count):
            next_entity, brick, voxel, _, _ = self._lookup(origin, direction, t, 1e30, entity, exact_voxel)
            next_sample = ti.min(next_sample,next_entity)
            if index == ambient_ior and brick >= 0:
                index = self._ior[self._block_code(brick,voxel)]
        return index, next_sample

    @ti.func
    def _ior_gradient(self, origin, direction, t):
        gradient = ti.Vector.zero(ti.f32, 3)
        next_sample = 1e30
        for neighbor in range(6):
            axis = neighbor // 2
            sign = 1. if neighbor % 2 else -1.
            offset = ti.Vector.zero(ti.f32, 3)
            offset[axis] = sign
            index, next_neighbor = self._sample_refractive_index(origin + offset, direction, t)
            gradient[axis] += .5 * sign * index
            next_sample = ti.min(next_sample, next_neighbor)
        return gradient, next_sample

    @ti.func
    def _ior_at(self, point):
        # At t=0 only the material matters; discard the directional skip distance.
        index, _ = self._sample_refractive_index(point, ti.Vector([1., 1., 1.]), 0., True)
        return index

    @ti.func
    def _interface_face(self, point, direction, entity, voxel, entering, cell_shift):
        rotation = self._rotations[entity]
        local = rotation.transpose() @ (point - self._positions[entity])
        ray = rotation.transpose() @ direction
        distance = -1e30 if entering else 1e30
        axis = 0
        cell_lower = (voxel >> cell_shift) << cell_shift
        planes = cell_lower + ti.cast((ray < 0.) == entering, ti.i32) * (1 << cell_shift)
        for i in ti.static(range(3)):
            if ray[i] != 0.:
                candidate = (planes[i] - local[i]) / ray[i]
                if (entering and candidate > distance) or (not entering and candidate < distance):
                    distance, axis = candidate, i
        face = local + ray * distance
        face[axis] = planes[axis]
        forward = ti.Vector.zero(ti.f32, 3)
        forward[axis] = 1. if ray[axis] > 0. else -1.
        return face, axis, rotation @ forward

    @ti.func
    def _interface_normal_weights(self, coordinate):
        if ti.static(self._normal_stencil_width == 2):
            start = ti.floor(coordinate - .5) + .5
            t = coordinate - start
            return start, ti.Vector([1. - t, t]), ti.Vector([-1., 1.])
        elif ti.static(self._normal_stencil_width == 3):
            center = ti.floor(coordinate) + .5
            t = coordinate - center
            return (center - 1., ti.Vector([.5*(.5-t)**2, .75-t*t, .5*(.5+t)**2]),
                    ti.Vector([t-.5, -2.*t, t+.5]))
        else:
            width = ti.static(self._normal_stencil_width)
            start = ti.floor(coordinate) + .5 - width // 2
            weights = ti.Vector.zero(ti.f32, width)
            derivatives = ti.Vector.zero(ti.f32, width)
            scale = ti.static(3. / width)
            for i in ti.static(range(width)):
                t = (coordinate - (start + i)) * scale
                distance = ti.abs(t)
                if distance < .5:
                    weights[i] = .75 - t * t
                    derivatives[i] = -2. * scale * t
                else:
                    tail = ti.max(0., 1.5 - distance)
                    weights[i] = .5 * tail * tail
                    derivatives[i] = -scale * ti.math.sign(t) * tail
            total = weights.sum()
            weights /= total
            derivatives = (derivatives - weights * derivatives.sum()) / total
            return start, weights, derivatives

    @ti.func
    def _wide_normal_column(self, sample, axis, entity, rotation, position):
        layers = ti.static(self._normal_stencil_layers)
        indices = ti.Vector.zero(ti.f32, layers)
        if ti.static(self._native_hierarchy and self.entity_count == 1):
            # A column of at most eight voxels touches at most two leaf cells.
            first = ti.cast(ti.floor(sample), ti.i32)
            previous_cell = first >> 3
            brick = self._normal_column_brick(first, entity)
            for layer in range(layers):
                voxel = first
                voxel[axis] += layer
                cell = voxel >> 3
                if (cell != previous_cell).any():
                    brick = self._normal_column_brick(voxel, entity)
                    previous_cell = cell
                indices[layer] = self._ior[0]
                if brick >= 0:
                    local = voxel & 7
                    indices[layer] = self._ior[self._block_code(brick, local.x + 8 * local.y + 64 * local.z)]
        else:
            for layer in range(layers):
                point = sample
                point[axis] += layer
                indices[layer] = self._ior_at(position + rotation @ point)
        return indices

    @ti.func
    def _normal_column_brick(self, voxel, entity):
        root_cell = voxel >> ti.static(self._root_shift)
        root = self._find_coord(self._sectors, root_cell, self._ranges[entity])
        brick = -1
        if root >= 0:
            brick, _, _ = self._native_brick(root, voxel)
        return brick

    @ti.func
    def _interface_normal(self, face, axis, entity, forward):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        start_u, wu, du = self._interface_normal_weights(face[u])
        start_v, wv, dv = self._interface_normal_weights(face[v])
        gradient = ti.Vector.zero(ti.f32, 3)
        rotation = self._rotations[entity]
        position = self._positions[entity]
        for i, j in ti.ndrange(self._normal_stencil_width, self._normal_stencil_width):
            sample = ti.Vector.zero(ti.f32, 3)
            sample[u] = start_u + i
            sample[v] = start_v + j
            mean, slope = 0., 0.
            if ti.static(self._normal_stencil_layers > 2):
                pairs = ti.static(len(self._normal_pair_weights))
                sample[axis] = face[axis] - pairs + .5
                column = self._wide_normal_column(sample, axis, entity, rotation, position)
                for pair in ti.static(range(pairs)):
                    weight = ti.static(self._normal_pair_weights[pair])
                    low, high = column[pairs - 1 - pair], column[pairs + pair]
                    mean += (.5 * weight) * (low + high)
                    slope += (weight / (2 * pair + 1)) * (high - low)
            else:
                sample[axis] = face[axis] + .5
                high = self._ior_at(position + rotation @ sample)
                sample[axis] -= 1.
                low = self._ior_at(position + rotation @ sample)
                mean = .5 * (low + high)
                slope = high - low
            gradient[axis] += wu[i] * wv[j] * slope
            gradient[u] += du[i] * wv[j] * mean
            gradient[v] += wu[i] * dv[j] * mean
        normal = forward
        if gradient.norm_sqr() > 1e-12:
            normal = rotation @ gradient.normalized()
        return normal

    @ti.func
    def _refract_voxel_interface(self, point, direction, entity, voxel, before, after, ambient,
                                 previous_code, code, cell_shift=0):
        face, axis, forward = self._interface_face(point, direction, entity, voxel, before == ambient, cell_shift)
        normal = ti.Vector.zero(ti.f32, 3)
        if ti.static(self._has_interface_normals):
            if after != ambient:
                normal = self._interface_normals[code]
            if normal.norm_sqr() == 0. and before != ambient:
                normal = self._interface_normals[previous_code]
        if normal.norm_sqr() == 0.:
            normal = self._interface_normal(face, axis, entity, forward)
        bent, fresnel, reflected, mirror = refract_at_interface(direction, normal, before, after)
        side = -1. if reflected else 1.
        if bent.dot(forward) * side <= 0.:
            bent, fresnel, reflected, mirror = refract_at_interface(direction, forward, before, after)
            side = -1. if reflected else 1.
        origin = self._positions[entity] + self._rotations[entity] @ face
        return origin + forward * (side * INTERFACE_ENTRY_OFFSET), bent, fresnel, reflected, mirror

    @ti.func
    def _volume_scale(self):
        scale = self._scale
        if ti.static(self._mutable_volume):
            scale = self._world_extent[None].max()
        return scale

    @ti.func
    def _sample_light(self, voxel_center, selected: ti.template() = False, masked: ti.template() = False):
        light = ti.Vector([1.0, 1.0, 1.0])
        if ti.static(self._lighting):
            light = self._ambient[None]
            sun = True
            points = True
            if ti.static(selected):
                if self._pass_options[None].y == 0:
                    light = ti.Vector.zero(ti.f32, 3)
                sun = self._pass_options[None].x != 0
                points = self._pass_options[None].w != 0
            if ti.static(self._directional):
                if sun:
                    visibility = self._light_transmittance(voxel_center, self._light_direction[None], masked)
                    light += self._light_color[None] * visibility
            if ti.static(self._point_lit):
                if points:
                    scale = self._volume_scale()
                    pos = (voxel_center - self._world_center[None]) / scale
                    for i in range(self._lights_pos.shape[0]):
                        if ti.static(selected):
                            if self._pass_points[i] == 0:
                                continue
                        offset = self._lights_pos[i] - pos
                        distance_squared = offset.dot(offset)
                        if distance_squared > 0.0:
                            distance = ti.sqrt(distance_squared)
                            visibility = self._light_transmittance(voxel_center, offset / distance, masked,
                                                                   distance * scale)
                            light += self._lights_intensity[i] * (visibility / distance_squared)
        return light

    @ti.func
    def ray_tracing(self, pos, direction):
        scale = self._volume_scale()
        origin = self._target[None] + pos * scale
        if ti.static(not self._interface):
            origin += direction * (ti.max(0.0, (origin - self._world_center[None]).norm() / scale - 0.866025) * scale)
        color = ti.Vector.zero(ti.f32, 3)
        transmittance = 1.0
        entry, end = self._volume_interval(origin, direction)
        index = ti.ceil(entry / self._step)
        previous_steps = 0.
        previous_medium, previous_code, interfaces = 1., 0, 0
        previous_entity, previous_span_shift = 0, 0
        previous_voxel = ti.Vector.zero(ti.i32, 3)
        lower, upper = origin, origin
        if ti.static(self._refractive):
            half_extent = self._world_extent[None] * .5
            lower = self._world_center[None] - half_extent
            upper = self._world_center[None] + half_extent
        if ti.static(self._interface):
            if entry >= end:
                end = -1.
            origin += direction * entry
            index = 0.
            previous_medium = self._ior[0]
        while entry <= end and transmittance >= self._stop_threshold:
            if ti.static(self._max_steps > 0):
                if index + previous_steps >= self._max_steps:
                    break
            t = index * self._step
            if ti.static(self._interface):
                # Probe just ahead of a boundary to select the next sample.
                t = ti.min(INTERFACE_ENTRY_OFFSET, .25 * self._step)
                probe = origin + direction * t
                if (probe < lower).any() or (probe >= upper).any():
                    break
            else:
                if t > end:
                    break
            density, next_sample = 0.0, 1e30
            lit_color = ti.Vector.zero(ti.f32, 3)
            medium = 1.
            medium_code = 0
            medium_entity, medium_span_shift = 0, 0
            medium_voxel = ti.Vector.zero(ti.i32, 3)
            if ti.static(self._refractive):
                medium = self._ior[0]
            for entity in range(self.entity_count):
                next_entity_sample, brick, voxel, coordinates, span_shift = self._lookup(
                    origin, direction, t, 1e30, entity, interface_step=self._interface,
                )
                next_sample = ti.min(next_sample, next_entity_sample)
                if brick >= 0:
                    material = self._sample_voxel(brick, voxel, True)
                    density += material.w
                    code = 0
                    if ti.static(self._refractive):
                        code = self._block_code(brick, voxel)
                    if material.w != 0:
                        radiance = material.xyz
                        if ti.static(self._lighting):
                            radiance = self._voxel_radiance(brick, voxel)
                        else:
                            radiance = self._outgoing_radiance(brick, voxel, material.xyz, ti.Vector([1., 1., 1.]))
                        lit_color += radiance * material.w
                    if ti.static(self._refractive):
                        if medium == self._ior[0]:
                            medium = self._ior[code]
                            if ti.static(self._use_interface_normals):
                                medium_code = code
                            if ti.static(self._interface):
                                medium_entity, medium_voxel = entity, coordinates
                                medium_span_shift = span_shift

            if ti.static(self._interface):
                if crosses_refractive_interface(previous_medium, medium, self._ior[0], density != 0., interfaces):
                    entering = previous_medium == self._ior[0]
                    face_entity, face_voxel = previous_entity, previous_voxel
                    face_shift = previous_span_shift
                    if entering:
                        face_entity, face_voxel = medium_entity, medium_voxel
                        face_shift = medium_span_shift
                    origin, direction, fresnel, reflected, mirror = self._refract_voxel_interface(
                        origin, direction, face_entity, face_voxel, previous_medium, medium,
                        self._ior[0], previous_code, medium_code, face_shift,
                    )
                    interfaces += 1
                    previous_steps += 1.
                    if reflected:
                        continue
                    reflection = self._background[None]
                    if ti.static(self._use_reflection_environment):
                        reflection += ti.Vector(self._reflection_environment[0]) * ti.max(0., mirror.z)
                        alignment = ti.max(0., mirror.dot(self._light_direction[None]))
                        reflection += ti.Vector(self._reflection_environment[1]) * alignment**58
                    color += transmittance * fresnel * reflection
                    transmittance *= 1. - fresnel
                    previous_medium, previous_code = medium, medium_code
                    previous_entity, previous_voxel = medium_entity, medium_voxel
                    previous_span_shift = medium_span_shift
                    continue
                previous_medium = medium
                previous_entity, previous_voxel = medium_entity, medium_voxel
                previous_span_shift = medium_span_shift
                if ti.static(self._use_interface_normals):
                    previous_code = medium_code

            if next_sample > end and ti.static(not self._refractive):
                break
            if ti.static(not self._interface):
                if density != 0:
                    color, transmittance = composite_sample(
                        color, transmittance, lit_color / density, ti.Vector([1.0, 1.0, 1.0]),
                        density * self._step,
                    )
            if ti.static(self._refractive and not self._interface):
                # Only skip space empty for the whole centered-difference stencil.
                gradient, next_optical_sample = self._ior_gradient(origin, direction, t)
                next_sample = ti.min(next_sample, next_optical_sample)
                point = origin + direction * t
                if (point < lower + 1.).any() or (point >= upper - 1.).any():
                    gradient = ti.Vector.zero(ti.f32, 3)
                bent, stop = refract_from_gradient(direction,medium,gradient,self._step)
                if stop:
                    break
                if (bent != direction).any():
                    origin += direction*t
                    direction = bent
                    entry, end = self._volume_interval(origin, direction)
                    previous_steps += index
                    index = 1.
                    continue
            if ti.static(self._interface):
                if next_sample >= 1e30:
                    break
                advance = next_sample
                if density != 0:
                    if ti.static(self._max_steps > 0):
                        advance = ti.min(advance, (self._max_steps - previous_steps) * self._step)
                    # Preserve the full-step coefficient while making partial spans additive.
                    full_transmittance = ti.max(0., 1. - density * self._step)
                    span_transmittance = full_transmittance
                    if advance != self._step:
                        span_transmittance = ti.pow(full_transmittance, advance / self._step)
                    color += (transmittance * (1. - span_transmittance) * full_transmittance
                              * lit_color / density)
                    transmittance *= span_transmittance
                previous_steps += advance / self._step
                origin += direction * advance
            else:
                if next_sample > end:
                    break
                next_index = index + self._advance(t, next_sample, self._step)
                if next_index <= index:
                    break
                index = next_index
        return color + self._background[None] * transmittance
