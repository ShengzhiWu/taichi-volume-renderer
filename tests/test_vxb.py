from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from taichi_volume_renderer import vxb
from taichi_volume_renderer.materials import MaterialField

_FIXTURE = Path(__file__).with_name("fixtures") / "vxb-v2.vxb"


class VxbTest(unittest.TestCase):
    def test_reference_file_and_round_trip(self):
        scene = vxb.load_vxb(_FIXTURE)
        self.assertEqual(scene.brick_sizes, (128, 32, 8))
        self.assertEqual(scene.camera, vxb.CameraPose((1.25, -2., 3.), (0., 0., 0., 1.)))
        self.assertEqual(scene.fields[-1], MaterialField("\u6807\u8bb0", "i32"))
        self.assertEqual(scene.materials[2], (.25, .5, .75, .125, 1.25, True, 12))
        self.assertIs(scene.materials[4][5], False)
        self.assertEqual(scene.bricks, {
            (-1, 0, 0): 1,
            (0, 0, 0): {0: 2, 1: {0: (1, 2, 3, 4) + (0,) * 508}},
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round-trip.vxb"
            vxb.save_vxb(path, scene)
            self.assertEqual(vxb.load_vxb(path), scene)

    def test_variable_index_width_and_no_camera(self):
        fields = (MaterialField("density", "f32"),)
        materials = ((0.,),) + ((.125,),) * 299
        scene = vxb.VxbScene(fields, materials, (128, 8), {
            (1, -1, 0): {4095: (0, 8, 299, 256) * 128},
            (1, 2, 3): 299,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.vxb"
            vxb.save_vxb(path, scene)
            self.assertEqual(vxb.load_vxb(path), scene)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                vxb.load_vxb(path)

    def test_air_only_and_failed_replacement(self):
        fields = (MaterialField("density", "f32"),)
        scene = vxb.VxbScene(fields, ((0.,),), (8,), {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.vxb"
            vxb.save_vxb(path, scene)
            self.assertEqual(vxb.load_vxb(path), scene)
            invalid = vxb.VxbScene(fields, ((0.,), (1.,)), (8,), {(0, 0, 0): (99, 0) * 256})
            with self.assertRaisesRegex(ValueError, "index"):
                vxb.save_vxb(path, invalid)
            self.assertEqual(vxb.load_vxb(path), scene)

    def test_direct_material_rows_without_a_table(self):
        fields = tuple(MaterialField(name, kind) for name, kind in (
            ("density", "f32"), ("use_voxel_face_normal", "bool"), ("region", "i32"),
        ))
        uniform = (.25, True, -2)
        rows = tuple((index / 512, bool(index % 2), index) for index in range(512))
        scene = vxb.VxbScene(fields, None, (128, 8), {(-1, 0, 0): uniform, (0, 0, 0): {0: rows}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.vxb"
            vxb.save_vxb(path, scene)
            self.assertEqual(vxb.load_vxb(path), scene)
            encoded = path.read_bytes()
            self.assertEqual(struct.unpack_from("<4sHBBIHId", encoded), (b"VXB\0", 2, 2, 2, 0, 3, 1, 24.))
            start, = struct.unpack_from("<Q", encoded, len(encoded) - 8)
            self.assertEqual(start, 26 + 2 + sum(3 + len(field.name) for field in fields))
            self.assertEqual(struct.unpack_from("<I", encoded, start), (2,))
            first_entry = len(encoded) - 8 - 2 * 28
            payloads = []
            for entry in (first_entry, first_entry + 28):
                _, _, _, offset, size, raw_size = struct.unpack_from("<3iQII", encoded, entry)
                raw = zlib.decompress(encoded[offset:offset + size], wbits=-15)
                self.assertEqual(len(raw), raw_size)
                payloads.append(raw)
            self.assertEqual(payloads[0], b"\x00" + struct.pack("<fBi", *uniform))
            self.assertEqual(payloads[1], b"\x01" + struct.pack("<II", 1, 0) + b"\x02"
                             + b"".join(struct.pack("<fBi", *row) for row in rows))

    def test_animation_brick_transitions(self):
        fields = (MaterialField("density", "f32"),)
        root, retained = (0, 0, 0), (1, 0, 0)
        for materials, air, stone, water in (
            (((0.,), (.25,), (.5,)), 0, 1, 2),
            (None, (0.,), (.25,), (.5,)),
        ):
            with self.subTest(materials=materials), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "animation.vxb"
                unchanged = {0: stone}
                initial = {root: stone, retained: unchanged}
                mixed = (air, water) + (water,) * 510
                frames = [
                    {root: water, retained: unchanged},
                    {root: {0: mixed, **dict.fromkeys(range(1, 8), water)}, retained: unchanged},
                    {root: {0: water}, retained: unchanged},
                    {root: stone, retained: unchanged},
                    {retained: unchanged},
                    {retained: unchanged},
                ]
                scene = vxb.VxbScene(fields, materials, (16, 8), initial)
                vxb.save_vxb(path, scene, frames=iter(frames), fps=30.)
                self.assertEqual(vxb.load_vxb(path), scene)
                with vxb.open_vxb_animation(path) as animation:
                    self.assertEqual((animation.frame_count, animation.fps), (7, 30.))
                    decoded = list(animation.frames)
                self.assertEqual([frame.bricks for frame in decoded], [initial, *frames])
                self.assertIs(decoded[0].bricks[retained], decoded[-1].bricks[retained])

                encoded = path.read_bytes()
                offsets = struct.unpack_from("<7Q", encoded, len(encoded) - 56)
                self.assertEqual(struct.unpack_from("<I", encoded, offsets[-1]), (0,))
                entry = offsets[3] - 28
                _, _, _, offset, size, _ = struct.unpack_from("<3iQII", encoded, entry)
                raw = zlib.decompress(encoded[offset:offset + size], wbits=-15)
                value = b"\0" if materials else struct.pack("<f", 0.)
                self.assertEqual(raw, b"\x01" + struct.pack("<II", 1, 0) + b"\x03"
                                 + struct.pack("<HH", 1, 0) + value)

    def test_same_material_dense_bricks_keep_their_representation(self):
        fields = (MaterialField("density", "f32"),)
        root, dense_root = (0, 0, 0), (1, 0, 0)
        for materials, stone, water in ((((0.,), (.25,), (.5,)), 1, 2), (None, (.25,), (.5,))):
            with self.subTest(materials=materials), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "dense.vxb"
                dense = (stone,) * 512
                initial = {root: stone, dense_root: {0: dense}}
                uniform_children = dict.fromkeys(range(8), stone)
                frames = [
                    initial | {root: uniform_children},
                    initial | {root: uniform_children | {0: dense}},
                    initial | {root: uniform_children | {0: (water,) + dense[1:]}},
                    initial | {root: uniform_children | {0: dense}},
                    initial | {root: uniform_children},
                    initial,
                ]
                scene = vxb.VxbScene(fields, materials, (16, 8), initial)
                vxb.save_vxb(path, scene, frames=frames)
                self.assertEqual(vxb.load_vxb(path), scene)
                with vxb.open_vxb_animation(path) as animation:
                    self.assertEqual([frame.bricks for frame in animation.frames], [initial, *frames])


if __name__ == "__main__":
    unittest.main()
