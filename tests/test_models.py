"""The NetVLAD head and the weight-file format; on a GPU also the student, its frozen form and the end-to-end network
of the ablation, on synthetic scans (no data needed)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HAS_NETWORKS = all(importlib.util.find_spec(name) for name in ("litept", "spconv", "utonia", "open3d"))


def synthetic_batch(count: int = 2) -> dict:
    """Input batch of ``count`` synthetic scans: a ground plane and a few walls with noise, on the GPU."""
    from gold.datasets.frames import batch_frames, to_device
    from gold.features.invariant import invariant_features, model_input
    from gold.geometry.voxel_grid import voxelize
    frames = []
    for seed in range(count):
        rng = np.random.default_rng(seed)
        ground = np.c_[rng.uniform(-20, 20, (6000, 2)), rng.normal(-1.7, 0.02, 6000)]
        wall = np.c_[rng.uniform(-20, 20, 3000), rng.normal(8.0, 0.02, 3000), rng.uniform(-1.7, 3.0, 3000)]
        xyz = np.concatenate([ground, wall, wall[:, [1, 0, 2]]]).astype(np.float32)
        sample = voxelize(xyz, model_input(invariant_features(xyz).cpu().numpy()), np.arange(len(xyz)), seed=seed)
        frames.append({key: sample[key] for key in ("coord", "grid_coord", "feat")})
    return to_device(batch_frames(frames))


@unittest.skipUnless(HAS_NETWORKS, "needs LitePT, spconv, Utonia and Open3D")
class HeadTest(unittest.TestCase):
    def test_descriptors_and_plain_local_features(self):
        from gold.models.head import NetVLADHead, global_descriptors, plain_local_features
        torch.manual_seed(0)
        head = NetVLADHead().eval()
        scans = [torch.randn(300, 72), torch.randn(200, 72)]
        with torch.no_grad():
            descriptors = global_descriptors(head, scans)
            local = plain_local_features(head, scans[0])
        self.assertEqual((descriptors.dtype, tuple(descriptors.shape)), (torch.float32, (2, 256)))
        self.assertEqual((local.dtype, tuple(local.shape)), (torch.float32, (300, 256)))
        torch.testing.assert_close(descriptors.norm(dim=1), torch.ones(2))
        torch.testing.assert_close(local.norm(dim=1), torch.ones(300))

    def test_weight_file_round_trip(self):
        from gold.models.checkpoints import HEAD, STUDENT, load_checkpoint, load_head, save_checkpoint
        from gold.models.head import NetVLADHead
        head = NetVLADHead(1386)
        config = {"input_dim": 1386, "mlp_dim": 256, "clusters": 64, "descriptor_dim": 256}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.pt"
            save_checkpoint(path, HEAD, head.state_dict(), config)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["head.pt"])
            loaded = load_head(path, device="cpu")
            self.assertFalse(loaded.training)
            for name, tensor in head.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]))
            with self.assertRaises(ValueError):
                load_checkpoint(path, STUDENT)


@unittest.skipUnless(HAS_NETWORKS and torch.cuda.is_available(), "needs LitePT, spconv, Utonia, Open3D and a GPU")
class StudentTest(unittest.TestCase):
    def test_student_and_its_frozen_form(self):
        from gold.models.student import FEATURE_DIM, TEACHER_DIM, FrozenStudent, Student
        batch = synthetic_batch()
        torch.manual_seed(0)
        student = Student().cuda()
        loss_index = torch.arange(0, int(batch["sizes"].sum()), 7, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features, projected = student(batch, loss_index)
        self.assertEqual(tuple(features.shape), (int(batch["sizes"].sum()), FEATURE_DIM))
        self.assertEqual(tuple(projected.shape), (len(loss_index), TEACHER_DIM))

        frozen = FrozenStudent(student.backbone, student.projection).eval()
        self.assertFalse(any(parameter.requires_grad for parameter in frozen.parameters()))
        first, second = frozen(batch), frozen(batch)
        self.assertEqual([len(f) for f in first], batch["sizes"].tolist())
        for a, b in zip(first, second):
            self.assertEqual((a.dtype, a.shape[1]), (torch.float32, FEATURE_DIM))
            self.assertTrue(torch.equal(a, b))     # deterministic within a process
        self.assertEqual(tuple(frozen.project(first[0]).shape), (len(first[0]), TEACHER_DIM))

    def test_end_to_end_network(self):
        from gold.models.end_to_end import EndToEndNetwork
        batch = synthetic_batch()
        torch.manual_seed(0)
        network = EndToEndNetwork().cuda()
        network.set_inference(True)
        with torch.no_grad():
            descriptors = network(batch, 0, 2)
            again = network(batch, 1, 2)
        self.assertEqual(tuple(descriptors.shape), (2, 256))
        torch.testing.assert_close(descriptors.norm(dim=1), torch.ones(2, device="cuda"))
        self.assertEqual(tuple(again.shape), (1, 256))


if __name__ == "__main__":
    unittest.main()
