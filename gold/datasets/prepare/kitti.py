"""KITTI odometry (Geiger et al., CVPR 2012): car with a Velodyne HDL-64E. Sequence 00 is evaluated, 02 validates
the training, 03 to 10 train (08 also validates the settings of the shortlist and of the verifier).

KITTI keeps the layout of its benchmark download (docs/DATASETS.md); this module adds the files of OverlapTransformer,
OverlapNet and SemanticKITTI that the paper used and checks every file:

    <data root>/kitti/sequences/<XX>/velodyne/<%06d>.bin, calib.txt   data_odometry_velodyne.zip, _calib.zip
    <data root>/kitti/poses/<XX>.txt                                  data_odometry_poses.zip
    <data root>/kitti/loop_gt/loop_gt_seq00_0.3overlap_inactive.npz   OverlapTransformer: loops of 00 (evaluation)
    <data root>/kitti/sequences/<XX>/poses.txt                        SemanticKITTI poses (training)
    <data root>/kitti/overlapnet/train_set<XX>.npz                    OverlapNet training pairs (training)

The validation ground truth of the head training on 02 ships with the code (``kitti_02_overlaps.npz``, read by
``gold.datasets.sequence.kitti_validation_overlaps``).
"""
import hashlib
import zipfile
from pathlib import Path

from gold.datasets.prepare.common import save_atomic

EVALUATION, VALIDATION, TRAINING = ("00",), ("02",), ("03", "04", "05", "06", "07", "08", "09", "10")
SEQUENCES = EVALUATION + VALIDATION + TRAINING
EXPECTED_SCANS = {"00": 4541, "02": 4661, "03": 801, "04": 271, "05": 2761, "06": 1101, "07": 1101, "08": 4071,
                  "09": 1591, "10": 1201}

LOOP_GROUND_TRUTH = "loop_gt_seq00_0.3overlap_inactive.npz"
LOOP_GROUND_TRUTH_SHA256 = "19f97b05352ac0eba562c114e027d0c354729d491b42483caed403440daa78da"
# Members train_set<XX>.npz of train_set_from_overlapnet.zip.
PAIRS_SHA256 = {
    "03": "58c2ada76ed203797e083c084ce6ad2ea52a0c5d98c098c238d7005ec3b6727b",
    "04": "17d99381987690d36362389dd4762d98210ef172a9b217832a26cac05938cd75",
    "05": "fa6e0eda8f2eaf58cd203764a99bf9692053539ed5769cea2fa54fd374553910",
    "06": "5df616e976408ab2dd0e93e28f632ea2172520c5f880ebd187d2ee442681ed21",
    "07": "cb126d2c7bc99f1519b68d2fd1c6dad45bb5b6ecaf87750ebebfe5c5f7d0f959",
    "08": "f0677c59642e79bdff3668325055aedf0660e8577f5b33fc72d171bdaad8a5a5",
    "09": "5073787890deddbd2f36fc92fc72b2188fc5c459c4aab04668984c57871609e3",
    "10": "d174abd342003c461d31e190f2c1361aceff086046e832840666288addfa1056",
}
# Members dataset/sequences/<XX>/poses.txt of SemanticKITTI's data_odometry_labels.zip.
SEMANTIC_KITTI_POSES_SHA256 = {
    "02": "499b46f03b1888a9f841d0a9db6f746f92643fa4132922bdc075ebe12953df26",
    "03": "66fc6c9035c5c875e2d9683d5e4e99d76a6fcd0c8f29c74a4e9e11eb6417b773",
    "04": "53a1a846177879fc45fa4105652ba58f02d3a662c16b9b9a6c957f61065d4e25",
    "05": "6db9dcf03a39fe04573d20feb12bdbbada90568ce92ab577db4c44cf8bd24794",
    "06": "920dfeabea456187415e99d07441cc67891bd82ad5b6539c3b7148f08d06f0bf",
    "07": "1356a414544a6cd1c2acbe939275dd561869f4ab4183efde1b8fc9dcecbaccbd",
    "08": "a3542bb46e42048609edd5c88a0a678f972a60b7bf3f592066a19ae05d48c36f",
    "09": "9ae5f75267928f12efe0f116d312ef01b0fe216f9a7238cbb2e1cc598d23e230",
    "10": "cb0d086ee903195e48acb8254d72c8a51fb2ccb8bfb837a3bbdaeaa6faeb4eba",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _install(data: bytes, target: Path, sha256: str, source: str) -> None:
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{source}: not the file the paper used (SHA-256 differs)")
    if target.is_file() and _sha256(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(target, lambda handle: handle.write(data))


def install_loop_ground_truth(kitti: Path, source: Path) -> None:
    """Copies OverlapTransformer's loop ground truth of sequence 00 to ``kitti/loop_gt/``."""
    _install(Path(source).read_bytes(), Path(kitti) / "loop_gt" / LOOP_GROUND_TRUTH, LOOP_GROUND_TRUTH_SHA256,
             str(source))


def install_training_pairs(kitti: Path, archive: Path) -> None:
    """Extracts the OverlapNet training pairs of sequences 03 to 10 to ``kitti/overlapnet/``."""
    with zipfile.ZipFile(archive) as members:
        for sequence, sha256 in PAIRS_SHA256.items():
            name = f"train_set{sequence}.npz"
            _install(members.read(name), Path(kitti) / "overlapnet" / name, sha256, f"{archive}: {name}")


def install_semantic_kitti_poses(kitti: Path, archive: Path) -> None:
    """Extracts the SemanticKITTI poses of sequences 02 to 10 to ``kitti/sequences/<XX>/poses.txt``."""
    with zipfile.ZipFile(archive) as members:
        for sequence, sha256 in SEMANTIC_KITTI_POSES_SHA256.items():
            name = f"dataset/sequences/{sequence}/poses.txt"
            _install(members.read(name), Path(kitti) / "sequences" / sequence / "poses.txt", sha256,
                     f"{archive}: {name}")


def _lines(path: Path) -> int:
    with open(path) as handle:
        return sum(1 for line in handle if line.strip())


def _scans(velodyne: Path) -> tuple[int, int]:
    """Number of scans and number of files that do not hold whole float32 (x, y, z, reflectance) points."""
    if not velodyne.is_dir():
        return 0, 0
    files = list(velodyne.glob("*.bin"))
    return len(files), sum(1 for path in files if path.stat().st_size % 16)


def check(kitti: Path) -> tuple[bool, bool]:
    """Prints the state of every file the paper uses; returns (ready for the evaluation, ready for training)."""
    kitti = Path(kitti)
    print(f"\n{'sequence':<10}{'role':<12}{'scans':>7}{'expected':>10}  {'calib':<9}{'poses':<9}"
          f"{'SemanticKITTI':<15}OverlapNet")
    ready = {"evaluation": True, "training": True}
    for sequence in SEQUENCES:
        role = "evaluation" if sequence in EVALUATION else "validation" if sequence in VALIDATION else "training"
        directory = kitti / "sequences" / sequence
        count, damaged = _scans(directory / "velodyne")
        calib = directory / "calib.txt"
        poses = kitti / "poses" / f"{sequence}.txt"
        semantic = directory / "poses.txt"
        pairs = kitti / "overlapnet" / f"train_set{sequence}.npz"
        status = {
            "scans": count == EXPECTED_SCANS[sequence] and not damaged,
            "calib": calib.is_file() and any(line.startswith("Tr:") for line in open(calib)),
            # The KITTI poses of 00 give the positions of the evaluation; the training uses SemanticKITTI poses and
            # the calibration of 00 for every sequence.
            "poses": poses.is_file() and _lines(poses) == EXPECTED_SCANS[sequence] if sequence == "00" else None,
            "semantic": semantic.is_file() and _sha256(semantic) == SEMANTIC_KITTI_POSES_SHA256[sequence]
            if sequence in SEMANTIC_KITTI_POSES_SHA256 else None,
            "pairs": pairs.is_file() and _sha256(pairs) == PAIRS_SHA256[sequence] if sequence in PAIRS_SHA256 else None,
        }
        needed = [ok for ok in status.values() if ok is not None]
        ready["evaluation" if sequence in EVALUATION else "training"] &= all(needed)
        if sequence == "00":
            ready["training"] &= status["calib"]
        marks = {key: "-" if ok is None else "ok" if ok else "MISSING" for key, ok in status.items()}
        note = "" if status["scans"] else f"   {damaged} damaged scan files" if damaged else "   MISMATCH"
        print(f"{sequence:<10}{role:<12}{count:>7}{EXPECTED_SCANS[sequence]:>10}  {marks['calib']:<9}"
              f"{marks['poses']:<9}{marks['semantic']:<15}{marks['pairs']}{note}")
    loop = kitti / "loop_gt" / LOOP_GROUND_TRUTH
    loop_ok = loop.is_file() and _sha256(loop) == LOOP_GROUND_TRUTH_SHA256
    ready["evaluation"] &= loop_ok
    print(f"loop ground truth of 00: {'ok' if loop_ok else 'MISSING'}")
    print(f"ready for the evaluation on 00: {'yes' if ready['evaluation'] else 'no'}")
    print(f"ready for training (scans of 02-10, calib of 00, SemanticKITTI poses, OverlapNet pairs): "
          f"{'yes' if ready['training'] else 'no'}")
    return ready["evaluation"], ready["training"]
