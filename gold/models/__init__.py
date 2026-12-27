"""The networks of GOLD and their weight files.

- ``student``: the distilled LitePT-S student and its frozen inference form (Sec. III-A);
- ``teacher``: Utonia, frozen, and its multi-level features (Sec. III-A);
- ``head``: the MLP + NetVLAD head of the global descriptor and the plain local features (Sec. III-B);
- ``end_to_end``: backbone and head trained together, for the "no distillation" ablation (Table V);
- ``checkpoints``: the release's weight files and their loaders;
- ``describe``: the networks over a whole sequence.
"""
from gold.models.checkpoints import load_checkpoint, load_end_to_end, load_frozen_student, load_head, \
    load_shell_pca, load_student, load_vocabulary, save_checkpoint
from gold.models.describe import ScanOutput, describe_sequence, describe_teacher_sequence
from gold.models.end_to_end import EndToEndNetwork
from gold.models.head import NetVLADHead, global_descriptors, plain_local_features
from gold.models.student import FEATURE_DIM, TEACHER_DIM, TEACHER_LEVEL_DIMS, FrozenStudent, Student, \
    set_serialization_shuffle
from gold.models.teacher import NUM_LEVELS, Teacher, TeacherLevels, TeacherScanFrames, normals_toward_sensor, \
    teacher_input

__all__ = ["FEATURE_DIM", "NUM_LEVELS", "TEACHER_DIM", "TEACHER_LEVEL_DIMS", "EndToEndNetwork", "FrozenStudent",
           "NetVLADHead", "ScanOutput", "Student", "Teacher", "TeacherLevels", "TeacherScanFrames",
           "describe_sequence", "describe_teacher_sequence", "global_descriptors", "load_checkpoint",
           "load_end_to_end", "load_frozen_student", "load_head", "load_shell_pca", "load_student",
           "load_vocabulary", "normals_toward_sensor", "plain_local_features", "save_checkpoint",
           "set_serialization_shuffle", "teacher_input"]
