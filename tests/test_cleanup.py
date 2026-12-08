import numpy as np
import trimesh

from realsim.scene.cleanup import clean_faces


def test_clean_faces_drops_crumbs_and_stretched_triangles():
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.05))                  # a real object, 10 cm
    crumb = trimesh.creation.box(extents=(0.005, 0.005, 0.005))           # noise, 5 mm
    crumb.apply_translation((0.3, 0, 0))
    smear = trimesh.Trimesh([[0, 0.2, 0], [0.2, 0.2, 0], [0, 0.21, 0.01]], [[0, 1, 2]])   # 20 cm sliver
    m = trimesh.util.concatenate([box, crumb, smear])
    keep = clean_faces(np.asarray(m.vertices), np.asarray(m.faces), np.arange(len(m.faces)), max_edge=0.15)
    assert set(keep.tolist()) == set(range(len(box.faces)))
