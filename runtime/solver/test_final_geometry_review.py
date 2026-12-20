import unittest

import numpy as np

from final_geometry_review import inspect_final_geometry, require_race_clearance

flat = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
blade = np.array([[.2, .2, -.4], [.2, .2, .4], [.8, .2, .4]])
far = np.array([flat + 5.])


class Original:
    def __init__(self, **meshes):
        self.meshes = meshes

    def data(self, name):
        v = self.meshes[name]
        return {"V": v, "F": np.arange(len(v)).reshape(-1, 3)}


class GeometryReviewTests(unittest.TestCase):
    def test_clean_passes(self):
        r = inspect_final_geometry(Original(top=flat), {"top": flat}, far)
        require_race_clearance(r)

    def test_body_crossing_in_face_interior(self):
        r = inspect_final_geometry(Original(top=flat), {"top": flat}, blade[None])
        self.assertEqual(r["meshes"]["top"]["body_crossing_faces"], 1)
        with self.assertRaisesRegex(ValueError, "target body"):
            require_race_clearance(r)

    def test_new_fold_in_clean_mesh(self):
        r = inspect_final_geometry(Original(top=np.vstack([flat, blade+2.])),
                                   {"top": np.vstack([flat, blade])}, far)
        self.assertEqual(r["meshes"]["top"]["output_self_crossing_faces"], 2)
        with self.assertRaisesRegex(ValueError, "self-crossings"):
            require_race_clearance(r)

    def test_authored_contact_is_preserved(self):
        v = np.vstack([flat, blade])
        r = inspect_final_geometry(Original(top=v), {"top": v}, far)
        self.assertEqual(r["meshes"]["top"]["self_crossings"]["added_pairs"], 0)
        require_race_clearance(r)

    def test_existing_contact_does_not_hide_new_location(self):
        source = Original(a=np.vstack([flat, flat+2]), b=np.vstack([blade, blade+4]))
        r = inspect_final_geometry(source, {"a": np.vstack([flat, flat+2]),
                                           "b": np.vstack([blade+4, blade+2])}, far)
        row = r["layer_crossings"][0]
        self.assertEqual((row["added_pairs"], row["removed_pairs"]), (1, 1))

    def test_invalid_geometry_is_not_clear(self):
        with self.assertRaises(ValueError):
            inspect_final_geometry(Original(top=flat), {"top": flat*np.nan}, far)
        with self.assertRaises(ValueError):
            inspect_final_geometry(Original(top=flat), {"top": flat}, far[:0])


if __name__ == "__main__":
    unittest.main()
