import base64
import unittest

import numpy as np

from customise_mod import _full_preview_meshes


class FullPreviewTests(unittest.TestCase):
    def test_exact_indexed_geometry_retains_uv_and_normal_seams(self):
        # Two authored vertices share position but have different UVs and normals.
        # They must remain distinct, unlike the old spatial clustering path.
        positions=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0]],dtype=np.float32)
        normals=np.array([[0,0,1],[0,0,1],[0,0,1],[0,0,-1]],dtype=np.float32)
        uv=np.array([[0,0],[1,0],[0,1],[2,3]],dtype=np.float32)
        indices=np.array([0,1,2,3,2,1,1,1,1],dtype=np.uint32)
        parsed=dict(positions=positions,normals=normals,uv0=uv,indices=indices,
                    mesh_records=[dict(mesh_index=0,index_offset=0,has_normal=True,has_uv0=True)])
        result=_full_preview_meshes(parsed,[dict(mesh_index=0,part_index=3,local_index_offset=0,index_count=9)])[0]
        self.assertEqual(result['part_index'],3)
        self.assertEqual(result['triangle_count'],2)
        self.assertEqual(result['vertex_count'],4)
        for name,original in [('positions',positions),('normals',normals),('uv0',uv)]:
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(result[name]),dtype='<f4'),original.flatten())
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(result['indices']),dtype='<u4'),indices[:6])

    def test_full_preview_above_previous_triangle_budget(self):
        count=12001
        p=np.arange(count*9,dtype=np.float32).reshape(-1,3)
        idx=np.arange(count*3,dtype=np.uint32)
        parsed=dict(positions=p,normals=np.zeros_like(p),uv0=np.zeros((len(p),2),dtype=np.float32),indices=idx,
                    mesh_records=[dict(mesh_index=0,index_offset=0)])
        result=_full_preview_meshes(parsed,[dict(mesh_index=0,part_index=1,local_index_offset=0,index_count=len(idx))])[0]
        self.assertEqual(result['triangle_count'],count)
        self.assertEqual(result['vertex_count'],len(p))
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(result['indices']),dtype='<u4'),idx)


if __name__=='__main__':
    unittest.main()
