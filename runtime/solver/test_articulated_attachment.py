import numpy as np
from scipy.spatial.transform import Rotation
from lobofit import articulated_attachment as attachment


def test_rotational_probes_cover_both_sides_and_all_axes(monkeypatch):
    names=['j_sebo_b','j_kubi']+[b+'_'+s for s in ('l','r')for b in ('j_mune','j_sako','j_ude_a')]
    a,b=object(),object()
    monkeypatch.setattr(attachment,'_rig',lambda g,names:{n:(np.array([0.,1. if g is a else 2.,0.]),[i])for i,n in enumerate(names)})
    rows=attachment.rotational_cases(a,b,names)
    assert len(rows)==94
    for side in ('l','r'):
        for bone in ('j_mune','j_sako','j_ude_a'):
            matrices=[p[0][3]for _,_,p in rows if len(p)==1 and p[0][0]==bone+'_'+side]
            assert len(matrices)==12
            axes=np.array([Rotation.from_matrix(R).as_rotvec()for R in matrices])
            assert all(np.any(axes[:,axis]>0)and np.any(axes[:,axis]<0)for axis in range(3))
    for _,src,dst in rows:
        assert all(p[1][1]==1 for p in src)
        assert all(p[1][1]==2 for p in dst)
        if len(dst)>1:
            assert dst[-1][0]=='j_sebo_b'


def test_non_upper_body_does_not_run_rotational_audit(monkeypatch):
    monkeypatch.setattr(attachment,'rotational_cases',lambda *a: (_ for _ in ()).throw(AssertionError('should not run')))
    p=np.zeros((3,3));f=np.array([[0,1,2]]);w=np.ones((3,1))
    skin={'mesh':{'joint_names':['j_asi_a_l'],'weights':w}}
    assert attachment.refine(None,{'mesh':p},skin,None,(p,f,w),(p,f,w),lambda n:4,[])==({},{})


def test_missing_joint_recipes_are_skipped(monkeypatch):
    monkeypatch.setattr(attachment,'_rig',lambda g,names:{'j_mune_l':(np.zeros(3),[0])} if g==1 else {})
    assert attachment.rotational_cases(1,2,['j_mune_l'])==[]


def test_patch_broad_phase_keeps_all_exact_witnesses():
    from surface_distance import crossed_faces
    rng=np.random.default_rng(16)
    a=rng.normal(size=(36,3,3))*.1
    b=np.concatenate([rng.normal(size=(120,3,3))*.12,rng.normal(size=(100,3,3))*.01+1])
    crop=attachment._crop(b,a)
    assert len(crop)<len(b)
    np.testing.assert_array_equal(attachment._hits(a,b),crossed_faces(a,b))
    c=a+.5
    crop2=attachment._crop(b,a,c)
    for patch in (a,c):
        np.testing.assert_array_equal(crossed_faces(patch,crop2),crossed_faces(patch,b))
