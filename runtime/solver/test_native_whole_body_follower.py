import numpy as np
from lobofit.native_whole_body_follower import anatomical_overlap,follower_strength
from lobofit.rig import KeyBonesNames

def test_neighbouring_native_vertebrae_are_not_unrelated_anatomy():
    def one(k):
        a=np.zeros((1,len(KeyBonesNames)));a[0,KeyBonesNames.index(k)]=1;return a
    assert anatomical_overlap(one('Spine1'),one('Spine2'))[0]>.35
    assert anatomical_overlap(one('LeftHand'),one('RightHand'))[0]==0
    assert anatomical_overlap(one('LeftFoot'),one('RightFoot'))[0]==0

def test_certified_original_body_follower_receives_full_target_motion():
    def a(x):return np.array([x])
    assert follower_strength(a(.005),a(.011),a(.0001),a(.060),a(.75),a(.999))[0]==1.
    assert follower_strength(a(.005),a(.011),a(.0001),a(.060),a(.75),a(.2))[0]==0.
    assert follower_strength(a(.005),a(.011),a(.03),a(.060),a(.75),a(.999))[0]==0.
