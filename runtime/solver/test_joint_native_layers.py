import numpy as np
from lobofit.joint_native_layers import propose_joint_native_layers

def panel(z):
    v=np.array([[-.01,-.01,z],[.01,-.01,z],[-.01,.01,z],[.01,.01,z]],np.float32)
    return dict(V=v,F=np.array([[0,1,2],[1,3,2]]),W=np.ones((4,1)),joint_names=['root'])

def test_clean_joint_layer_is_exact_noop():
    a=('one','a');b=('two','b');source={a:panel(.003),b:panel(0)}
    skin=panel(-.01);body=skin['V'][skin['F']]
    called=[]
    changed,report=propose_joint_native_layers(source,source,{'one':body,'two':body},{'one':body,'two':body},
        accept=lambda p:called.append(p) or True)
    assert changed=={} and report['status']=='no_visible_source_witness' and called==[]

def test_joint_layer_cannot_bypass_caller_authority():
    a=('one','a');b=('two','b');source={a:panel(.003),b:panel(0)}
    fitted={k:dict(v,V=v['V'].copy())for k,v in source.items()}
    fitted[a]['V'][[0,2],2]=-.003
    skin=panel(-.01);body=skin['V'][skin['F']]
    baseline={k:v['V'].copy()for k,v in fitted.items()}
    changed,report=propose_joint_native_layers(source,fitted,{'one':body,'two':body},{'one':body,'two':body},
        accept=lambda _:False,iterations=1)
    assert changed=={} and report['before']>0 and report['status']=='strict_guard_rejected'
    for k in fitted:np.testing.assert_array_equal(fitted[k]['V'],baseline[k])
