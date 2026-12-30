"""Private CPU worker for the one shared solver's independent local objective.
No native conversion or export entry point. Parent supplies a prepared
transaction-local request and verifies the exact source vertex domain.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import server_core  # sets packaged scientific dependency and RBODY paths
import numpy as np
from multi_primitive_glb import ProductionGLB
from lobofit.authored_local_shape import fit_model


def main():
    request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));s=request['model_spec'];g=ProductionGLB(s.get('source_rest_glb')or s['source_glb']);domains={n:g.data(n)for n in request['names']}
    shared=request['shared_spec'];foot=shared.pop('_authored_foot_pose_report',None)
    if foot is not None:
        from lobofit.foot_pose import FootPose
        shared['_authored_foot_pose']=FootPose.from_report(foot)
    q=fit_model(s,shared,domains,lambda m:print(f'[LoBoFit local] {m}',file=sys.stderr,flush=True))
    out=Path(request['result']);names=sorted(q);np.savez_compressed(out,names=np.asarray(names),**{f'p{i}':np.asarray(q[n],dtype=np.float32)for i,n in enumerate(names)})

if __name__=='__main__':main()
