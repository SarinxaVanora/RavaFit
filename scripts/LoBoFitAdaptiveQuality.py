"""Compare CPU-adaptive production output to the full reference from untouched inputs."""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline-runtime',type=Path,required=True)
    p.add_argument('--candidate-runtime',type=Path,required=True)
    p.add_argument('--catalogue',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.candidate_runtime.resolve()/'solver'))
    sys.path.insert(0,str(args.candidate_runtime.resolve()/'rbody'))
    from multi_primitive_glb import ProductionGLB
    harness=Path(__file__).with_name('LoBoFitAcceptance.py')
    with tempfile.TemporaryDirectory(prefix='lobofit-adaptive-quality-') as tmp:
        tmp=Path(tmp);reports={};metrics={};models={}
        digests={}
        for label,runtime in [('reference',args.baseline_runtime),('fused_fixed',args.candidate_runtime),('adaptive',args.candidate_runtime)]:
            model=tmp/(label+'.glb');report=tmp/(label+'.json')
            command=[sys.executable,'-u',str(harness),'--runtime',str(runtime),'--catalogue',str(args.catalogue),
                     '--source',str(args.source),'--save-output',str(model),'--save-report',str(report)]
            if label!='adaptive':command.append('--full-reference')
            result=subprocess.run(command,stdout=subprocess.PIPE,text=True,check=True)
            print(result.stdout,end='',flush=True)
            line=next(s for s in result.stdout.splitlines() if s.startswith('LOBOFIT_NEOLITHE_FULL_RPC_OK '))
            metrics[label]=json.loads(line.split(' ',1)[1]);reports[label]=json.loads(report.read_text());models[label]=ProductionGLB(model)
            with model.open('rb') as f:digests[label]=hashlib.file_digest(f,'sha256').hexdigest()
        if digests['reference']!=digests['fused_fixed']:
            raise RuntimeError('Fixed-schedule fused CPU output is not byte-identical to the reference')
        projection=reports['fused_fixed']['solve'].get('cpu_projection',{})
        if projection.get('fused_calls',0)<=0 or projection.get('reference_calls',0):
            raise RuntimeError(f'Fused CPU kernel was not fully exercised: {projection}')
        print('LOBOFIT_FUSED_CPU_EXACT',json.dumps(dict(reference_seconds=metrics['reference']['seconds'],fused_seconds=metrics['fused_fixed']['seconds'],sha256=digests['reference'],projection=projection)),flush=True)
        before=reports['reference']['solve']['geometry_review']['meshes'];after=reports['adaptive']['solve']['geometry_review']['meshes']
        opt=reports['adaptive']['solve'].get('optimization') or []
        executed=sum(level['executed'] for row in opt for level in row.values());maximum=sum(level['maximum'] for row in opt for level in row.values())
        if not reports['adaptive']['solve'].get('adaptive_optimizer') or not maximum:
            raise RuntimeError('Adaptive benchmark did not succeed without a full-reference retry')
        if executed==maximum and digests['adaptive']!=digests['fused_fixed']:
            raise RuntimeError('Unshortened adaptive pass differs from the fused fixed reference')
        differences={}
        for mesh in before:
            a,b=models['reference'].data(mesh),models['adaptive'].data(mesh)
            if not (np.array_equal(a['F'],b['F']) and np.array_equal(a['W'],b['W']) and np.array_equal(a['UV'],b['UV']) and a['material']==b['material']):
                raise RuntimeError(f'{mesh}: authored topology, UV, weights or material changed')
            diff=np.linalg.norm(a['V']-b['V'],axis=1)*1000
            p95=float(np.percentile(diff,95));largest=float(diff.max())
            differences[mesh]=dict(p95_mm=p95,max_mm=largest)
            if p95>.5 or largest>2.0:
                raise RuntimeError(f'{mesh}: adaptive geometry differs beyond tolerance: {differences[mesh]}')
            if after[mesh]['body_crossing_faces'] or after[mesh]['inward_vertices'] or after[mesh]['output_self_crossing_faces']>before[mesh]['output_self_crossing_faces']:
                raise RuntimeError(f'{mesh}: adaptive output worsened clearance/self-contact')
        print('LOBOFIT_ADAPTIVE_QUALITY_OK',json.dumps(dict(reference_seconds=metrics['reference']['seconds'],fused_seconds=metrics['fused_fixed']['seconds'],adaptive_seconds=metrics['adaptive']['seconds'],
             steps_executed=executed,steps_maximum=maximum,differences=differences),sort_keys=True),flush=True)


if __name__=='__main__':main()
