"""Local source-shape objective used within the shared authored driver.

The approved shape-first geometry combined this source-detail objective with
the native anatomical field in terminal regions. Both are now stages of the
same region-driven driver, never race-specific production alternatives.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from multi_primitive_glb import ProductionGLB
from .ffxiv import _inputs,run
from .production_spec import infer_layers
from .native_bridge import restore_meshes


def fit_model(model_spec, shared_spec, domains, progress=None):
    """Fixed source-detail kernel, always on the same untouched source domain."""
    spec=dict(shared_spec)
    spec.pop("_authored_reference",None)
    spec["source_glb"]=model_spec["source_glb"]
    spec["source_rest_glb"]=model_spec.get("source_rest_glb")or model_spec["source_glb"]
    spec["model_slot"]=model_spec.get("_authored_output_model_slot")or model_spec.get("model_slot")or shared_spec.get("model_slot")
    if shared_spec.get("_authored_reference",{}).get("target_rig_glb") and not spec.get("target_skeleton"):
        spec["target_rig_glb"]=shared_spec["_authored_reference"]["target_rig_glb"]
    spec["collision_query"]="surface"
    spec["steps"]=1000;spec["collision_updates"]=2;spec["adaptive_optimizer"]=False
    spec.pop("lobofit_layers",None);spec.pop("assembly",None)
    source,src,dst=_inputs(spec)
    other=set(source.mesh_names())-set(domains)
    primary=spec["model_slot"]or "Chest"
    layers,assembly,_=infer_layers(source,src.vertices[src.faces],other,set(domains),primary,source_avatar=src)
    spec["lobofit_layers"]=layers
    if assembly:spec["assembly"]=assembly
    with TemporaryDirectory(prefix="authored-local-",dir=Path(spec["source_glb"]).parent) as temp:
        out=Path(temp)/"geometry.npz";spec["output_geometry"]=str(out)
        if progress:progress(f"Source local shape objective: {len(domains)} domains.")
        # This is the LoBoFit source-shape kernel, not production.convert:
        # no native export, no old runtime dispatch or adaptive fallback.
        run(spec,report=None)
        with np.load(out,allow_pickle=False)as arrays:
            positions,_=restore_meshes(source,arrays)
            # The actual approved fit used signed axial source guides for
            # closed hidden returns. This is a region objective in the one
            # authored driver, never a separate same/cross-race solver.
            from .authored_signed_region import refit_signed_guides
            positions,regional=refit_signed_guides(src,dst,arrays,source,positions,progress)
            if regional and progress:progress(f"Signed source regional guides completed: {len(regional)}")
    if set(positions)!=set(domains):raise ValueError("Local source shape domain mismatch")
    return positions


def physical_memory():
    """Conservative total/available physical RAM on each supported OS."""
    import os
    try:
        import psutil
        m=psutil.virtual_memory();return int(m.total),int(m.available)
    except (ImportError,OSError):pass
    try:
        page=os.sysconf('SC_PAGE_SIZE')
        return os.sysconf('SC_PHYS_PAGES')*page,os.sysconf('SC_AVPHYS_PAGES')*page
    except (AttributeError,OSError,ValueError):pass
    if os.name=='nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(name,ctypes.c_uint64)for name in ('total','available','total_page','available_page','total_virtual','available_virtual','extended_virtual')]
        status=MemoryStatus();status.length=ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total),int(status.available)
    return 0,0


def local_worker_budget(cpus,total,available):
    """Reserve memory for the game and other apps; only scheduling changes."""
    GiB=1024**3
    if cpus>=12 and total>=12*GiB and available>=6*GiB:return 3
    if cpus>=6 and total>=6*GiB and available>=4*GiB:return 2
    return 1


def fit_models_parallel(model_specs,shared_spec,models,progress=None):
    """Run independent source-local objectives concurrently on CPU.
    Their results are consumed in original deterministic domain order by the
    shared geometry driver. Low-resource and unavailable process cases use
    the exact same objective serially. Authored terminal pose samples are
    serialized explicitly, then the identical field is rebuilt by a worker.
    """
    import os,sys,json,subprocess
    from concurrent.futures import ThreadPoolExecutor,as_completed
    keys=sorted(models)
    if len(keys)<2:return {k:fit_model(model_specs[k],shared_spec,models[k],progress)for k in keys}
    try:cpus=len(os.sched_getaffinity(0))
    except (AttributeError,OSError):cpus=os.cpu_count()or 2
    memory,available=physical_memory()
    workers=min(len(keys),local_worker_budget(cpus,memory,available))
    if workers<2:
        return {k:fit_model(model_specs[k],shared_spec,models[k],progress)for k in keys}
    wire_spec=dict(shared_spec)
    foot=wire_spec.pop('_authored_foot_pose',None)
    if foot is not None:
        # Preserve exact float64 control samples and smooth field settings.
        # Never approximate a posed terminal or substitute a flat body.
        wire_spec['_authored_foot_pose_report']=foot.report()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    worker=Path(__file__).resolve().parents[1]/'authored_local_worker.py';home=Path(shared_spec['source_glb']).resolve().parent
    if progress:progress(f'Computing {len(keys)} independent source-local objectives on {workers} CPU workers.')
    result={}
    with TemporaryDirectory(prefix='authored-parallel-',dir=home) as directory:
        folder=Path(directory)
        def execute(i,k):
            out=folder/f'{i}.npz';p=folder/f'{i}.json';request={'model_spec':model_specs[k],'shared_spec':wire_spec,'names':sorted(models[k]),'result':str(out)}
            p.write_text(json.dumps(request,allow_nan=False),encoding='utf-8')
            flags=['-I'] if (worker.parents[1]/'packages').is_dir() else []
            subprocess.run([sys.executable,*flags,'-u',str(worker),str(p)],env=env,stdout=subprocess.DEVNULL,check=True,timeout=1500)
            with np.load(out,allow_pickle=False)as z:
                names=list(map(str,z['names']));q={n:z[f'p{i}']for i,n in enumerate(names)}
            if set(q)!=set(models[k])or any(q[n].shape!=models[k][n]['V'].shape or q[n].dtype!=np.float32 or not np.isfinite(q[n]).all()for n in q):raise ValueError('Invalid independent source objective output')
            return q
        with ThreadPoolExecutor(max_workers=workers)as executor:
            futures={executor.submit(execute,i,k):k for i,k in enumerate(keys)}
            for f in as_completed(futures):
                k=futures[f]
                try:result[k]=f.result()
                except (subprocess.SubprocessError,OSError,ValueError,TypeError,KeyError)as exc:
                    if progress:progress(f'Local CPU worker unavailable; retrying the same objective serially: {exc}')
        for k in keys:
            if k not in result:result[k]=fit_model(model_specs[k],shared_spec,models[k],progress)
    return {k:result[k]for k in keys}
