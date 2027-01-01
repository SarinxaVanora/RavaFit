"""Run the actual installed MDL graft against a synthetic importer weld."""
from argparse import ArgumentParser
import importlib.util
from pathlib import Path
import site
import sys
import tempfile

parser=ArgumentParser()
parser.add_argument('--runtime',required=True,type=Path)
args=parser.parse_args()
runtime=args.runtime.resolve()
site.addsitedir(str(runtime/'packages'))
sys.path.insert(0,str(runtime/'packages'))
sys.path.insert(0,str(runtime/'solver'))
import native_body_graft
assert Path(native_body_graft.__file__).resolve()==runtime/'solver/native_body_graft.py'
test_file=Path(__file__).resolve().parents[1]/'runtime/solver/test_native_body_graft.py'
spec=importlib.util.spec_from_file_location('native_graft_fixture',test_file)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix='ravafit-native-graft-probe-') as tmp:
    module.test_native_body_graft_restores_native_morph_indices_after_welding(Path(tmp))
print('PACKAGED_NATIVE_BODY_WELD_AND_MORPH_GRAFT_OK',flush=True)
