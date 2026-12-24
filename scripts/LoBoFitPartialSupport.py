"""Exercise mixed-family support planning with actual repository RBODY geometry.

A temporary legs-only RBODY uses an existing authored YAB payload as a
stand-in for a user-imported partial body. No private custom body is needed.
"""
import argparse
from copy import deepcopy
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    sys.path[:0] = [str(runtime/'solver'), str(runtime/'rbody')]
    from lobofit.production_spec import complete_slots
    from rbody_v3_loader import RBodyV3, close_cached_rbodies

    catalogue = str(args.catalogue.resolve())
    with tempfile.TemporaryDirectory(prefix='lobofit-partial-support-') as temp, RBodyV3(catalogue) as lib, ExitStack() as cleanup:
        cleanup.callback(close_cached_rbodies)
        custom = str(Path(temp)/'CustomLegs.rbody')
        race = '0201'
        entry = deepcopy(lib.entry('yab','Legs','Small Watermelon Crushers A'))
        entry['race_payloads'] = [p for p in entry['race_payloads'] if p['race_code']==race]
        entry['id'] = 'fixture.legs'; entry['display_name'] = 'Fixture legs'
        pid = entry['race_payloads'][0]['solver_payload_id']
        with zipfile.ZipFile(custom,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('manifest.json',json.dumps(dict(format='RBODY',version=4)))
            archive.writestr('catalogue.json',json.dumps(dict(bodies=[dict(id='fixture',display_name='Fixture legs only',collection='Custom',slots={'Legs':[entry]})])))
            archive.writestr('payload_index.json',json.dumps({pid:lib.payload_meta(pid)}))
            archive.writestr(f'payloads/{pid}.mdl',lib.raw_mdl(pid))
        def selection(body, variant, path=catalogue):
            return dict(rbody=path,body=body,variant=variant)
        rows = [dict(slot='Legs',source=selection('yab','Small Watermelon Crushers A'),target=selection('fixture','fixture.legs',custom)),
                dict(slot='Feet',source=selection('yab','Default'),target=selection('neolithe','Default'))]
        spec = dict(model_slot='Legs',source_race_code=race,target_race_code=race,slots=rows,
                    support_context=dict(target=[dict(slot='Chest',**selection('neolithe','M'))]))
        original = deepcopy(spec)
        completed = complete_slots(spec)
        assert spec==original, 'Planner must never mutate literal selections'
        by_slot={r['slot']:r for r in completed['slots']}
        assert set(by_slot)=={'Chest','Hands','Legs','Feet'}
        assert by_slot['Legs']['target']['rbody']==custom and by_slot['Legs']['target']['variant']=='fixture.legs'
        assert by_slot['Feet']['target']['variant']=='Default'
        assert not by_slot['Legs'].get('temporary_support') and not by_slot['Feet'].get('temporary_support')
        assert by_slot['Chest']['temporary_support'] and by_slot['Hands']['temporary_support']
        assert by_slot['Chest']['target']['body']=='neolithe'
        assert by_slot['Chest']['target']['variant']==lib.entry('neolithe','Chest','M')['id']
        assert by_slot['Hands']['target']['body']=='neolithe'
        assert by_slot['Chest']['source']['body']=='yab'
        # Existing primary-family completion remains authoritative; explicit
        # context only fills holes in partial families.
        full=deepcopy(spec); full['slots'][0]['target']=selection('yab','Small Watermelon Crushers A')
        assert next(r for r in complete_slots(full)['slots'] if r['slot']=='Chest')['target']['body']=='yab'
        # The selected secondary family also supplies support when the UI has
        # not provided a specific chest variant.
        del spec['support_context']
        assert next(r for r in complete_slots(spec)['slots'] if r['slot']=='Chest')['target']['body']=='neolithe'
        # A custom-only selection without any compatible family must request
        # a fitting body rather than silently picking an unrelated catalogue.
        solo = deepcopy(spec); solo['slots'] = solo['slots'][:1]
        try:
            complete_slots(solo)
        except ValueError as ex:
            assert 'Choose a compatible Chest target body' in str(ex)
        else:
            raise AssertionError('Unselected body family must not be guessed')
        solo['support_context'] = deepcopy(original['support_context'])
        solo_done = {r['slot']:r for r in complete_slots(solo)['slots']}
        assert solo_done['Chest']['target']['variant']==lib.entry('neolithe','Chest','M')['id']
        assert solo_done['Feet']['temporary_support'] and solo_done['Feet']['target']['body']=='neolithe'
        print('LOBOFIT_PARTIAL_BODY_SUPPORT_OK',json.dumps({k:v['target']['body'] for k,v in by_slot.items()},sort_keys=True))


if __name__=='__main__':
    main()
