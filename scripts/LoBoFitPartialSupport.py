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
        # With only the legs selected, missing optional chest/hands/feet
        # do not prevent a fit and no unrelated body family is guessed.
        solo = deepcopy(spec); solo['slots'] = solo['slots'][:1]
        isolated = complete_slots(solo)
        assert [row['slot'] for row in isolated['slots']]==['Legs']
        assert {row['slot'] for row in isolated['omitted_temporary_support']}=={'Chest','Hands','Feet'}
        assert all(row['unavailable']==['target'] for row in isolated['omitted_temporary_support'])
        inverse=deepcopy(solo)
        inverse['slots'][0]['source']=deepcopy(solo['slots'][0]['target'])
        inverse['slots'][0]['target']=deepcopy(solo['slots'][0]['source'])
        isolated_inverse=complete_slots(inverse)
        assert [row['slot'] for row in isolated_inverse['slots']]==['Legs']
        assert all(row['unavailable']==['source'] for row in isolated_inverse['omitted_temporary_support'])
        both=deepcopy(inverse); both['slots'][0]['target']=deepcopy(both['slots'][0]['source'])
        assert all(row['unavailable']==['source','target'] for row in complete_slots(both)['omitted_temporary_support'])
        # Explicitly required selections must still be valid.
        required = deepcopy(solo)
        required['slots'].append(dict(slot='Chest',source=selection('yab','Medium'),target=selection('fixture','fixture.legs',custom)))
        try:
            complete_slots(required)
        except KeyError:
            pass
        else:
            raise AssertionError('Invalid required chest support must not be silently omitted')
        solo['support_context'] = deepcopy(original['support_context'])
        solo_done = {r['slot']:r for r in complete_slots(solo)['slots']}
        assert solo_done['Chest']['target']['variant']==lib.entry('neolithe','Chest','M')['id']
        assert solo_done['Feet']['temporary_support'] and solo_done['Feet']['target']['body']=='neolithe'
        # The same generic behavior applies to chest, hands and feet-only
        # imports; no garment slot is privileged in support completion.
        for slot,name in [('Chest','Medium'),('Hands','Short Nails'),('Feet','Default')]:
            part=deepcopy(lib.entry('yab',slot,name))
            part['race_payloads']=[p for p in part['race_payloads'] if p['race_code']==race]
            payload=part['race_payloads'][0]['solver_payload_id']
            path=str(Path(temp)/f'{slot}.rbody')
            with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('manifest.json',json.dumps(dict(format='RBODY',version=4)))
                archive.writestr('catalogue.json',json.dumps(dict(bodies=[dict(id='fixture',display_name=f'Fixture {slot} only',collection='Custom',slots={slot:[part]})])))
                archive.writestr('payload_index.json',json.dumps({payload:lib.payload_meta(payload)}))
                archive.writestr(f'payloads/{payload}.mdl',lib.raw_mdl(payload))
            isolated_spec=dict(model_slot=slot,source_race_code=race,target_race_code=race,
                               slots=[dict(slot=slot,source=selection('yab',name),target=selection('fixture',name,path))])
            isolated_result=complete_slots(isolated_spec)
            assert [row['slot'] for row in isolated_result['slots']]==[slot]
            assert {row['slot'] for row in isolated_result['omitted_temporary_support']}=={'Chest','Legs','Hands','Feet'}-{slot}
        print('LOBOFIT_PARTIAL_BODY_SUPPORT_OK',json.dumps({k:v['target']['body'] for k,v in by_slot.items()},sort_keys=True))


if __name__=='__main__':
    main()
