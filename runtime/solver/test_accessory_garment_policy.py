#!/usr/bin/env python3
from __future__ import annotations

import production_b14 as prod


def test_accessory_paths_are_always_fit_only():
    for suffix, slot in {
        "ear": "Earrings",
        "nek": "Necklace",
        "wrs": "Wrists",
        "rir": "Right Ring",
        "ril": "Left Ring",
    }.items():
        spec = {
            "game_path": f"chara/accessory/a0001/model/c0201a0001_{suffix}.mdl",
            "transplant_target_body": True,
        }
        fit_only, transplant, container_slot = prod._resolve_output_policy(spec, source_contains_body=True)
        assert fit_only is True
        assert transplant is False
        assert container_slot == slot


def test_accessory_body_detection_is_independent_from_output_authority():
    spec = {
        "game_path": "chara/accessory/a0001/model/c0201a0001_wrs.mdl",
        "source_contains_body": True,
        "transplant_target_body": True,
    }
    fit_only, transplant, container_slot = prod._resolve_output_policy(spec, source_contains_body=True)
    assert fit_only is True
    assert transplant is False
    assert container_slot == "Wrists"


def test_normal_equipment_keeps_requested_body_authority():
    spec = {
        "game_path": "chara/equipment/e0001/model/c0201e0001_top.mdl",
        "transplant_target_body": True,
    }
    fit_only, transplant, container_slot = prod._resolve_output_policy(spec, source_contains_body=True)
    assert fit_only is False
    assert transplant is True
    assert container_slot is None



def test_missing_source_body_forces_target_body_omission():
    spec = {
        "game_path": "chara/equipment/e0001/model/c0201e0001_sho.mdl",
        "transplant_target_body": True,
    }
    fit_only, transplant, container_slot = prod._resolve_output_policy(spec, source_contains_body=False)
    assert fit_only is False
    assert transplant is False
    assert container_slot is None

def test_explicit_fit_only_also_protects_non_accessory_solver_sources():
    spec = {
        "game_path": "chara/equipment/e0001/model/c0201e0001_top.mdl",
        "fit_only": True,
        "transplant_target_body": True,
    }
    fit_only, transplant, container_slot = prod._resolve_output_policy(spec, source_contains_body=True)
    assert fit_only is True
    assert transplant is False
    assert container_slot is None


def main():
    test_accessory_paths_are_always_fit_only()
    test_accessory_body_detection_is_independent_from_output_authority()
    test_normal_equipment_keeps_requested_body_authority()
    test_missing_source_body_forces_target_body_omission()
    test_explicit_fit_only_also_protects_non_accessory_solver_sources()
    print("accessory garment policy tests: PASS")


if __name__ == "__main__":
    main()


def test_enclosed_garment_does_not_require_or_transplant_nonexistent_body():
    import pytest
    import numpy as np
    class Model:
        def __init__(self, material):
            self.js={"meshes":[{"name":"mesh 0.0","primitives":[{"material":0}]}],
                     "materials":[{"name":material}]}
        def mesh_names(self):return ["mesh 0.0"]
        def data(self,name):
            return {"material":self.js["materials"][0]["name"], "V":np.eye(3), "F":np.array([[0,1,2]])}
    expected={"/mt_c0201b0001_bibo.mtrl"}
    # An upstream positive hint cannot manufacture a body where the authored model has no skin.
    factory=Model("/mt_c0201e0770_sho_boots.mtrl")
    assert prod._actual_source_body_meshes(factory,expected)==[]
    assert prod._resolve_output_policy(dict(game_path="x_sho.mdl",source_contains_body=True,transplant_target_body=True),False)==(False,False,None)
    assert prod._actual_source_body_meshes(Model("/mt_c0201b0001_bibo.mtrl"),expected)==["mesh 0.0"]
    # Missing actual known skin cannot be reclassified as garment.
    with pytest.raises(ValueError,match="Could not identify"):
        prod._actual_source_body_meshes(Model("/mt_c0201b0001_other.mtrl"),expected)
