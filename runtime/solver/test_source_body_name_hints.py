#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

RUNTIME_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNTIME_ROOT / "b14_frozen" / "scripts"))
import coverage_analysis as coverage


def _row(body: str, variant: str, body_id: str | None = None) -> dict[str, object]:
    return {
        "collection": "Test Bodies",
        "body": body,
        "body_id": body_id or body.casefold().replace("+", "-plus"),
        "variant": variant,
        "variant_id": variant.casefold().replace(" ", "-"),
    }


ROWS = [
    _row("Dionys", "Medium"),
    _row("Dionys", "Large"),
    _row("Muse+", "Medium", "muse-plus"),
    _row("Muse+", "Large", "muse-plus"),
]


def test_selected_option_body_family_is_authoritative_before_geometry():
    narrowed, report, authoritative = coverage._source_hint_candidates(ROWS, {"option": "Dionys Large", "group": "Body", "mod": "Dress"})
    assert [(x["body"], x["variant"]) for x in narrowed] == [("Dionys", "Large")]
    assert report["method"] == "explicit-option-body-family"
    assert authoritative is narrowed[0]


def test_body_family_name_without_variant_keeps_only_that_family_for_geometry():
    narrowed, report, authoritative = coverage._source_hint_candidates(ROWS, {"option": "Dionys", "group": "Body", "mod": "Dress"})
    assert {x["body"] for x in narrowed} == {"Dionys"}
    assert len(narrowed) == 2
    assert report["method"] == "explicit-option-body-family"
    assert authoritative is None


def test_group_body_name_is_used_when_option_has_no_family():
    narrowed, report, authoritative = coverage._source_hint_candidates(ROWS, {"option": "Large", "group": "Muse+ Body", "mod": "Dress"})
    assert [(x["body"], x["variant"]) for x in narrowed] == [("Muse+", "Large")]
    assert report["method"] == "explicit-group-body-family"
    assert authoritative is narrowed[0]


def test_mod_name_is_only_a_fallback():
    narrowed, report, authoritative = coverage._source_hint_candidates(ROWS, {"option": "Default", "group": "Body", "mod": "Dionys Conversion"})
    assert {x["body"] for x in narrowed} == {"Dionys"}
    assert report["method"] == "explicit-mod-body-family"
    assert authoritative is None


def test_no_body_name_does_not_force_a_family():
    narrowed, report, authoritative = coverage._source_hint_candidates(ROWS, {"option": "Default", "group": "Body", "mod": "Pretty Dress"})
    assert len(narrowed) == len(ROWS)
    assert authoritative is None
    assert report.get("used") is False



def test_generic_small_size_does_not_choose_bibo_leg_type_letter():
    rows = [
        _row("Bibo+", "Small Type A", "bibo-plus"),
        _row("Bibo+", "Small Type B", "bibo-plus"),
        _row("Bibo+", "Small Type C", "bibo-plus"),
    ]
    narrowed, report, authoritative = coverage._source_hint_candidates(rows, {"option": "Small", "group": "Bottom Size", "mod": "Dragon"})
    assert {x["variant"] for x in narrowed} == {"Small Type A", "Small Type B", "Small Type C"}
    assert authoritative is None
    assert report.get("authoritative") is False

def main():
    test_selected_option_body_family_is_authoritative_before_geometry()
    test_body_family_name_without_variant_keeps_only_that_family_for_geometry()
    test_group_body_name_is_used_when_option_has_no_family()
    test_mod_name_is_only_a_fallback()
    test_no_body_name_does_not_force_a_family()
    test_generic_small_size_does_not_choose_bibo_leg_type_letter()
    print("source body name hint tests: PASS")


if __name__ == "__main__":
    main()


def test_dotted_crusher_acronym_does_not_choose_gen_c():
    rows=[_row('YAB',f'Small {family} Crushers {letter}','yab') for family in ('Watermelon','Skull') for letter in 'ABC']
    narrowed,report,authoritative=coverage._source_hint_candidates(rows,{'mod':'Duskwing - YAB+','group':'Panties','option':'W.C - Small Butt'})
    assert {x['variant'] for x in narrowed}=={f'Small Watermelon Crushers {letter}' for letter in 'ABC'}
    assert authoritative is None
    narrowed,_,_=coverage._source_hint_candidates(rows,{'mod':'YAB','option':'S.C. Small Gen B'})
    assert {x['variant'] for x in narrowed}=={'Small Skull Crushers B'}


def test_exact_material_vertices_override_misleading_sampled_variant_score():
    import numpy as np
    material='/mt_c0201b0001_bibo.mtrl'
    points=np.array([[i*.001,j*.001,0] for i in range(14) for j in range(14)])
    moved=points.copy();moved[100:,2]+=.004
    def row(name,coords,total):
        return dict(row=_row('YAB',name,'yab'),material_match=True,total=total,
                    ref=dict(V=coords,mesh_records=[dict(material=material,vertex_offset=0,vertex_count=len(coords))]))
    wrong=row('Gen C',moved,.001)
    right=row('Gen A',points,.0011)
    best,proof=coverage._prefer_exact_embedded_variant([dict(material=material,V=points)],[wrong,right],wrong)
    assert best is right and proof['selected_exact_fraction']==1.
    assert proof['original_exact_fraction']<.75
    unrelated=row('Other',points,.0011);unrelated['row']['body_id']='different-family'
    assert coverage._prefer_exact_embedded_variant([dict(material=material,V=points)],[wrong,unrelated],wrong)==(wrong,None)
