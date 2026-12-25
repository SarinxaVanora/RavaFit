def reference_reason(review):
    for name,row in sorted(review['meshes'].items()):
        if row['body_crossing_faces'] or row['inward_vertices']:return f'{name}: anatomical clearance'
        if row['output_self_crossing_faces']>row['source_self_crossing_faces']:return f'{name}: more self-crossing faces than authored source'
    for row in review.get('layer_crossings',[]):
        if not row['original_pairs'] and row['output_pairs']:return 'new contact between previously separate garment layers'
    return None
def eligible_race_context(spec):
    source=spec.get('source_race_code');target=spec.get('target_race_code')
    if not source or not target or str(source).removeprefix('c')!=str(target).removeprefix('c'):return False
    for row in spec.get('slots',[]):
        a=row.get('source_race_code');b=row.get('target_race_code')
        if a and b and str(a).removeprefix('c')!=str(b).removeprefix('c'):return False
    return True
