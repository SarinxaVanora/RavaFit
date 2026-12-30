"""Outfit-level adapter for the source-anatomy construction proposal.

Do not select by an equipment name or race. A connected low structural
component and native regional support establish the authority. The proposal
is expressed in untouched source vertex domains. The caller still owns the
native export and its source-relative rest/motion acceptance gates.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from .regional_construction import (
    ConstructionUnavailable, Mesh, frame, platform_components,
    propose_terminal_construction,
)


def select_terminal_domain(sources, landmarks):
    """Find a structural terminal domain from geometry, not slot labels."""
    groups=defaultdict(list)
    for key,data in sources.items():
        groups[key[0]].append(key)
    eligible=[]
    for model,keys in groups.items():
        V=np.vstack([sources[k]["V"] for k in keys])
        off=np.r_[0,np.cumsum([len(sources[k]["V"])for k in keys])]
        F=np.vstack([sources[k]["F"]+off[i]for i,k in enumerate(keys)])
        evidence=[]
        for side in ("l","r"):
            ankle,axes,length=frame(landmarks,side)
            ids=V[:,0]*np.sign(ankle[0])>0
            if not ids.any():continue
            local=(V[ids]-ankle)@axes
            # A whole-model terminal construction must lie within the
            # measured native region. A mixed torso/hand domain cannot
            # accidentally become an enclosing terminal structure.
            if local[:,1].max()>length*1.08 or local[:,1].min()>=0:
                evidence=[];break
            floor=platform_components(V,F,ankle,axes)
            if not len(floor):
                evidence=[];break
            evidence.append(float(np.ptp(floor[:,0])*np.ptp(floor[:,2])))
        if evidence:
            eligible.append((sum(evidence),model,keys))
    if len(eligible)!=1:
        raise ConstructionUnavailable(
            f"Expected one geometry-certified terminal domain; found {len(eligible)}")
    _,model,keys=eligible[0]
    return model,keys


def propose_outfit(sources, fitted, source_body, target_body, source_landmarks,
                   target_landmarks, retained_source, *, report=None):
    """Use the shared source construction on the terminal and nearby layers.

    Both dictionaries use native model/mesh keys, with V,F arrays. The fitted
    neighboring part remains unchanged outside the source region.
    """
    model,terminal=select_terminal_domain(sources,source_landmarks)
    primary_vertices=np.vstack([sources[k]["V"] for k in terminal])
    adj_groups=set()
    for key,data in sources.items():
        if key[0]==model:continue
        V=data["V"]
        for side in ("l","r"):
            ankle,axes,length=frame(source_landmarks,side)
            sign=np.sign(ankle[0]);shell=primary_vertices[primary_vertices[:,0]*sign>0]
            v=V[V[:,0]*sign>0]
            if not len(shell) or not len(v):continue
            s=(shell-ankle)@axes;x=(v-ankle)@axes
            # Only models whose actual source surface enters the anatomical
            # neighborhood are candidates. No shorts/stockings/material names.
            lo=s.min(0)-.12*length;hi=s.max(0)+.13*length
            within=((x>=lo)&(x<=hi)).all(1)
            if np.count_nonzero(within)>=3:
                adj_groups.add(key[0]);break
    adjacent=[k for k in sources if k[0] in adj_groups]
    def mesh(k):return Mesh(sources[k]["V"],sources[k]["F"])
    shell,inner,diagnostics=propose_terminal_construction(
        [mesh(k)for k in terminal], [mesh(k)for k in adjacent],
        [fitted[k]["V"]for k in adjacent],source_body,target_body,
        source_landmarks,target_landmarks,retained_source,report=report)
    candidate=dict(zip(terminal,shell))
    candidate.update(zip(adjacent,inner))
    return candidate,diagnostics


