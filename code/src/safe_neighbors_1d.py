#!/usr/bin/env python3
"""Exact 1D periodic neighbor lists, avoiding ASE's bin-index failure."""
import numpy as np
from scipy.spatial import cKDTree
def pairs(atoms,cutoff,self_interaction=False):
    assert list(atoms.pbc)==[False,False,True]
    p=np.asarray(atoms.positions,dtype=np.float64)
    v=np.asarray(atoms.cell[2],dtype=np.float64)
    L=np.linalg.norm(v);assert L>0 and np.isfinite(p).all()
    z=p@(v/L)
    limit=int(np.ceil((np.ptp(z)+cutoff)/L))
    tree=cKDTree(p)
    ii=[];jj=[];ss=[];dd=[]
    for shift in range(-limit,limit+1):
        shifted=p+shift*v
        hits=tree.query_ball_tree(cKDTree(shifted),cutoff)
        i=np.repeat(np.arange(len(p),dtype=np.int64),[len(h) for h in hits])
        j=np.asarray([q for h in hits for q in h],dtype=np.int64)
        d=p[j]+shift*v-p[i]
        keep=np.linalg.norm(d,axis=1)<cutoff
        if not self_interaction and shift==0:keep &= i!=j
        i,j,d=i[keep],j[keep],d[keep]
        s=np.zeros((len(i),3),dtype=np.int64);s[:,2]=shift
        ii.append(i);jj.append(j);ss.append(s);dd.append(d)
    i,j,s,d=map(np.concatenate,(ii,jj,ss,dd))
    order=np.lexsort((s[:,2],j,i))
    return i[order],j[order],s[order],d[order]
def neighbor_list(quantities,atoms,cutoff,self_interaction=False,**kw):
    i,j,s,d=pairs(atoms,cutoff,self_interaction)
    m=dict(i=i,j=j,S=s,D=d,d=np.linalg.norm(d,axis=1))
    ans=tuple(m[k] for k in quantities)
    return ans[0] if len(ans)==1 else ans
class RaceNeighbors:
    def __init__(self,cutoffs,skin=.3,self_interaction=False,bothways=True,**kw):
        assert bothways and np.ptp(cutoffs)==0
        self.cutoff=2*float(cutoffs[0])+2*skin;self.self_interaction=self_interaction
    def update(self,atoms):
        i,j,s,d=pairs(atoms,self.cutoff,self.self_interaction)
        self.j=j;self.s=s;self.ptr=np.searchsorted(i,np.arange(len(atoms)+1))
        return True
    def get_neighbors(self,i):
        a,b=self.ptr[i:i+2];return self.j[a:b],self.s[a:b]

