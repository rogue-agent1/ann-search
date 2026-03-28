#!/usr/bin/env python3
"""Approximate Nearest Neighbor search (LSH) — zero-dep."""
import random, math
from collections import defaultdict

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def norm(v): return math.sqrt(dot(v,v))
def cosine(a,b):
    d=dot(a,b); na=norm(a); nb=norm(b)
    return d/(na*nb) if na*nb>0 else 0

class LSH:
    def __init__(self, dim, n_tables=10, n_bits=8):
        self.tables=[defaultdict(list) for _ in range(n_tables)]
        self.planes=[[[random.gauss(0,1) for _ in range(dim)] for _ in range(n_bits)] for _ in range(n_tables)]
        self.data=[]
    def _hash(self, v, table_idx):
        bits=tuple(1 if dot(v,p)>0 else 0 for p in self.planes[table_idx])
        return bits
    def add(self, v, label=None):
        idx=len(self.data); self.data.append((v,label))
        for i,table in enumerate(self.tables):
            h=self._hash(v,i); table[h].append(idx)
    def query(self, v, k=5):
        candidates=set()
        for i,table in enumerate(self.tables):
            h=self._hash(v,i); candidates.update(table.get(h,[]))
        scored=[(cosine(v,self.data[c][0]),c) for c in candidates]
        scored.sort(reverse=True)
        return [(self.data[c][1],s) for s,c in scored[:k]]

if __name__=="__main__":
    random.seed(42); dim=50
    lsh=LSH(dim,n_tables=15,n_bits=10)
    vecs=[[random.gauss(0,1) for _ in range(dim)] for _ in range(1000)]
    for i,v in enumerate(vecs): lsh.add(v,f"vec_{i}")
    query=vecs[42]
    results=lsh.query(query,k=5)
    print("Query: vec_42\nNearest neighbors:")
    for label,sim in results: print(f"  {label}: cosine={sim:.3f}")
    # Brute force comparison
    exact=sorted([(cosine(query,v),i) for i,v in enumerate(vecs)],reverse=True)[:5]
    print("\nExact (brute force):")
    for sim,i in exact: print(f"  vec_{i}: cosine={sim:.3f}")
