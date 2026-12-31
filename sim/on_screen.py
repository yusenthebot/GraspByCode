"""Executable extracts of the projection and ranking logic shown in the film."""

import numpy as N


def axes(x):
  t=N.arange(90)[:,None]*N.pi/90
  A=N.exp(t*1j).view('d')
  w=N.ptp(x@A.T,0)
  k=(w*N.roll(w,45)).argmin()
  return N.roll(A,-k,0)[::2]

def rank(P):
  H=[]
  for r,j,n,h,t,g in P:
    q=-min((r*r+j*j)/~n)
    d=min(h/2,h-t)
    H+=(q,len(H),d,g),
  for *_,g in sorted(
    (q/d,q,i,g)
    for q,i,d,g in sorted(H)[:48]
    if d>0
  ): yield g
