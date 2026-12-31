import numpy as N
s=lambda n,r:min(r*r/~n)
def G(p):
 x=p[:,:2]*1000;z=p[:,2];h=N.quantile(z,.98);c=N.average(x,0,weights=z**3);t=N.arange(90)*N.pi/90;A=N.array([N.cos(t),N.sin(t)]).T;l=N.ptp(x@A.T,0);H=[]
 for a in N.roll(A,-(l*N.roll(l,45)).argmin(),0)[::2]:
  b=N.array([-a[1],a[0]]);K=N.array([a,b]);u,v=K@(x-c).T
  for j in range(-56,57,7):
   y=abs(v-j);m=(z>.68*h)&(y<15);U=N.sort(u[m]);e=N.r_[0,N.where(N.diff(U)>12)[0]+1,len(U)]
   for i,k in zip(e,e[1:]):
    if k-i<10:continue
    l,r=U[i],U[k-1];w=r-l
    if 2<w<65:
     g=min(l-U[i-1]if i else 40,U[k]-r if k<len(U)else 40);d=(l+r)/2;o=N.array([d,j])@K;q=u[m&(y<10)];n=N.array([(abs(q-t)<3).sum()for t in(l,r)]);D=N.hypot([l,r],j);Q=-s(n,D)
     H.append((Q,(c+o)*.001,a,min(70,w+min(max(16,35-w),2*g-21))*.001,-o*.001))
 for _,x,a,w,o in sorted(H,key=lambda t:t[0])[:48]:
  b=p[:,:2]-x;u=abs(b@a)-w/2;f=z[(abs(b@[-a[1],a[0]])<.013)&(u<.01)&(u>-.001)&(z<.68*h)]
  yield x,a,max(.0012,h*.24,f.max(initial=0)+.001),h,w,o,'patch'
