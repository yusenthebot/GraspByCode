import numpy as N
def G(p):
	x=p[:,:2]*1e3;z=p.T[2];h=N.quantile(z,.98);c=N.average(x,0,z**3);A=N.exp(N.arange(90)[:,None]*N.pi/90*1j).view('d');l=N.ptp(x@A.T,0);H=[];m=z>.68*h
	for a in N.roll(A,-(l*N.roll(l,45)).argmin(),0)[::2]:
		K=N.array([a,[-a[1],a[0]]]);u,v=K@(x-c).T
		for j in range(-56,57,7):
			y=abs(v-j);U=N.r_[-N.inf,N.sort(u[m&(y<15)]),N.inf];D=N.diff(U);E,=N.where(D>12)
			for(i,k)in zip(E,E[1:]):
				l,b=r=U[[i+1,k]]
				if k-i>9 and 2<(w:=b-l)<65:n=(abs(r-u[m&(y<10),None])<3).sum(0);w=min(70,w+min(max(16,35-w),2*min(D[[i,k]])-21));b=r.mean();o=[b,j]@K;t=max(h*.24,.0012,z[(y<13)&(abs(abs(u-b)-w/2-4.5)<5.5)&(z<.68*h)].max(initial=0)+.001);H+=(-min((r*r+j*j)/~n),len(H),min(h/2,h-t),((c+o)*.001,a,t,h,w*.001,-o*.001,'patch')),
	for(*_,g)in sorted((q/d,q,i,g)for(q,i,d,g)in sorted(H)[:48]if d>0):yield g