# Peierls-Nabarro depinning field of a flat phi^4 wall on the lattice (c=eps0=1), uniform r:
# 0 = phi[i+1]+phi[i-1]-2phi[i] + (1+r)phi - phi^3 + h. Overdamped relaxation; pinned if a static state exists.
import numpy as np, sys
def pinned(r,h,N=60,steps=200000,dt=0.1):
    x=np.arange(N)-N/2+0.5  # wall between sites (stable position for h=0? test both)
    best=None
    for off in (0.0,0.5):
        p=np.sqrt(1+r)*np.tanh((x+off)*np.sqrt((1+r)/2))
        for k in range(steps):
            lap=np.empty(N); lap[1:-1]=p[2:]+p[:-2]-2*p[1:-1]
            lap[0]=p[1]-p[0]-(p[0]+np.sqrt(1+r))*0  # fixed-ish ends handled below
            f=lap+(1+r)*p-p**3+h
            f[0]=f[-1]=0
            p+=dt*f
            if k%2000==0:
                if np.abs(f).max()<1e-9: return True
                c=np.sum(p<0)  # wall position
                if abs(c-N/2)>5: break
    return False
for r in map(float,sys.argv[1:]):
    lo,hi=0.0,0.05
    for _ in range(14):
        m=(lo+hi)/2
        if pinned(r,m): lo=m
        else: hi=m
    print(r, 2/np.sqrt(1+r), "h_PN=%.5f"%((lo+hi)/2), flush=True)
