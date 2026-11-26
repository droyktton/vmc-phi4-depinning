import numpy as np, glob, re, os, sys
from scipy.ndimage import binary_dilation
base=sys.argv[1]
print('# L lam n  frac_wall_near_edge(<=2)  frac_area_near_edge  <r>_interior  frac_interior_r>0.15  frac_rand  mean_flat_run')
for d in sorted(glob.glob(base+'/L*/v*'), key=lambda s:(int(re.search(r'L(\d+)',s).group(1)), float(s.split('/v')[-1]))):
    L=int(re.search(r'L(\d+)',d).group(1)); lam=d.split('/v')[-1]
    fw=[];fa=[];ri=[];runs=[]
    for f in glob.glob(d+'/criticafield_h*_seed*.bin'):
        s=re.search(r'seed(\d+)',f).group(1)
        rf=f'{d}/criticardis_seed{s}.bin'
        if not os.path.exists(rf): continue
        Ly=int(re.search(r'Ly=(\d+)',open(f'{d}/out_seed{s}.txt').read()).group(1))
        phi=np.fromfile(f,np.float32).reshape(Ly,L); r=np.fromfile(rf,np.float32).reshape(Ly,L)
        pos=phi>0
        wv=np.zeros_like(pos); wv[:-1]=pos[1:]!=pos[:-1]       # wall bonds (y,y+1)
        wh=pos!=np.roll(pos,-1,1)
        w=wv|wh
        yw=np.nonzero(w.any(1))[0]; sl=slice(max(yw.min()-64,0),min(yw.max()+65,Ly))
        e=np.zeros_like(pos); e[:-1]|=r[1:]!=r[:-1]; e[1:]|=r[1:]!=r[:-1]; e|=r!=np.roll(r,1,1); e|=r!=np.roll(r,-1,1)
        en=binary_dilation(e[sl],iterations=2)
        ws=w[sl]
        fw.append(en[ws].mean()); fa.append(en.mean())
        inter=ws&~en; ri.append(r[sl][inter])
        # flat runs: horizontal-wall bonds wv consecutive along x in same row
        rv=wv[sl]&~wh[sl]
        for row in rv:
            if row.any():
                z=np.diff(np.r_[0,row.astype(int),0]); st=np.nonzero(z==1)[0]; en_=np.nonzero(z==-1)[0]; runs+=list(en_-st)
    if not fw: continue
    ri=np.concatenate(ri)
    print(L,lam,len(fw),f'{np.mean(fw):.3f} {np.mean(fa):.3f} {ri.mean():+.3f} {np.mean(ri>0.15):.3f} 0.250 {np.mean(runs):.1f}')
