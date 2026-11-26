// Variant Monte Carlo (VMC) solver for the disordered phi^4 depinning model.
//
// Model (arXiv:2306.13415):
//   dphi/dt = c*Laplacian(phi) + eps0*[(1+r(x,y))*phi - phi^3] + h
// with r(x,y) random-bond disorder, uniform in [-Delta,Delta] (Delta ==
// AMPDIS), uncorrelated between AX x AY blocks of sites (1x1 by default),
// on an Lx x Ly grid, periodic in x (or helical, phi(x+Lx,y)=phi(x,y-m),
// imposing a mean tilt m/Lx) and anti-periodic in y (so a single domain
// wall spans the sample). Elementary VMC move: replace
// phi_ij by the root of the cubic steady-state equation (dphi_ij/dt=0)
// closest to its current value, sweeping the lattice with a checkerboard
// decomposition (two-color updates run in parallel on the GPU).
//
// Velocity-driven ensemble (main_vd.cu): the field may also depend on y,
// h(y) = h - H0*(y - y_c), a parabolic well (spring 2*H0) that holds the
// wall near y_c, and the disorder may be shifted by row_offset rows,
// r(x, y + row_offset), a conveyor belt that keeps the wall inside the
// box while it advances through fresh disorder (set_field_gradient,
// shift_rows). With H0 = 0 and row_offset = 0 (the default) the code
// does exactly what it did before. For moving walls the y boundary can
// also be reflecting (set_reflecting_y): a deep trench of the old phase
// that the conveyor brings down to row 0 then no longer couples to the
// top row through the anti-periodic seam.
//
// Voronoi disorder (set_voronoi): r(x,y) is instead constant over the
// Voronoi cells of a Poisson set of nodes of density 1/lambda^2 (lab
// frame, periodic in x), uniform in [-Delta,Delta] per cell; see
// voronoi_disorder. It is tabulated in a cache (rcache) that the
// kernels read; without it (the default) nothing changes.
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/for_each.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/pair.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/swap.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <cassert>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <fstream>
#include <vector>

typedef float REAL;

// y boundary: anti-periodic (1, default: a single wall spans the sample) or
// periodic (0, bubble geometry: a closed domain wall around a disk, see
// System::set_bubble). Read by the update kernels from constant memory.
__constant__ int d_antiperiodic_y = 1;

// model parameters (paper sets eps0=c=1 without loss of generality)
#ifndef AMPDIS
#define AMPDIS	0.2	// disorder strength Delta
#endif
#ifndef CEL
#define CEL	1.0	// elastic constant c
#endif
#ifndef EPSILON0
#define EPSILON0	1.0	// eps0
#endif
#ifndef R0
#define R0	1.0	// bare (undisordered) coefficient of phi
#endif
// r(x,y) is constant over blocks of AX x AY sites (correlated disorder,
// anisotropic for AX != AY); 1x1 is uncorrelated
#ifndef AX
#define AX 1
#endif
#ifndef AY
#define AY 1
#endif

#ifndef TOLVEL
#define TOLVEL 0.0001	// convergence cutoff epsilon on the mean DW velocity
#endif

// safety cap on find_next_metastable's relaxation, in sweeps:
// max(MAXSWEEPS, MAXSWEEPS_PER_L*Lx). A relaxation that hasn't converged
// by then is reported as such (converged()==false), and the bisection
// counts it as depinned. Near h_d relaxations get very long at large L:
// at L=8192 a pinned trial took 8.3e5 sweeps to converge, and a trial
// that hit a 5e5 cap (then counted as pinned) escaped 2.3e5 sweeps
// later. Counting a capped trial as depinned keeps every saved critical
// configuration a confirmed fixed point; h_d can then only come out
// low, and only if a pinned relaxation outlasts the cap. (The original
// cap, 1e8 sweeps, was in practice an unbounded wait.) With the long
// path of --path (kappa=20), 500*Lx was too short: at L=8192 pinned
// trials converged after up to 3.5e6 sweeps, and a trial that hit the
// 4.1e6 cap and was counted as depinned lay below a field where the same
// sample had pinned (h_d ~0.4% low); hence 2000*Lx.
#ifndef MAXSWEEPS
#define MAXSWEEPS 2000000
#endif
#ifndef MAXSWEEPS_PER_L
#define MAXSWEEPS_PER_L 2000
#endif

// convergence cutoff on the largest residual max_i |dphi_i/dt| (local
// criterion, see find_next_metastable); 0 selects the legacy TOLVEL
// criterion on the mean DW velocity
#ifndef TOLRES
#define TOLRES 1e-5
#endif
// ... and, to tell a fixed point from the bottleneck of the saddle-node
// just above h_d (where the wall lingers almost still before escaping),
// no site may move more than CONFIRM_DPHI over CONFIRM_SWEEPS sweeps
#ifndef CONFIRM_SWEEPS
#define CONFIRM_SWEEPS 1000
#endif
#ifndef CONFIRM_DPHI
#define CONFIRM_DPHI 1e-4
#endif

/* counter-based random numbers, used both for the quenched disorder
   r(x,y) and to give every lattice site an independent, reproducible
   pseudo-random stream: http://www.thesalmons.org/john/random123/ */
#include <Random123/philox.h>
#include <Random123/u01.h>
typedef r123::Philox2x32 RNG;

// solves phi^3 + p*phi - q == 0 (Vieta/trigonometric method for the
// depressed cubic); returns 1 root (x1) or 3 roots (x1,x2,x3)
__device__ __host__
int vieta_solver(float p, float q, float &x1, float &x2, float &x3)
{
	float Q=p/3.;
	float R=q/2.;
	float D=Q*Q*Q+R*R;

	if(D>=0.0){
		x1=cbrtf(R+sqrtf(D))+cbrtf(R-sqrtf(D));
		return 1;
	}
	else{
		float theta=acosf(R/sqrtf(-Q*Q*Q));
		float two_sqrt_minus_Q=2*sqrtf(-Q);
		x1=two_sqrt_minus_Q*cosf(theta/3.0);
		x2=two_sqrt_minus_Q*cosf((theta+2.*M_PI)/3.0);
		x3=two_sqrt_minus_Q*cosf((theta+4.*M_PI)/3.0);
		return 3;
	}
}

// quenched random-bond disorder r(x,y), uniform in [-AMPDIS,AMPDIS],
// generated on the fly (no stored array) from a counter-based RNG keyed
// by the site's block (x/AX, y/AY) and the disorder seed, so it is
// deterministic and identical every time the same site is queried. With
// AX=AY=1 the key is the site index x+Lx*y. It doesn't depend on Ly, so
// a taller box holds the same sample.
//
// y is the row in the lab frame (box row + row_offset, >= 0), so the
// index is 64-bit. Its high word, nonzero only beyond 2^32 sites, is
// mixed into the counter's seed word; for the boxes of the
// force-driven runs it is 0 and the key is the same as ever.
__device__
float site_disorder(int x, long y, int Lx, unsigned long disorder_seed)
{
	unsigned long long site_index=(unsigned long long)(x/AX)+(unsigned long long)(Lx/AX)*(unsigned long long)(y/AY);
	uint32_t high=uint32_t(site_index>>32);
	RNG rng;
	RNG::ctr_type c={{}};
	RNG::key_type k={{}};
	c[1]=uint32_t(disorder_seed)^(high*0x9E3779B9u);
	c[0]=uint32_t(site_index);
	k[0]=uint32_t(site_index);
	RNG::ctr_type r = rng(c, k);
	return AMPDIS*(2.0*u01_open_closed_32_53(r[0])-1.0);
}

// Voronoi disorder: the nodes are a Poisson point process of density
// 1/lambda^2 in the lab plane, periodic in x with period Lx, and r is
// uniform in [-AMPDIS,AMPDIS] per node; a site takes the r of its nearest
// node. The process is generated on the fly by buckets of side B = Lx/nbx
// (nbx = round(Lx/lambda) >= 1): bucket (bx, by) holds n ~ Poisson(B^2/
// lambda^2) nodes, with the count, positions and values drawn from a
// Philox stream keyed by the bucket and the disorder seed (salted, so it
// is independent of site_disorder). The nearest node is found exactly:
// buckets are visited in square rings of Chebyshev radius k around the
// site's bucket, and the search stops once the best distance is <= k*B
// + (distance from the site to its own bucket's edge), which bounds every
// node not yet visited; empty buckets are no problem. With kfull > 0 the
// rings 0..kfull are all visited (brute force, for tests). Returns r and,
// in *id, an identifier of the node (bucket*64 + k).
#define VORONOI_SALT 0x5EED1A11u
#define VORONOI_KMAX 32     // largest number of nodes drawn per bucket
#define VORONOI_RINGS 64    // safety cap on the ring search
__device__ inline
RNG::ctr_type voronoi_bits(long long bucket, uint32_t n, unsigned long disorder_seed)
{
	RNG rng;
	RNG::ctr_type c={{}};
	RNG::key_type k={{}};
	unsigned long long b=(unsigned long long)bucket;
	c[0]=n;
	c[1]=uint32_t(disorder_seed)^VORONOI_SALT^(uint32_t(b>>32)*0x9E3779B9u);
	k[0]=uint32_t(b);
	return rng(c,k);
}
__device__ inline
int voronoi_count(long long bucket, double mean, unsigned long disorder_seed)
{
	double u=u01_open_closed_32_53(voronoi_bits(bucket,0xFFFFFFFFu,disorder_seed)[0]);
	double p=exp(-mean), F=p;
	int n=0;
	while(u>F && n<VORONOI_KMAX){ n++; p*=mean/n; F+=p; }
	return n;
}
__device__ inline
float voronoi_disorder(int x, long y, int Lx, int nbx, double lambda, unsigned long disorder_seed,
	int kfull=0, unsigned long long *id=0)
{
	double B=double(Lx)/nbx, mean=B*B/(lambda*lambda);
	double px=x, py=double(y);
	long sbx=long(floor(px/B)), sby=long(floor(py/B));
	double e=fmin(fmin(px-sbx*B,(sbx+1)*B-px),fmin(py-sby*B,(sby+1)*B-py));
	double best=1e300; float rbest=0; unsigned long long idbest=0;
	int kmax = kfull>0 ? kfull : VORONOI_RINGS;
	for(int k=0;k<=kmax;k++){
		for(long by=sby-k;by<=sby+k;by++)
		for(long bx=sbx-k;bx<=sbx+k;bx++){
			if(by!=sby-k && by!=sby+k && bx!=sbx-k && bx!=sbx+k) continue; // ring only
			long bxw=((bx%nbx)+nbx)%nbx;
			long long bucket=(long long)bxw+(long long)nbx*by;
			int n=voronoi_count(bucket,mean,disorder_seed);
			for(int j=0;j<n;j++){
				RNG::ctr_type a=voronoi_bits(bucket,2*j,disorder_seed);
				double nx=(bxw+u01_open_closed_32_53(a[0]))*B, ny=(by+u01_open_closed_32_53(a[1]))*B;
				double dx=px-nx; dx-=Lx*rint(dx/Lx);
				double dy=py-ny, d2=dx*dx+dy*dy;
				if(d2<best){
					best=d2; idbest=(unsigned long long)bucket*64+j;
					rbest=AMPDIS*(2.0*u01_open_closed_32_53(voronoi_bits(bucket,2*j+1,disorder_seed)[0])-1.0);
				}
			}
		}
		if(kfull==0){ double lim=k*B+e; if(best<=lim*lim) break; }
	}
	if(id) *id=idbest;
	return float(rbest);
}

// the external drive as the kernels see it: the field h(y) = h - grad*(y
// - center) at box row y (grad=0: uniform h, bit-for-bit as before), or,
// if radial, the cone h(x,y) = h - grad*(r - center) with r the distance
// of (x,y) from (xc,yc) (main_vb.cu: a bubble held by a radial spring),
// and the disorder's row offset (box row y holds lab row y + row_offset)
struct Drive
{
	float h, grad, center;
	long row_offset;
	bool reflect_y; // y boundary: reflecting (zero gradient) instead of anti-periodic
	bool radial;
	float xc, yc;
	const float *rcache; // tabulated disorder of the box (set_voronoi), or 0
	__device__
	float disorder(int x, int y, int Lx, unsigned long disorder_seed) const {
		return rcache ? rcache[x+Lx*y] : site_disorder(x, y+row_offset, Lx, disorder_seed);
	}
	__host__ __device__
	float field(int x, int y) const {
		if(grad==0.0f) return h;
		if(!radial) return h - grad*(float(y)-center);
		float dx=float(x)-xc, dy=float(y)-yc;
		return h - grad*(sqrtf(dx*dx+dy*dy)-center);
	}
};

// phi of the right (dir=+1) or left (dir=-1) neighbor of (x,y). Across
// the x boundary the BC is helical, phi(x+Lx,y) = phi(x,y-tilt): a wall
// at height u(x) continues at u(x)+tilt one period later, i.e. its mean
// slope is tilt/Lx (tilt=0: periodic). The shifted row may wrap around
// the anti-periodic seam in y, phi(x,y+Ly) = -phi(x,y), flipping the
// sign. tilt must be even, so that neighbors keep opposite checkerboard
// colors (x+y parity) across the boundary.
__device__ inline
float phi_x_neighbor(const float *phi, int x, int y, int Lx, int Ly, int tilt, int dir)
{
	int xn=x+dir, yn=y;
	if(xn==Lx){ xn=0; yn=y-tilt; }
	else if(xn<0){ xn=Lx-1; yn=y+tilt; }
	float sign=1;
	while(yn>=Ly){ yn-=Ly; sign=-sign; }
	while(yn<0){ yn+=Ly; sign=-sign; }
	return sign*phi[xn+Lx*yn];
}

// residual "velocity" dphi_ij/dt of the steady-state equation, used only
// to measure how close the lattice is to a metastable state (the VMC
// update itself does not use this functor)
struct velocityop
{
	int Lx, Ly, tilt;
	float * phi;
	Drive drive;
	unsigned long disorder_seed;

	velocityop(float *_phi, int _Lx, int _Ly, int _tilt, Drive _drive, unsigned long _disorder_seed):
	phi(_phi),Lx(_Lx),Ly(_Ly),tilt(_tilt),drive(_drive),disorder_seed(_disorder_seed){};

	__device__
	float operator()(int i)
	{
		int x=i%Lx;
		int y=int(i/Lx);

		int y_plus1=(y+1)%Ly, y_minus1=(y-1+Ly)%Ly;

		int up=x+Lx*y_minus1, down=x+Lx*y_plus1;
		int center=x+Lx*y;

		float phi_up=phi[up], phi_down=phi[down];
		float phi_right=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,1), phi_left=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,-1);
		float phi_center=phi[center];

		// anti-periodic BC in y, phi(x,y+Ly)=-phi(x,y): a single domain
		// wall spans the sample. The neighbor across the seam is "up"
		// (row Ly-1) for y=0 and "down" (row 0) for y=Ly-1. Reflecting:
		// the site itself (for the VMC the fixed points are the same).
		// Periodic (bubble geometry, d_antiperiodic_y = 0): no sign flip.
		if(y==0) phi_up = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_up : phi_up);
		if(y==Ly-1) phi_down = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_down : phi_down);

		float laplacian = phi_up+phi_down+phi_right+phi_left-4.0*phi_center;
		float r = drive.disorder(x, y, Lx, disorder_seed);
		float phi4_force = EPSILON0*(R0*(1.0+r)*phi_center - phi_center*phi_center*phi_center);

		return CEL*laplacian + phi4_force + drive.field(x,y);
	}
};

// |dphi_ij/dt|
struct abs_velocityop
{
	velocityop v;
	abs_velocityop(velocityop _v):v(_v){};
	__device__
	float operator()(int i){ return fabsf(v(i)); }
};

// phi_i + dt*dphi_i/dt (System::euler_step)
struct euler_update
{
	const float *phi;
	float dt;
	velocityop v;
	euler_update(const float *_phi, float _dt, velocityop _v):phi(_phi),dt(_dt),v(_v){};
	__device__
	float operator()(int i){ return phi[i]+dt*v(i); }
};

// new value of a site with current value phi_center, neighbor sum
// sum_neighbors and disorder r: the root of the steady-state cubic
// closest to phi_center. Idempotent: with the same neighbors, it returns
// phi_center again if phi_center already is that root.
__device__
float vmc_site_update(float phi_center, float sum_neighbors, float r, float external_field)
{
	float r_center = R0*(1.0+r);

	/* Vieta form: phi^3 + p*phi - q == 0, derived from
	   0 = c*Laplacian(phi) + eps0*[(1+r)*phi - phi^3] + h
	   -> p = 4*c/eps0 - r_center ; q = (c*sum_neighbors + h)/eps0 */
	float p = 4.0*CEL/EPSILON0 - r_center;
	float q = (CEL*sum_neighbors + external_field)/EPSILON0;

	float x1,x2,x3;
	int num_roots = vieta_solver(p, q, x1, x2, x3);

	if(num_roots==1) return x1;
	// pick the root closest to the current value
	if(phi_center>x3) return x1;
	return x2;
}

// elementary VMC move: sets phi_ij to the root of the steady-state cubic
// closest to its current value. Sites are dispatched in a checkerboard
// (2-coloring) pattern so that a whole color can be updated in parallel:
// each site's four neighbors always belong to the other color.
struct vmcop
{
	int Lx, Ly, tilt;
	float * phi;
	Drive drive;
	int color_offset;
	unsigned long disorder_seed;

	vmcop(float *_phi, int _Lx, int _Ly, int _tilt, Drive _drive, int _color_offset, unsigned long _disorder_seed)
	:phi(_phi),Lx(_Lx),Ly(_Ly),tilt(_tilt),drive(_drive),color_offset(_color_offset),disorder_seed(_disorder_seed)
	{};

	__device__
	void operator()(int j)
	{
		int i = (2*j) + (int((2*j)/Lx)+color_offset)%2;

		int x=i%Lx;
		int y=int(i/Lx);

		int y_plus1=(y+1)%Ly, y_minus1=(y-1+Ly)%Ly;

		int up=x+Lx*y_minus1, down=x+Lx*y_plus1;
		int center=x+Lx*y;

		float phi_up=phi[up], phi_down=phi[down];
		float phi_right=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,1), phi_left=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,-1);
		float phi_center=phi[center];

		// anti-periodic BC in y, phi(x,y+Ly)=-phi(x,y): a single domain
		// wall spans the sample. The neighbor across the seam is "up"
		// (row Ly-1) for y=0 and "down" (row 0) for y=Ly-1. Reflecting:
		// the site itself (for the VMC the fixed points are the same).
		// Periodic (bubble geometry, d_antiperiodic_y = 0): no sign flip.
		if(y==0) phi_up = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_up : phi_up);
		if(y==Ly-1) phi_down = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_down : phi_down);

		phi[center]=vmc_site_update(phi_center,phi_up+phi_down+phi_right+phi_left,
			drive.disorder(x, y, Lx, disorder_seed),drive.field(x,y));
	}
};

// Active tiles: the same checkerboard update, by TILE x TILE tiles, one
// thread block per tile, skipping inactive tiles. Since the update is
// idempotent, a site needs updating only if one of its neighbors changed
// in the previous (other-color) pass; a tile is active for a pass iff
// some site in it or in one of its 4 neighbor tiles changed in the
// previous pass. With tile_eps=0, skipping the others is exact (the
// result is bit-for-bit that of updating every site), but in float
// converged sites keep flickering in the last bit, so no tile ever goes
// quiet. A change |dphi|<=tile_eps is therefore applied but doesn't
// count as one; it leaves residuals ~ c*tile_eps on the neighbors, well
// below tolres, and every dynamics() call starts with a full sweep.
// work counts the active tiles' updates.
#define TILE 32
#ifndef TILE_EPS
#define TILE_EPS 1e-6
#endif
__global__
void vmc_tiles_kernel(float *phi, int Lx, int Ly, int tilt, Drive drive, int color_offset,
	unsigned long disorder_seed, const unsigned char *active, unsigned char *changed,
	unsigned long long *work, float tile_eps)
{
	int Tx=Lx/TILE;
	int tile=blockIdx.x;
	if(!active[tile]) return;
	if(threadIdx.x==0) atomicAdd(work,1ULL);

	int y=(tile/Tx)*TILE+threadIdx.x/(TILE/2);
	int x=(tile%Tx)*TILE+2*(threadIdx.x%(TILE/2));
	x+=(y+color_offset)&1; // this color: x = y+color_offset (mod 2), as in vmcop

	int y_plus1=(y+1)%Ly, y_minus1=(y-1+Ly)%Ly;
	int center=x+Lx*y;
	float phi_up=phi[x+Lx*y_minus1], phi_down=phi[x+Lx*y_plus1];
	float phi_right=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,1), phi_left=phi_x_neighbor(phi,x,y,Lx,Ly,tilt,-1);
	float phi_center=phi[center];

	// anti-periodic, periodic (bubble) or reflecting BC in y (see velocityop)
	if(y==0) phi_up = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_up : phi_up);
	if(y==Ly-1) phi_down = drive.reflect_y ? phi_center : (d_antiperiodic_y ? -phi_down : phi_down);

	float new_phi=vmc_site_update(phi_center,phi_up+phi_down+phi_right+phi_left,
		drive.disorder(x, y, Lx, disorder_seed),drive.field(x,y));
	if(new_phi!=phi_center){
		phi[center]=new_phi;
		if(fabsf(new_phi-phi_center)>tile_eps) changed[tile]=1;
	}
}

// active[t] = some site changed in tile t or in one of its 4 neighbors.
// Across the x boundary the helical BC shifts rows by tilt, so there the
// neighbor "tile" is the (up to) two tiles of the other edge column that
// hold rows y-tilt (right) or y+tilt (left) for the rows y of this tile.
__device__ inline
unsigned char changed_across(const unsigned char *changed, int tx_other, int ty, int Tx, int Ty, int shift)
{
	int Ly=Ty*TILE;
	int y0=((ty*TILE+shift)%Ly+Ly)%Ly, y1=((ty*TILE+TILE-1+shift)%Ly+Ly)%Ly;
	return changed[tx_other+Tx*(y0/TILE)] | changed[tx_other+Tx*(y1/TILE)];
}
__global__
void spread_activity(const unsigned char *changed, unsigned char *active, int Tx, int Ty, int tilt)
{
	int tile=blockIdx.x*blockDim.x+threadIdx.x;
	if(tile>=Tx*Ty) return;
	int tx=tile%Tx, ty=tile/Tx;
	unsigned char right = tx==Tx-1 ? changed_across(changed,0,ty,Tx,Ty,-tilt) : changed[tx+1+Tx*ty];
	unsigned char left = tx==0 ? changed_across(changed,Tx-1,ty,Tx,Ty,tilt) : changed[tx-1+Tx*ty];
	active[tile]=changed[tile] | right | left
		| changed[tx+Tx*((ty+1)%Ty)] | changed[tx+Tx*((ty-1+Ty)%Ty)];
}

__host__ __device__ int index_center(int x,int y,int Lx,int Ly){ return x+Lx*y; }
__host__ __device__ int index_up(int x,int y,int Lx,int Ly){ return x+Lx*((y-1+Ly)%Ly); }
__host__ __device__ int index_down(int x,int y,int Lx,int Ly){ return x+Lx*((y+1)%Ly); }
// (x neighbors: phi_x_neighbor, which knows the helical BC)

// detects domain-wall sites, restricted to the [x1,x2]x[y1,y2] window
// (to avoid picking up the periodic-image seam). Each site is first
// replaced by its 5-point (self+4 neighbors) smoothed value, and a wall
// site is one where the smoothed value changes sign between the row
// above and the row below -- this smoothing is what lets a single,
// well-defined interface height be extracted even where the raw
// configuration has overhangs/pinch-off loops (see paper, Fig. 1).
struct is_wall_smooth
{
	int Lx, Ly, tilt;
	float *phi;
	int x1, x2, y1, y2;
	is_wall_smooth(float *_phi, int _Lx, int _Ly, int _tilt, int _x1, int _x2, int _y1, int _y2):
	phi(_phi),Lx(_Lx),Ly(_Ly),tilt(_tilt),x1(_x1),x2(_x2),y1(_y1),y2(_y2){};

	__device__
	float smoothed(int x, int y)
	{
		return phi[index_center(x,y,Lx,Ly)]+phi[index_up(x,y,Lx,Ly)]+phi[index_down(x,y,Lx,Ly)]
			+phi_x_neighbor(phi,x,y,Lx,Ly,tilt,1)+phi_x_neighbor(phi,x,y,Lx,Ly,tilt,-1);
	}

	__device__
	bool operator()(int i)
	{
		int x=i%Lx;
		int y=int(i/Lx);

		float smoothed_up=smoothed(x,(y-1+Ly)%Ly);
		float smoothed_down=smoothed(x,(y+1)%Ly);

		bool sign_change = (smoothed_up*smoothed_down<0);
		return sign_change && x>x1 && x<x2 && y>y1 && y<y2;
	}
};

// |a_i-b_i|, reduced with max to compare two fields
struct abs_diff
{
	__host__ __device__
	float operator()(const thrust::tuple<float,float> &t){ return fabsf(thrust::get<0>(t)-thrust::get<1>(t)); }
};

// row of site i if phi_i has the given sign, else a neutral value
struct row_if_sign
{
	float *phi;
	int Lx, sign, neutral;
	row_if_sign(float *_phi, int _Lx, int _sign, int _neutral):phi(_phi),Lx(_Lx),sign(_sign),neutral(_neutral){};
	__device__
	int operator()(int i){ return phi[i]*sign>0 ? i/Lx : neutral; }
};

// sign changes along a column closer than this many rows count as one
// crossing of the wall (a single-site sliver of the other sign is not a
// branch), see column_geometry
#ifndef GEOM_MERGE
#define GEOM_MERGE 2
#endif

// per column x (one thread each, tilt = 0): the sites whose sign changed
// from saved to phi (up: phi>0 now and not before, down: the reverse),
// the first and last row where one did, and the wall along the column
// now: its crossings (sign changes between rows y-1 and y, the seam pair
// Ly-1|0 excluded) merged into branches when closer than GEOM_MERGE rows,
// and the distance between the first and last crossing. Writes 6 ints at
// out[6*x]: up, down, ymin, ymax, branches, depth (ymin = Ly, ymax = -1
// without flips).
struct column_geometry
{
	const float *phi, *saved;
	int *out;
	int Lx, Ly;
	column_geometry(const float *_phi, const float *_saved, int *_out, int _Lx, int _Ly):
	phi(_phi),saved(_saved),out(_out),Lx(_Lx),Ly(_Ly){};
	__device__
	void operator()(int x)
	{
		int up=0, down=0, ymin=Ly, ymax=-1, branches=0, first=-1, last=-1;
		bool s_prev=false;
		for(int y=0;y<Ly;y++){
			bool s=phi[x+Lx*y]>0, s_old=saved[x+Lx*y]>0;
			if(s!=s_old){
				if(s) up++; else down++;
				ymin=min(ymin,y); ymax=max(ymax,y);
			}
			if(y>0 && s!=s_prev){
				if(last<0 || y-last>GEOM_MERGE) branches++;
				if(first<0) first=y;
				last=y;
			}
			s_prev=s;
		}
		int *o=out+6*x;
		o[0]=up; o[1]=down; o[2]=ymin; o[3]=ymax; o[4]=branches; o[5]=(first<0 ? 0 : last-first);
	}
};

// what changed in one quasi-static step (System::avalanche_geometry)
struct AvalancheGeometry
{
	long long up, down; // sites that became phi>0, phi<=0 (up-down = S; down>0 breaks no-passing)
	int ell;            // columns with a flipped site: lateral extent of the avalanche
	int height;         // rows between the lowest and highest flipped site, +1 (0 without flips)
	int n_mv;           // multivalued columns now (2 or more wall branches: overhangs, bubbles)
	int depth_max;      // largest distance, in rows, between the first and last crossing of a column
};

// one connected cluster of the sites flipped in a step (System::avalanche_components)
struct AvalancheComponent
{
	long long up, down;   // sites that became phi>0 / phi<=0 (up-down: its contribution to S)
	double xc, yc;        // centroid (box coordinates, periodic images resolved)
	double cxx, cyy, cxy; // covariance of the site coordinates about the centroid
	int span_x, span_y;   // extent in x and y (sites, max - min + 1)
	double r, theta;      // bubble: polar coordinates of the centroid about the box centre
	double ell_theta;     // bubble: angular extent times r (lateral, along the wall)
	double dr;            // bubble: radial extent (max r - min r of its sites, + 1)
};

// site i changed sign between saved and phi
struct sign_changed
{
	const float *phi, *saved;
	sign_changed(const float *_phi, const float *_saved):phi(_phi),saved(_saved){};
	__host__ __device__
	bool operator()(int i){ return (phi[i]>0)!=(saved[i]>0); }
};

// tabulates the Voronoi disorder of box row y (lab row y + row_offset)
struct site_disorder_op
{
	int Lx; long row_offset; unsigned long seed;
	site_disorder_op(int _Lx, long _ro, unsigned long _s):Lx(_Lx),row_offset(_ro),seed(_s){};
	__device__
	float operator()(int i){ return site_disorder(i%Lx, long(i/Lx)+row_offset, Lx, seed); }
};

struct voronoi_fill
{
	int Lx, nbx; long row_offset; double lambda; unsigned long seed;
	voronoi_fill(int _Lx, int _nbx, long _ro, double _l, unsigned long _s):Lx(_Lx),nbx(_nbx),row_offset(_ro),lambda(_l),seed(_s){};
	__device__
	float operator()(int i){ return voronoi_disorder(i%Lx, long(i/Lx)+row_offset, Lx, nbx, lambda, seed); }
};

struct is_positive
{
	__host__ __device__
	bool operator()(float x){ return x > 0; }
};

// initial circular domain: phi=+1 inside the disk of radius R centred at
// (cx, cy), -1 outside (bubble geometry)
struct disk
{
	int Lx; float cx, cy, R;
	disk(int _Lx, float _cx, float _cy, float _R):Lx(_Lx),cx(_cx),cy(_cy),R(_R){};
	__host__ __device__
	float operator()(int i){
		float dx=i%Lx-cx, dy=i/Lx-cy;
		return dx*dx+dy*dy < R*R ? 1.0f : -1.0f;
	}
};

// phi at site i if it lies farther than R from (cx, cy), else -10: the max
// over sites is > 0 once the domain has reached that radius somewhere
struct phi_beyond_radius
{
	const float *phi; int Lx; float cx, cy, R;
	phi_beyond_radius(const float *_phi, int _Lx, float _cx, float _cy, float _R):phi(_phi),Lx(_Lx),cx(_cx),cy(_cy),R(_R){};
	__device__
	float operator()(int i){
		float dx=i%Lx-cx, dy=i/Lx-cy;
		return dx*dx+dy*dy > R*R ? phi[i] : -10.0f;
	}
};

// distance of site i from (cx, cy) if it is a wall site (phi changes sign
// to its right or below), else -1 (for max) / big (for min)
struct wall_radius
{
	const float *phi; int Lx, Ly; float cx, cy, fill;
	wall_radius(const float *_phi, int _Lx, int _Ly, float _cx, float _cy, float _fill):phi(_phi),Lx(_Lx),Ly(_Ly),cx(_cx),cy(_cy),fill(_fill){};
	__device__
	float operator()(int i){
		int x=i%Lx, y=i/Lx;
		float p=phi[i], pr=phi[(x+1)%Lx+Lx*y], pd=phi[x+Lx*((y+1)%Ly)];
		if(p*pr<0 || p*pd<0){ float dx=x-cx, dy=y-cy; return sqrtf(dx*dx+dy*dy); }
		return fill;
	}
};

struct is_negative
{
	__host__ __device__
	bool operator()(float x){ return x < 0; }
};

// initial straight wall y = y_low + tilt*x/Lx (phi=+1 below, -1 above)
struct tilted_wall
{
	int Lx, y_low, tilt;
	tilted_wall(int _Lx, int _y_low, int _tilt):Lx(_Lx),y_low(_y_low),tilt(_tilt){};
	__host__ __device__
	float operator()(int i){
		int x=i%Lx, y=i/Lx;
		return y < y_low + (long(tilt)*x)/Lx ? 1.0f : -1.0f;
	}
};

class System{
	private:
		thrust::device_ptr<float> d_phi;
		thrust::device_ptr<float> d_saved; // a copy of phi (save_state/restore_state)
		thrust::device_ptr<float> d_snap;  // phi some sweeps ago (find_next_metastable)
		thrust::device_vector<int> d_wall_site_indices; // wall-site indices (detect_wall), sized to fit
		thrust::device_vector<int> d_flipped; // flipped-site indices (avalanche_components)
		thrust::device_vector<int> d_colgeo; // per-column output of column_geometry (avalanche_geometry)
		// active tiles (see vmc_tiles_kernel)
		bool use_tiles;
		float tile_eps;
		thrust::device_vector<unsigned char> d_active, d_changed;
		thrust::device_vector<unsigned long long> d_work;
		// Voronoi disorder (set_voronoi): mean node spacing (0: off), buckets
		// across x, and the tabulated r of the box
		double voronoi_lambda; int voronoi_nbx;
		thrust::device_vector<float> d_rcache;
		int wall_first_index;
		int wall_last_index;

		int Lx;   // along the wall (periodic, or helical with tilt)
		int Ly;   // along the motion (anti-periodic)
		int tilt; // helical BC phi(x+Lx,y)=phi(x,y-tilt): mean wall slope tilt/Lx
		int L2;   // Lx*Ly

		float external_field;
		// velocity-driven ensemble (see the top of the file): field
		// gradient H0 and well center y_c (box rows), and the disorder's
		// row offset; neg_discarded counts the phi<0 sites shifted out
		// through the bottom (bubbles left behind), so that the lab-frame
		// area of the phi>0 phase stays continuous across shifts
		float field_grad, field_center;
		bool radial_field; // the cone of set_radial_field_gradient
		long row_offset;
		bool reflect_y;
		long long neg_discarded;
		int total_time;
		float tolres;
		bool last_converged; // did the last find_next_metastable converge?
		long max_sweeps;     // its cap
		// geometry of a trial: the wall starts flat at row y_start and has
		// escaped once it crosses row escape_row: some site of the row
		// (escape_full=false, the legacy criterion) or every site of it
		// (escape_full=true; a pinned wall may then stick out above
		// escape_row, into the headroom below Ly). With escape_full, a
		// bubble of the old phase pinned behind the wall (pinch-off, l>l_o)
		// can keep a few sites of escape_row from ever flipping while the
		// wall runs on; so the wall has also escaped once all of the row
		// halfway between escape_row and Ly has flipped (a pinned wall
		// can't be wholly above it: it would have crossed escape_row too;
		// and it is far enough below Ly that a wall held by the seam
		// there, with a rough front, still clears it)
		int y_start, escape_row;
		bool escape_full;
		// bubble geometry (set_bubble): periodic in x and y, the initial state
		// is a disk of radius bubble_R0 centred in the box, and the domain
		// has escaped once some site beyond bubble_Re from the centre flips
		bool bubble;
		float bubble_R0, bubble_Re;

	public:
		// the sites flipped in the last avalanche_components() call (sorted
		// indices) and their new phi
		std::vector<int> flipped_idx;
		std::vector<float> flipped_phi;
		unsigned long disorder_seed;
		float *phi_ptr;

		System(int _Lx, int _Ly, unsigned long _disorder_seed)
		{
			if(_Lx%2!=0 || _Ly%2!=0){
				std::cout << "ERROR: Lx and Ly must be even for checkerboard VMC" << std::endl;
				exit(1);
			}

			if(_Lx%AX!=0){
				std::cout << "ERROR: Lx must be a multiple of AX=" << AX << std::endl;
				exit(1);
			}

			Lx=_Lx;
			Ly=_Ly;
			L2=Lx*Ly;
			tilt=0;

			d_phi = thrust::device_malloc<float>(L2);
			d_saved = thrust::device_malloc<float>(L2);
			d_snap = thrust::device_malloc<float>(L2);
			phi_ptr = thrust::raw_pointer_cast(&d_phi[0]);

			use_tiles = (Lx%TILE==0 && Ly%TILE==0);
			tile_eps = TILE_EPS;
			if(use_tiles){
				d_active.resize((Lx/TILE)*(Ly/TILE));
				d_changed.resize((Lx/TILE)*(Ly/TILE));
				d_work.resize(1,0);
			}

			external_field=0.0;
			field_grad=0.0f; field_center=0.0f; radial_field=false;
			row_offset=0; neg_discarded=0;
			reflect_y=false;
			total_time=0;
			tolres=TOLRES;
			last_converged=true;
			max_sweeps=std::max((long)MAXSWEEPS,(long)MAXSWEEPS_PER_L*Lx);
			y_start=int(Ly*0.2);
			escape_row=int(0.95f*Ly);
			escape_full=false;
			bubble=false; bubble_R0=0; bubble_Re=0;
			voronoi_lambda=0; voronoi_nbx=0;
			disorder_seed=_disorder_seed;

			reset_uniform();

			std::ofstream log("logfile.dat");
			log << "L= " << Lx << std::endl;
			log << "Ly= " << Ly << std::endl;
			log << "disorder_seed= " << disorder_seed << std::endl;
			log << "AMPDIS (Delta)= " << AMPDIS << std::endl;
			log << "CEL (c)= " << CEL << std::endl;
			log << "EPSILON0= " << EPSILON0 << std::endl;
			log << "R0= " << R0 << std::endl;
			log << "AX= " << AX << std::endl;
			log << "AY= " << AY << std::endl;
			log << "TOLVEL (epsilon)= " << TOLVEL << std::endl;
		}

		void set_tolres(float t){ tolres=t; }
		float get_tolres(){ return tolres; }

		~System(){
			thrust::device_free(d_phi);
			thrust::device_free(d_saved);
			thrust::device_free(d_snap);
		}

		// flat interface: phi=+1 for y<y_level, phi=-1 for y>=y_level; with
		// a tilt, the straight wall y_level+tilt*x/Lx (shifted up by -tilt
		// if tilt<0, so that its lowest row is y_level)
		void set_flat_interface(int y_level)
		{
			if(bubble){
				thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
					d_phi, disk(Lx, 0.5f*Lx, 0.5f*Ly, bubble_R0));
				return;
			}
			if(tilt==0){
				int split=y_level*Lx;
				thrust::fill(d_phi, d_phi+split, 1);
				thrust::fill(d_phi+split, d_phi+L2, -1);
				return;
			}
			thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				d_phi, tilted_wall(Lx, y_level-std::min(tilt,0), tilt));
		};
		void set_flat_interface(){ set_flat_interface(y_start); }

		void set_geometry(int _y_start, int _escape_row, bool _escape_full)
		{
			y_start=_y_start; escape_row=_escape_row; escape_full=_escape_full;
		}
		void set_tilt(int m)
		{
			if(m%2!=0){
				std::cout << "ERROR: the tilt must be even (checkerboard colors across the x boundary)" << std::endl;
				exit(1);
			}
			tilt=m;
			std::ofstream log("logfile.dat",std::ios::app);
			log << "tilt= " << tilt << std::endl;
		}
		int get_tilt(){ return tilt; }
		// bubble geometry: periodic y boundary, disk of the given radius as
		// the initial state (set_flat_interface), escape beyond escape_radius
		void set_bubble(float radius, float escape_radius)
		{
			bubble=true; bubble_R0=radius; bubble_Re=escape_radius;
			int zero=0;
			cudaMemcpyToSymbol(d_antiperiodic_y, &zero, sizeof(int));
			std::ofstream log("logfile.dat",std::ios::app);
			log << "bubble_R0= " << bubble_R0 << std::endl << "bubble_Re= " << bubble_Re << std::endl;
		}
		bool get_bubble(){ return bubble; }

		// Voronoi disorder of mean node spacing lambda (voronoi_disorder)
		// instead of site_disorder; needs AX = AY = 1
		void set_voronoi(double lambda)
		{
			if(AX!=1 || AY!=1){
				std::cout << "ERROR: Voronoi disorder needs AX = AY = 1" << std::endl;
				exit(1);
			}
			voronoi_lambda=lambda;
			voronoi_nbx=std::max(1,int(lround(Lx/lambda)));
			d_rcache.resize(L2);
			fill_voronoi();
			std::ofstream log("logfile.dat",std::ios::app);
			log << "voronoi_lambda= " << voronoi_lambda << std::endl << "voronoi_bucket= " << double(Lx)/voronoi_nbx << std::endl;
		}
		void fill_voronoi()
		{
			thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2), d_rcache.begin(),
				voronoi_fill(Lx,voronoi_nbx,row_offset,voronoi_lambda,disorder_seed));
		}
		double get_voronoi(){ return voronoi_lambda; }
		int get_voronoi_nbx(){ return voronoi_nbx; }
		// r(x,y) of the box as raw float32, Lx*Ly (Voronoi: the cache;
		// otherwise site_disorder, tabulated on the fly)
		void dump_disorder(const char *filename)
		{
			thrust::host_vector<float> h(L2);
			if(voronoi_lambda>0) thrust::copy(d_rcache.begin(),d_rcache.end(),h.begin());
			else{
				thrust::device_vector<float> t(L2);
				thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2), t.begin(),
					site_disorder_op(Lx,row_offset,disorder_seed));
				thrust::copy(t.begin(),t.end(),h.begin());
			}
			FILE *f=fopen(filename,"wb"); fwrite(h.data(),sizeof(float),L2,f); fclose(f);
		}
		float get_bubble_Re(){ return bubble_Re; }
		// the domain has disappeared (no phi>0 left)
		bool collapsed(){ return thrust::reduce(d_phi,d_phi+L2,float(-10.),thrust::maximum<float>())<0; }
		// (min, max) distance of the wall sites from the centre
		thrust::pair<float,float> wall_radii()
		{
			float cx=0.5f*Lx, cy=0.5f*Ly;
			float rmin=thrust::transform_reduce(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				wall_radius(phi_ptr,Lx,Ly,cx,cy,1e9f), 1e9f, thrust::minimum<float>());
			float rmax=thrust::transform_reduce(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				wall_radius(phi_ptr,Lx,Ly,cx,cy,-1.f), -1.f, thrust::maximum<float>());
			return thrust::make_pair(rmin,rmax);
		}
		int get_y_start(){ return y_start; }
		int get_escape_row(){ return escape_row; }
		bool get_escape_full(){ return escape_full; }

		void reset_uniform(){ thrust::fill(d_phi, d_phi+L2, -1.0f); };

		// keep a copy of phi / go back to it (warm starts of the bisection)
		void save_state(){ thrust::copy(d_phi, d_phi+L2, d_saved); }
		void restore_state(){ thrust::copy(d_saved, d_saved+L2, d_phi); }
		void swap_state(){ thrust::swap_ranges(d_phi, d_phi+L2, d_saved); }

		// max_i |phi_i - other_i|
		float max_diff(thrust::device_ptr<float> other)
		{
			return thrust::transform_reduce(
				thrust::make_zip_iterator(thrust::make_tuple(d_phi, other)),
				thrust::make_zip_iterator(thrust::make_tuple(d_phi+L2, other+L2)),
				abs_diff(), 0.0f, thrust::maximum<float>());
		}
		float max_diff_saved(){ return max_diff(d_saved); }

		void set_external_field(float h){ external_field=h; }
		float get_external_field(){ return external_field; }

		// h(y) = external_field - H0*(y - y_c), y_c in box rows
		void set_field_gradient(float H0, float y_c)
		{
			if(tilt!=0 && H0!=0){
				std::cout << "ERROR: a field gradient with a tilt is not supported" << std::endl;
				exit(1);
			}
			field_grad=H0; field_center=y_c;
		}
		long get_row_offset(){ return row_offset; }
		// initial offset (before any shift): box row y holds lab row y+R
		void set_row_offset(long R){ row_offset=R; neg_discarded=0; if(voronoi_lambda>0) fill_voronoi(); }
		void set_reflecting_y(bool r){ reflect_y=r; }
		// bubble geometry (main_vb.cu): the cone h(r) = external_field -
		// H0*(r - R_W), r measured from the centre of the box
		void set_radial_field_gradient(float H0, float R_W)
		{
			if(!bubble){
				std::cout << "ERROR: a radial field gradient needs the bubble geometry (set_bubble)" << std::endl;
				exit(1);
			}
			field_grad=H0; field_center=R_W; radial_field=true;
		}
		Drive drive(){
			Drive d={external_field,field_grad,field_center,row_offset,reflect_y,radial_field,0.5f*Lx,0.5f*Ly,voronoi_lambda>0 ? thrust::raw_pointer_cast(d_rcache.data()) : 0};
			return d;
		}

		// conveyor belt: moves the field n rows down, phi(x,y) <- phi(x,y+n),
		// fills the top n rows with the phase above the wall (-1), and
		// shifts the disorder and the well center along, so the wall sees
		// the same medium and the same field: an exact symmetry except for
		// the new bulk rows, which relax in a few sweeps far from the wall.
		// n must be a multiple of TILE (keeps tiles and checkerboard colors)
		void shift_rows(int n)
		{
			if(n<=0) return;
			if(n%TILE!=0 || n>=Ly){
				std::cout << "ERROR: shift_rows(" << n << "): must be a multiple of " << TILE << " below Ly" << std::endl;
				exit(1);
			}
			long nn=long(n)*Lx;
			neg_discarded+=thrust::count_if(d_phi,d_phi+nn,is_negative());
			thrust::copy(d_phi+nn,d_phi+L2,d_snap);
			thrust::copy(d_snap,d_snap+(L2-nn),d_phi);
			thrust::fill(d_phi+(L2-nn),d_phi+L2,-1.0f);
			row_offset+=n;
			field_center-=n;
			if(voronoi_lambda>0) fill_voronoi();
		}

		// area of the phi>0 phase in the lab frame, counting the rows
		// shifted out (all phi>0 but for neg_discarded sites): with a
		// single wall it is Lx times its mean height, overhangs and
		// bubbles included (the quantity conjugate to a uniform field)
		long long positive_area_lab()
		{
			long long n=thrust::count_if(d_phi,d_phi+L2,is_positive());
			return n+(long long)row_offset*Lx-neg_discarded;
		}

		// the change of phi since save_state() (no shift_rows in between)
		// and the wall's branches now, column by column (column_geometry;
		// assumes tilt = 0)
		AvalancheGeometry avalanche_geometry()
		{
			d_colgeo.resize(6*Lx);
			thrust::for_each(thrust::make_counting_iterator(0), thrust::make_counting_iterator(Lx),
				column_geometry(phi_ptr, thrust::raw_pointer_cast(&d_saved[0]),
					thrust::raw_pointer_cast(d_colgeo.data()), Lx, Ly));
			std::vector<int> h(6*Lx);
			thrust::copy(d_colgeo.begin(), d_colgeo.end(), h.begin());
			AvalancheGeometry g={0,0,0,0,0,0};
			int ymin=Ly, ymax=-1;
			for(int x=0;x<Lx;x++){
				const int *c=&h[6*x];
				g.up+=c[0]; g.down+=c[1];
				if(c[0]+c[1]>0){ g.ell++; ymin=std::min(ymin,c[2]); ymax=std::max(ymax,c[3]); }
				if(c[4]>=2) g.n_mv++;
				g.depth_max=std::max(g.depth_max,c[5]);
			}
			g.height=(ymax<0 ? 0 : ymax-ymin+1);
			return g;
		}

		// the sites whose sign changed since save_state() (no shift_rows in
		// between), split into connected clusters: nearest neighbours,
		// periodic in x, and in y too in the bubble geometry (not across the
		// anti-periodic or reflecting seam). One quasi-static step can
		// trigger several independent avalanches (a long wall, a bubble's
		// perimeter); each cluster is one of them. The flipped sites are
		// few, so they are copied to the host and joined there (union-find).
		std::vector<AvalancheComponent> avalanche_components()
		{
			const float *sv=thrust::raw_pointer_cast(&d_saved[0]);
			sign_changed changed(phi_ptr,sv);
			long n=thrust::count_if(thrust::make_counting_iterator(0),thrust::make_counting_iterator(L2),changed);
			std::vector<AvalancheComponent> out;
			flipped_idx.clear(); flipped_phi.clear();
			if(n==0) return out;
			d_flipped.resize(n);
			thrust::copy_if(thrust::make_counting_iterator(0),thrust::make_counting_iterator(L2),d_flipped.begin(),changed);
			std::vector<int> idx(n);
			thrust::copy(d_flipped.begin(),d_flipped.end(),idx.begin()); // sorted (copy_if keeps the order)
			std::vector<float> now(n);
			thrust::copy(thrust::make_permutation_iterator(d_phi,d_flipped.begin()),
				thrust::make_permutation_iterator(d_phi,d_flipped.end()),now.begin());
			flipped_idx=idx; flipped_phi=now;

			std::vector<long> parent(n);
			for(long k=0;k<n;k++) parent[k]=k;
			auto find=[&](long k){ while(parent[k]!=k){ parent[k]=parent[parent[k]]; k=parent[k]; } return k; };
			auto at=[&](int i){ auto it=std::lower_bound(idx.begin(),idx.end(),i); return (it!=idx.end() && *it==i) ? long(it-idx.begin()) : -1L; };
			for(long k=0;k<n;k++){
				int x=idx[k]%Lx, y=idx[k]/Lx;
				// right and down neighbours suffice to visit every bond once
				int nb[2]={-1,-1};
				nb[0]=(x+1)%Lx+Lx*y;
				if(y+1<Ly) nb[1]=x+Lx*(y+1);
				else if(bubble) nb[1]=x;
				for(int j=0;j<2;j++){
					if(nb[j]<0) continue;
					long m=at(nb[j]);
					if(m<0) continue;
					long a=find(k), b=find(m);
					if(a!=b) parent[a]=b;
				}
			}

			// sites of each cluster, coordinates unwrapped about its first site
			std::vector<long> root(n);
			for(long k=0;k<n;k++) root[k]=find(k);
			std::vector<long> order(n);
			for(long k=0;k<n;k++) order[k]=k;
			std::stable_sort(order.begin(),order.end(),[&](long a,long b){ return root[a]<root[b]; });
			double bx=0.5*Lx, by=0.5*Ly;
			for(long s=0;s<n;){
				long e=s;
				while(e<n && root[order[e]]==root[order[s]]) e++;
				AvalancheComponent c={0,0,0,0,0,0,0,0,0,0,0,0,0};
				int x0=idx[order[s]]%Lx, y0=idx[order[s]]/Lx;
				std::vector<double> xs(e-s), ys(e-s);
				for(long k=s;k<e;k++){
					int i=idx[order[k]], x=i%Lx, y=i/Lx;
					int dx=x-x0; if(dx>Lx/2) dx-=Lx; if(dx<-Lx/2) dx+=Lx;
					int dy=y-y0;
					if(bubble){ if(dy>Ly/2) dy-=Ly; if(dy<-Ly/2) dy+=Ly; }
					xs[k-s]=x0+dx; ys[k-s]=y0+dy;
					if(now[order[k]]>0) c.up++; else c.down++;
				}
				long m=e-s;
				double sx=0, sy=0;
				for(long k=0;k<m;k++){ sx+=xs[k]; sy+=ys[k]; }
				c.xc=sx/m; c.yc=sy/m;
				double xmin=1e18, xmax=-1e18, ymin=1e18, ymax=-1e18;
				for(long k=0;k<m;k++){
					double dx=xs[k]-c.xc, dy=ys[k]-c.yc;
					c.cxx+=dx*dx; c.cyy+=dy*dy; c.cxy+=dx*dy;
					xmin=std::min(xmin,xs[k]); xmax=std::max(xmax,xs[k]);
					ymin=std::min(ymin,ys[k]); ymax=std::max(ymax,ys[k]);
				}
				c.cxx/=m; c.cyy/=m; c.cxy/=m;
				c.span_x=int(xmax-xmin)+1; c.span_y=int(ymax-ymin)+1;
				if(bubble){
					c.r=std::hypot(c.xc-bx,c.yc-by); c.theta=std::atan2(c.yc-by,c.xc-bx);
					double tmin=1e18, tmax=-1e18, rmin=1e18, rmax=-1e18;
					for(long k=0;k<m;k++){
						double r=std::hypot(xs[k]-bx,ys[k]-by);
						double t=std::atan2(ys[k]-by,xs[k]-bx)-c.theta;
						if(t>M_PI) t-=2*M_PI; if(t<-M_PI) t+=2*M_PI;
						tmin=std::min(tmin,t); tmax=std::max(tmax,t);
						rmin=std::min(rmin,r); rmax=std::max(rmax,r);
					}
					c.ell_theta=c.r*(tmax-tmin)+1; c.dr=rmax-rmin+1;
				}
				out.push_back(c);
				s=e;
			}
			return out;
		}
		int get_L(){ return Lx; }
		int get_Ly(){ return Ly; }
		int get_total_time(){ return total_time; }

		// whole-lattice sweeps instead of active tiles (for comparisons)
		void set_use_tiles(bool t){ use_tiles = t && (Lx%TILE==0 && Ly%TILE==0); }
		bool get_use_tiles(){ return use_tiles; }
		void set_tile_eps(float e){ tile_eps=e; }

		// sweeps' worth of tile updates done so far (one sweep = 2*(Lx/TILE)*(Ly/TILE))
		double tile_work(){
			if(!use_tiles) return 0;
			unsigned long long w=d_work[0];
			return double(w)/(2.0*(Lx/TILE)*(Ly/TILE));
		}

		// checkerboard VMC sweeps: num_sweeps sweeps of the lattice
		void dynamics(int num_sweeps)
		{
			if(use_tiles){ dynamics_tiles(num_sweeps); return; }
			int half_L2=L2/2;
			for(int sweep=0;sweep<num_sweeps;sweep++)
			{
				for(int color_offset=0;color_offset<2;color_offset++){
					thrust::for_each(
						thrust::make_counting_iterator(0),
						thrust::make_counting_iterator(half_L2),
						vmcop(phi_ptr,Lx,Ly,tilt,drive(),color_offset,disorder_seed)
					);
				}
				total_time++;
			}
		}

		// the same sweeps, by active tiles. The first sweep of every call
		// (both colors) updates all tiles, since phi or h may have been
		// changed in between.
		void dynamics_tiles(int num_sweeps)
		{
			int Tx=Lx/TILE, Ty=Ly/TILE, ntiles=Tx*Ty;
			unsigned char *active=thrust::raw_pointer_cast(d_active.data());
			unsigned char *changed=thrust::raw_pointer_cast(d_changed.data());
			unsigned long long *work=thrust::raw_pointer_cast(d_work.data());
			cudaMemset(active,1,ntiles);
			for(int sweep=0;sweep<num_sweeps;sweep++)
			{
				for(int color_offset=0;color_offset<2;color_offset++){
					cudaMemset(changed,0,ntiles);
					vmc_tiles_kernel<<<ntiles,TILE*TILE/2>>>(phi_ptr,Lx,Ly,tilt,drive(),color_offset,
						disorder_seed,active,changed,work,tile_eps);
					if(sweep==0 && color_offset==0) cudaMemset(active,1,ntiles);
					else spread_activity<<<(ntiles+255)/256,256>>>(changed,active,Tx,Ty,tilt);
				}
				total_time++;
			}
		}

		// one explicit Euler step of the real dynamics (main_vdyn.cu),
		// phi <- phi + dt*dphi/dt with the force of velocityop, all sites
		// in parallel (Jacobi: the new field goes to d_snap, then the two
		// buffers swap; d_snap is otherwise only scratch for
		// find_next_metastable)
		void euler_step(float dt)
		{
			thrust::transform(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				d_snap, euler_update(phi_ptr,dt,velocityop(phi_ptr,Lx,Ly,tilt,drive(),disorder_seed)));
			thrust::swap(d_phi,d_snap);
			phi_ptr=thrust::raw_pointer_cast(&d_phi[0]);
			total_time++;
		}

		// mean residual velocity <dphi/dt>, i.e. the paper's convergence
		// diagnostic (note: normalized by Lx, not L2, matching the scale
		// at which TOLVEL was tuned)
		float velocity_phi()
		{
			return thrust::transform_reduce(
				thrust::make_counting_iterator(0),
				thrust::make_counting_iterator(L2),
				velocityop(phi_ptr,Lx,Ly,tilt,drive(),disorder_seed),
				float(0.0), thrust::plus<float>()
			)/float(Lx);
		}

		// largest residual max_i |dphi_i/dt|: zero only at a genuine fixed
		// point of the VMC map
		float max_residual()
		{
			return thrust::transform_reduce(
				thrust::make_counting_iterator(0),
				thrust::make_counting_iterator(L2),
				abs_velocityop(velocityop(phi_ptr,Lx,Ly,tilt,drive(),disorder_seed)),
				0.0f, thrust::maximum<float>());
		}

		// runs elementary chunks of "chop" VMC sweeps until a metastable
		// state has been reached: max_i |dphi_i/dt| < tolres. (With
		// tolres=0, the legacy criterion: mean DW velocity < TOLVEL. That
		// one is blind to a local avalanche of size l, which only adds
		// ~l*v/Lx to the mean, so it can stop on a still-moving wall.)
		// Once max|dphi/dt| < tolres, it is confirmed by checking that no
		// site moves more than CONFIRM_DPHI over the next CONFIRM_SWEEPS
		// sweeps, which a wall in the saddle-node bottleneck still does.
		// If check_escape, also stops as soon as the interface has
		// escaped (escaped()): for bisection that already decides
		// "depinned", so there's no need to relax the rest of the way.
		// Gives up after max_sweeps sweeps. Returns the number of sweeps
		// done; converged() tells whether it stopped at a fixed point.
		int find_next_metastable(int chop, bool check_escape=false)
		{
			bool moving;
			int iterations=0;
			int snap_iteration=-1; // iteration of the snapshot, -1: none
			do{
				dynamics(chop);
				iterations++;
				if(tolres>0){
					moving = max_residual()>tolres;
					if(moving) snap_iteration=-1;
					else if(snap_iteration<0){
						thrust::copy(d_phi, d_phi+L2, d_snap);
						snap_iteration=iterations;
						moving=true;
					}
					else if((iterations-snap_iteration)*chop<CONFIRM_SWEEPS) moving=true;
					else if(max_diff(d_snap)>CONFIRM_DPHI){
						thrust::copy(d_phi, d_phi+L2, d_snap);
						snap_iteration=iterations;
						moving=true;
					}
				}
				else moving = fabs(velocity_phi())>TOLVEL;
				if(check_escape && escaped()) break;
			}while(moving && (long)iterations*chop<max_sweeps);

			last_converged=!moving;
			return iterations*chop;
		}
		bool converged(){ return last_converged; }

		float magnetization(){ return thrust::reduce(d_phi,d_phi+L2); }

		// max / min of phi along row y: max>0 means the wall has reached
		// that row somewhere, min>0 that all of it has swept past
		float row_max(int y){ return thrust::reduce(d_phi+Lx*y,d_phi+Lx*(y+1),float(-10.),thrust::maximum<float>()); }
		float row_min(int y){ return thrust::reduce(d_phi+Lx*y,d_phi+Lx*(y+1),float(10.),thrust::minimum<float>()); }

		// has the interface escaped (see escape_row)?
		bool escaped(){
			if(bubble) return thrust::transform_reduce(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				phi_beyond_radius(phi_ptr,Lx,0.5f*Lx,0.5f*Ly,bubble_Re), -10.f, thrust::maximum<float>())>0;
			if(!escape_full) return row_max(escape_row)>0;
			return row_min(escape_row)>0 || row_min((escape_row+Ly)/2)>0;
		}

		// rows spanned by the wall: (lowest row with some phi<0, highest
		// row with some phi>0); the first also catches phi<0 bubbles left
		// behind, the second is the top of the wall
		thrust::pair<int,int> wall_rows()
		{
			int bottom=thrust::transform_reduce(thrust::make_counting_iterator(0),thrust::make_counting_iterator(L2),
				row_if_sign(phi_ptr,Lx,-1,Ly),Ly,thrust::minimum<int>());
			int top=thrust::transform_reduce(thrust::make_counting_iterator(0),thrust::make_counting_iterator(L2),
				row_if_sign(phi_ptr,Lx,+1,-1),-1,thrust::maximum<int>());
			return thrust::make_pair(bottom,top);
		}

		float local_magnetization(int x, int y){ return d_phi[(x+Lx*y)]; }

		thrust::tuple<int,int,int,int,int> detect_wall(int x1, int x2, int y1, int y2)
		{
			// counted first, so the buffer is only as large as the wall
			// (rather than a whole extra field's worth of GPU memory)
			is_wall_smooth is_wall(phi_ptr,Lx,Ly,tilt,x1,x2,y1,y2);
			int num_wall_points = thrust::count_if(
				thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2), is_wall);
			d_wall_site_indices.resize(num_wall_points);
			thrust::copy_if(thrust::make_counting_iterator(0), thrust::make_counting_iterator(L2),
				d_wall_site_indices.begin(), is_wall);

			int area_positive = thrust::count_if(thrust::device, phi_ptr, phi_ptr+L2, is_positive());
			int area_negative = L2 - area_positive;

			thrust::pair<thrust::device_vector<int>::iterator, thrust::device_vector<int>::iterator> result =
				thrust::minmax_element(d_wall_site_indices.begin(), d_wall_site_indices.end());

			wall_last_index = num_wall_points ? int(*result.second) : -1;
			wall_first_index = num_wall_points ? int(*result.first) : -1;

			int last_y=int(wall_last_index/Lx);
			int first_y=int(wall_first_index/Lx);

			return thrust::tuple<int,int,int,int,int>(num_wall_points,area_positive,area_negative,first_y,last_y);
		}

		// saves the domain-wall coordinates (the "critical configuration"
		// once called at h=h_d) restricted to x in (x1,x2), y in (y1,y2)
		int print_wall(std::ofstream &fout, int x1, int x2, int y1, int y2)
		{
			thrust::tuple<int,int,int,int,int> stats = detect_wall(x1, x2, y1, y2);
			int num_wall_points=thrust::get<0>(stats);
			int area_positive=thrust::get<1>(stats);
			int area_negative=thrust::get<2>(stats);

			std::cout << "# " << num_wall_points << " " << area_positive << " " << area_negative
				<< " " << wall_first_index << " " << wall_last_index << std::endl;
			fout << "# " << num_wall_points << " " << area_positive << " " << area_negative
				<< " " << wall_first_index << " " << wall_last_index << std::endl;

			thrust::host_vector<int> wall_points(d_wall_site_indices);
			d_wall_site_indices.clear();
			d_wall_site_indices.shrink_to_fit();

			for(int i=0;i<num_wall_points;i++){
				int x=wall_points[i]%Lx;
				int y=int(wall_points[i]/Lx);
				fout << x << " " << y << std::endl;
			}
			fout << std::endl << std::endl;

			return num_wall_points;
		}

		// per-column and per-row magnetization profile of the whole field:
		// line i holds column i's and row i's sums (nan past Lx or Ly).
		// Computed on the host, so it costs no GPU memory.
		void print_magnetization_profile(std::ofstream &fout)
		{
			thrust::host_vector<float> h_phi(d_phi,d_phi+L2);
			std::vector<double> mag_by_x(Lx,0.0), mag_by_y(Ly,0.0);
			for(int y=0;y<Ly;y++)
				for(int x=0;x<Lx;x++){
					float v=h_phi[x+(size_t)Lx*y];
					mag_by_x[x]+=v; mag_by_y[y]+=v;
				}
			for(int i=0;i<std::max(Lx,Ly);i++){
				if(i<Lx) fout << float(mag_by_x[i]); else fout << "nan";
				fout << " ";
				if(i<Ly) fout << float(mag_by_y[i]); else fout << "nan";
				fout << std::endl;
			}
			fout << "\n" << std::endl;
		}

		// the same for box rows y0..y0+n-1 only (a band around the wall,
		// for long series of snapshots); read_field(path, Lx) in
		// scripts/wall_contour.py reads it as an n x Lx field
		void print_rows_binary(std::ofstream &fout, int y0, int n)
		{
			thrust::host_vector<float> h_rows(d_phi+(size_t)Lx*y0,d_phi+(size_t)Lx*(y0+n));
			fout.write(reinterpret_cast<const char*>(h_rows.data()),sizeof(float)*(size_t)Lx*n);
		}

		// raw float32 dump of the whole field, row-major (index x+y*Lx, Ly
		// rows of Lx), for
		// offline contour extraction (scripts/wall_contour.py); fout must be
		// opened in binary mode
		// sites with phi > 0, on the host
		std::vector<char> positive_mask()
		{
			thrust::host_vector<float> h_phi(d_phi,d_phi+L2);
			std::vector<char> m(L2);
			for(size_t i=0;i<size_t(L2);i++) m[i]=h_phi[i]>0;
			return m;
		}
		void print_field_binary(std::ofstream &fout)
		{
			thrust::host_vector<float> h_phi(d_phi,d_phi+L2);
			fout.write(reinterpret_cast<const char*>(h_phi.data()),sizeof(float)*L2);
		}

		// reads a field written by print_field_binary
		void read_field_binary(std::ifstream &fin)
		{
			thrust::host_vector<float> h_phi(L2);
			fin.read(reinterpret_cast<char*>(h_phi.data()),sizeof(float)*L2);
			thrust::copy(h_phi.begin(),h_phi.end(),d_phi);
		}

		void print_config(std::ofstream &fout)
		{
			for(int i=0;i<Ly;i++){
				for(int j=0;j<Lx-1;j++) fout << d_phi[j+i*Lx] << " ";
				fout << d_phi[Lx-1+i*Lx] << "\n";
			}
			fout << "\n" << std::endl;
		}

		void print_config_linear(std::ofstream &fout)
		{
			for(int i=0;i<L2;i++) fout << d_phi[i] << std::endl;
			fout << "\n" << std::endl;
		}

		void read_config_linear(std::ifstream &fin)
		{
			float x;
			for(int i=0;i<L2;i++){ fin >> x; d_phi[i]=x; }
		}
};
