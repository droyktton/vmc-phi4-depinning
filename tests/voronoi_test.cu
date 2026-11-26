// Checks of the Voronoi disorder (misistema.h, voronoi_disorder):
//  1. the ring search with early stop gives the same node as a brute-force
//     scan of all buckets within kfull rings, for every site of the box;
//  2. a box shifted by row_offset rows holds the same disorder as the
//     corresponding rows of a taller box (the conveyor of main_vd.cu);
//  3. cell statistics: mean area ~ lambda^2 and Var(A)/<A>^2 ~ 0.280
//     (Poisson-Voronoi in 2D), from the cells that don't touch the box's
//     top or bottom rows.
// Build: make voronoi_test AMPDIS=0.3; run: ./voronoi_test [L]
#include "misistema.h"
#include <map>
#include <cstdio>

struct fill_op {
	int Lx, nbx, kfull; long ro; double lambda; unsigned long seed; unsigned long long *ids;
	__device__ float operator()(int i){
		unsigned long long id;
		float r=voronoi_disorder(i%Lx, long(i/Lx)+ro, Lx, nbx, lambda, seed, kfull, &id);
		ids[i]=id; return r;
	}
};

int run(int L, int Ly, long ro, double lambda, int kfull, unsigned long seed,
	thrust::host_vector<float> &r, thrust::host_vector<unsigned long long> &id)
{
	int nbx=std::max(1,int(lround(L/lambda)));
	thrust::device_vector<float> dr(long(L)*Ly);
	thrust::device_vector<unsigned long long> did(long(L)*Ly);
	fill_op f={L,nbx,kfull,ro,lambda,seed,thrust::raw_pointer_cast(did.data())};
	thrust::transform(thrust::make_counting_iterator(0),thrust::make_counting_iterator(L*Ly),dr.begin(),f);
	r=dr; id=did; return nbx;
}

int main(int argc, char **argv)
{
	int L=argc>1 ? atoi(argv[1]) : 256;
	int fails=0;
	double lambdas[]={1,4,8,32};
	for(double lambda: lambdas){
		thrust::host_vector<float> r,rb,r2,rs; thrust::host_vector<unsigned long long> id,idb,id2,ids;
		int nbx=run(L,L,0,lambda,0,7,r,id);
		int kfull=std::min(int(4*ceil(4.0*lambda/(double(L)/nbx))),nbx); // >> the largest empty radius
		run(L,L,0,lambda,kfull,7,rb,idb);
		long nd=0; for(long i=0;i<long(L)*L;i++) if(id[i]!=idb[i] || r[i]!=rb[i]) nd++;
		// conveyor: box at row offset 96 vs rows 96.. of a taller box
		run(L,L+96,0,lambda,0,7,r2,id2); run(L,L,96,lambda,0,7,rs,ids);
		long ns=0; for(long i=0;i<long(L)*L;i++) if(rs[i]!=r2[i+96L*L]) ns++;
		// cells
		std::map<unsigned long long,long> area; std::map<unsigned long long,bool> edge;
		for(long i=0;i<long(L)*L;i++){ area[id[i]]++; long y=i/L; if(y==0||y==L-1) edge[id[i]]=true; }
		double s1=0,s2=0; long n=0;
		for(auto &a: area) if(!edge.count(a.first)){ s1+=a.second; s2+=double(a.second)*a.second; n++; }
		double m=s1/n, v=s2/n-m*m;
		printf("lambda=%g bucket=%g kfull=%d: brute-force mismatches %ld, conveyor mismatches %ld, cells %zu (L^2/lambda^2 = %.0f), interior <A>/lambda^2 = %.3f, Var(A)/<A>^2 = %.3f\n",
			lambda,double(L)/nbx,kfull,nd,ns,area.size(),double(L)*L/(lambda*lambda),m/(lambda*lambda),v/(m*m));
		fails+= (nd>0) + (ns>0);
	}
	printf(fails ? "FAILED\n" : "OK\n");
	return fails>0;
}
