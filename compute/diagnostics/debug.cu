// Standalone checkout fallback. The original compute/debug folder is gitignored.
// Download these arrays only when the user explicitly enables diagnostics.
#include "debug.cuh"
#include "state.cuh"
#include <algorithm>
#include <vector>

void debugfluid(bool enabled) {
    const int count=settings.count;
    if(!enabled || !settings.sph || count<=0) return;
    static std::vector<float4> p,v;
    static std::vector<int> neighbors;
    p.resize(count);
    v.resize(count);
    neighbors.resize(count);
    if(!geterror("density",cudaMemcpy(p.data(),positions_sorted,count*sizeof(float4),cudaMemcpyDeviceToHost)) ||
       !geterror("near density",cudaMemcpy(v.data(),velocity_sorted,count*sizeof(float4),cudaMemcpyDeviceToHost)) ||
       !geterror("neighbors",cudaMemcpy(neighbors.data(),ncount,count*sizeof(int),cudaMemcpyDeviceToHost))) return;
    settings.min_density=settings.max_density=p.front().w;
    settings.min_neardensity=settings.max_neardensity=v.front().w;
    settings.min_n=settings.max_n=neighbors.front();
    double density=0,nearDensity=0,total=0;
    for(int i=0;i<count;++i) {
        density+=p[i].w;
        nearDensity+=v[i].w;
        total+=neighbors[i];
        settings.min_density=std::min(settings.min_density,p[i].w);
        settings.max_density=std::max(settings.max_density,p[i].w);
        settings.min_neardensity=std::min(settings.min_neardensity,v[i].w);
        settings.max_neardensity=std::max(settings.max_neardensity,v[i].w);
        settings.min_n=std::min(settings.min_n,neighbors[i]);
        settings.max_n=std::max(settings.max_n,neighbors[i]);
    }
    settings.avg_density=float(density/count);
    settings.avg_neardensity=float(nearDensity/count);
    settings.avg_n=int(total/count);
    settings.compression=settings.rest_density>0 ?
        std::max(0.f,settings.max_density/settings.rest_density-1.f) : 0.f;
}
