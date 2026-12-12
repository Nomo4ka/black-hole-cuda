#include "../mhd.hpp"
#include <cuda_runtime_api.h>
#include <vector>
#include <cmath>
#include <cstdio>
int main(){
 mhd::Grid g; if(!g.start())return 1;
 std::vector<mhd::Cell> state(mhd::cells);
 std::vector<unsigned> pic(384*384),initial;
 for(int n=0;n<=1000;++n){
 if(n%500==0){
 if(cudaMemcpy(state.data(),g.a,state.size()*sizeof(mhd::Cell),cudaMemcpyDeviceToHost)!=cudaSuccess)return 2;
 double inward=0,mass=0,bpert=0,vertical=0,maxc=0,ring=0;
 for(int i=0;i<mhd::cells;++i){
 auto c=state[i];
 if(!std::isfinite(c.density)||c.density<=0||!std::isfinite(c.psi))return 3;
 double b2=0,vmax=0;
 for(int k=0;k<3;++k){if(!std::isfinite(c.m[k])||!std::isfinite(c.b[k]))return 4;b2+=c.b[k]*c.b[k];vmax=std::max(vmax,double(std::abs(c.m[k])/c.density));}
 maxc=std::max(maxc,vmax+std::sqrt(.01+b2/c.density));
 double x=(i%mhd::nx+.5-mhd::nx/2)*mhd::spacing,y=(i/mhd::nx%mhd::ny+.5-mhd::ny/2)*mhd::spacing,r=std::hypot(x,y);
 if(r>5.8 && r<6.2)inward-=(x*c.m[0]+y*c.m[1])/r*.16;
 mass+=c.density; bpert+=b2-c.b[2]*c.b[2]; vertical+=c.m[2]*c.m[2]/c.density;
 }
 printf("t=%.1f inward6=%.5f rmsVz=%.5f horizontalB2=%.6f speed=%.4f\n",n*.04,inward,sqrt(vertical/mass),bpert,maxc);
 if(!g.render(pic.data(),384,.6,.32,48,0))return 5;
 if(!n)initial=pic;else if(initial==pic || inward<=0 || bpert<=0 || maxc*3*.04/.4>=1)return 6;
 }
 if(n<1000 && !g.advance())return 7;
 }
 auto last=pic;
 for(int k=1;k<=2;++k){if(!g.render(pic.data(),384,.6,.32,48,k)||pic==last)return 8;last=pic;}
 if(!g.start()||!g.render(pic.data(),384,.6,.32,48,0)||pic!=initial)return 9;
 puts("PASS");
}
