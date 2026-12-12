#include "mhd.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <utility>
namespace mhd {
__device__ int index(int x,int y,int z) {
    return (min(nz-1,max(z,0))*ny+min(ny-1,max(y,0)))*nx+min(nx-1,max(x,0));
}
__device__ Cell background() {
    Cell c{}; c.density=.025f; c.b[2]=.009f; return c;
}
__global__ void init(Cell* grid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells) return;
    float x=(i%nx+.5f-nx/2)*spacing,y=(i/nx%ny+.5f-ny/2)*spacing,z=(i/(nx*ny)+.5f-nz/2)*spacing;
    float r=hypotf(x,y), phi=atan2f(y,x);
    Cell c=background();
    float layer=expf(-powf((r-10)/5,4)-z*z/2.5f);
    if(r>2.6f) {
        c.density+=layer*(1+.18f*cosf(3*phi+.65f*r)+.11f*sinf(7*phi-z));
        float az=.96f/sqrtf(r), radial=-.025f+.045f*sinf(4*phi+.7f*z);
        c.m[0]=layer*(az*(-y)+radial*x)/r;
        c.m[1]=layer*(az*x+radial*y)/r;
        c.m[2]=layer*.045f*cosf(5*phi+.4f*r);
    }
    grid[i]=c;
}
// Изотермические потоки идеальной МГД и гиперболическая очистка div B.
__device__ Cell flux(Cell u,int d) {
    Cell f{}; float inv=1/u.density,v=u.m[d]*inv,b2=0;
    for(int k=0;k<3;++k)b2+=u.b[k]*u.b[k];
    f.density=u.m[d];
    for(int k=0;k<3;++k) {
        f.m[k]=u.m[k]*v-u.b[k]*u.b[d]+(k==d? .01f*u.density+.5f*b2:0);
        f.b[k]=k==d?u.psi:u.b[k]*v-u.m[k]*inv*u.b[d];
    }
    f.psi=u.b[d];
    return f;
}
__device__ float speed(Cell c,int d) {
    float b2=0; for(int k=0;k<3;++k)b2+=c.b[k]*c.b[k];
    return fmaxf(1,fabsf(c.m[d])/c.density+sqrtf(.01f+b2/c.density));
}
// Сумма двух потоков Русанова по одной координате.
__device__ float delta(float l,float c,float r,float fl,float fr,float sl,float sr) {
    return .5f*dt/spacing*(fl-fr+sr*(r-c)-sl*(c-l));
}
__global__ void evolve(const Cell* old,Cell* next,int step) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells)return;
    int x=i%nx,y=i/nx%ny,z=i/(nx*ny);
    float X=(x+.5f-nx/2)*spacing,Y=(y+.5f-ny/2)*spacing,Z=(z+.5f-nz/2)*spacing;
    float r=sqrtf(X*X+Y*Y+Z*Z);
    if(r<2.6f){next[i]=background();return;}
    Cell c=old[i], n=c;
    for(int d=0;d<3;++d) {
        int dx=d==0,dy=d==1,dz=d==2;
        Cell l=old[index(x-dx,y-dy,z-dz)], h=old[index(x+dx,y+dy,z+dz)];
        Cell fl=flux(l,d),fr=flux(h,d);
        float sc=speed(c,d),sl=fmaxf(sc,speed(l,d)),sr=fmaxf(sc,speed(h,d));
        n.density+=delta(l.density,c.density,h.density,fl.density,fr.density,sl,sr);
        n.psi+=delta(l.psi,c.psi,h.psi,fl.psi,fr.psi,sl,sr);
        for(int k=0;k<3;++k){
            n.m[k]+=delta(l.m[k],c.m[k],h.m[k],fl.m[k],fr.m[k],sl,sr);
            n.b[k]+=delta(l.b[k],c.b[k],h.b[k],fl.b[k],fr.b[k],sl,sr);
        }
    }
    float g=-dt*c.density/(r*r*r);
    n.m[0]+=g*X; n.m[1]+=g*Y; n.m[2]+=g*Z;
    // Крупномасштабное возбуждение вихрей с пространственно переменной фазой.
    float drive=dt*.015f*fmaxf(0,c.density-.025f),t=step*dt;
    n.m[0]+=drive*sinf(.56f*Y+.42f*Z+.073f*t);
    n.m[1]+=drive*cosf(.64f*X-.31f*Z-.085f*t);
    n.m[2]+=drive*.65f*sinf(.53f*X+.61f*Y+.063f*t);
    n.psi*=.96f;
    n.density=fmaxf(n.density,.005f);
    next[i]=n;
}
__device__ float vel(const Cell* a,int i,int k){return a[i].m[k]/a[i].density;}
// Вычисляем диагностический цвет один раз на ячейку, затем интерполируем
// непрозрачность и взвешенную яркость в каждой точке луча.
__global__ void prepare(const Cell* a,float2* samples,int mode) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells)return;
    int x=i%nx,y=i/nx%ny,z=i/(nx*ny);
    float X=(x+.5f-nx/2)*spacing,Y=(y+.5f-ny/2)*spacing;
    Cell c=a[index(x,y,z)];
    float weight=fmaxf(0,c.density-.033f)*.1f;
    float value=0;
    if(mode==0) value=fminf(1,fmaxf(0,-(X*c.m[0]+Y*c.m[1])/(fmaxf(1,hypotf(X,Y))*c.density)*9));
    if(mode==1){
        float curl=(vel(a,index(x+1,y,z),1)-vel(a,index(x-1,y,z),1)
                    -vel(a,index(x,y+1,z),0)+vel(a,index(x,y-1,z),0))/(2*spacing);
        value=fminf(1,fabsf(curl)*7);
    }
    if(mode==2)value=fminf(1,sqrtf(c.b[0]*c.b[0]+c.b[1]*c.b[1]+c.b[2]*c.b[2])*50);
    samples[i]=make_float2(weight,weight*value);
}
__device__ float2 sampleDisk(const float2* samples,float x,float y,float z) {
    int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z));
    float fx=x-ix,fy=y-iy,fz=z-iz;
    float2 result=make_float2(0,0);
    for(int k=0;k<2;++k) for(int j=0;j<2;++j) for(int i=0;i<2;++i) {
        float w=(i?fx:1-fx)*(j?fy:1-fy)*(k?fz:1-fz);
        float2 point=samples[index(ix+i,iy+j,iz+k)];
        result.x+=w*point.x;
        result.y+=w*point.y;
    }
    return result;
}
__global__ void frame(const float2* samples,unsigned* out,int side,float yaw,float tilt,float span) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=side*side)return;
    float u=((i%side+.5f)/side-.5f)*span,v=(.5f-(i/side+.5f)/side)*span;
    float sy=sinf(yaw),cy=cosf(yaw),st=sinf(tilt),ct=cosf(tilt),tr=1;
    float red=0,green=0,blue=0;
    for(float d=29;d>=-29 && tr>.012f;d-=.3f){
        float h=d*ct-v*st,X=h*cy-u*sy,Y=h*sy+u*cy,Z=d*st+v*ct;
        if(X*X+Y*Y+Z*Z<4){tr=0;break;}
        int x=int(floorf(X/spacing+nx/2)),y=int(floorf(Y/spacing+ny/2)),z=int(floorf(Z/spacing+nz/2));
        if(x<0||x>=nx||y<0||y>=ny||z<0||z>=nz)continue;
        float2 point=sampleDisk(samples,X/spacing+nx/2-.5f,Y/spacing+ny/2-.5f,Z/spacing+nz/2-.5f);
        float weight=point.x;
        float value=point.y/fmaxf(weight,1e-10f);
        float alpha=weight/(1+weight);
        red+=tr*alpha*(50+200*value); green+=tr*alpha*(100+92*value);
        blue+=tr*alpha*(210-150*value); tr*=1-alpha;
    }
    out[i]=(unsigned(red+6*tr)<<16)|(unsigned(green+9*tr)<<8)|unsigned(blue+16*tr);
}
bool Grid::start(){
    if(!a && cudaMalloc(&a,cells*sizeof(Cell))!=cudaSuccess)return false;
    if(!b && cudaMalloc(&b,cells*sizeof(Cell))!=cudaSuccess)return false;
    if(!samples && cudaMalloc(&samples,cells*sizeof(float2))!=cudaSuccess)return false;
    if(!image && cudaMalloc(&image,512*512*sizeof(unsigned))!=cudaSuccess)return false;
    init<<<(cells+255)/256,256>>>(a);steps=0;
    return cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess;
}
bool Grid::advance(){
    evolve<<<(cells+255)/256,256>>>(a,b,steps);
    if(cudaGetLastError()!=cudaSuccess)return false;
    ++steps;std::swap(a,b);return true;
}
bool Grid::render(unsigned* host,int side,float yaw,float tilt,float span,int mode){
    auto* volume=reinterpret_cast<float2*>(samples);
    prepare<<<(cells+255)/256,256>>>(a,volume,mode);
    if(cudaGetLastError()!=cudaSuccess)return false;
    frame<<<(side*side+255)/256,256>>>(volume,image,side,yaw,tilt,span);
    return cudaGetLastError()==cudaSuccess && cudaMemcpy(host,image,side*side*sizeof(unsigned),cudaMemcpyDeviceToHost)==cudaSuccess;
}
Grid::~Grid(){if(a)cudaFree(a);if(b)cudaFree(b);if(image)cudaFree(image);if(samples)cudaFree(samples);}
}
