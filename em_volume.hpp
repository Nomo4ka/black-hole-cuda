#pragma once
#include <cmath>
#include "em_travel.hpp"
#include "em_plasma.hpp"

namespace em {
constexpr int shellCount = 96;
constexpr float outerRadius = 46.0f;
constexpr float shellWidth = (outerRadius-2.0f)/shellCount;
struct Orbit {
    float sinTilt, cosTilt, span;
    bool plasma{}, secondary{true};
    const float* travel{};
    float sinYaw{}, cosYaw{};
    struct Pulse { float x,y,age,invR,gain; int table; };
    Pulse pulses[96]{};
    struct Foot { float x,y,stress; };
    Foot feet[8]{};
    int count{};
};
// Вспышки локального тока в двух вращающихся участках тонкого диска.
// Координаты центра пакета фиксируются в момент испускания.
inline void diskEmission(Orbit& camera,const DiskPlasma& plasma,float yaw,bool single=false) {
    camera.plasma=true;
    camera.sinYaw=std::sin(yaw); camera.cosYaw=std::cos(yaw);
    int foot=0;
    for(const auto& tube:plasma.tubes) {
        for(int ring=0;ring<2;++ring) {
            double r=ring?14:9, phase=ring?tube.outer:tube.inner;
            camera.feet[foot++]={float(r*std::cos(phase)),float(r*std::sin(phase)),float(std::abs(tube.twist)/tube.limit)};
        }
    }
    auto append=[&](const DiskPlasma::Flash& f) {
        double r=f.ring?14:9;
        camera.pulses[camera.count++]={float(r*std::cos(f.phase)),float(r*std::sin(f.phase)),
            float(plasma.time-f.time),float(1/r),float(std::sqrt(f.energy/0.0007)),f.ring?tableSize:0};
    };
    if(single) {
        if(plasma.events) append(plasma.first);
    } else {
        for(auto it=plasma.history.rbegin();it!=plasma.history.rend() && camera.count<96;++it) append(*it);
    }
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline float arrival(const float* table,float row,float col) {
    int i=int(row);
    col=fminf(nAngle-1.0001f,col);
    int j=int(col);
    const float* t=table+i*nAngle+j;
    float a=t[0]+(col-j)*(t[1]-t[0]);
    float b=t[nAngle]+(col-j)*(t[nAngle+1]-t[nAngle]);
    return a+(row-i)*(b-a);
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline float packet(float lag) {
    if(lag<0 || lag>=4) return 0;
    float env=sinf(0.78539816f*lag);
    return env*env*sinf(2.4f*lag);
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned diskPixel(float x,float y,Orbit const& c) {
    float b2=x*x+y*y;
    if (b2>=46*46) return 0x080c16;
    float start=sqrtf(46*46-b2);
    float stop=b2<4 ? sqrtf(4-b2) : -start;
    float red=0,green=0,blue=0,trans=1;
    for(float d=start-0.2f;d>=stop;d-=0.4f) {
        float h=d*c.cosTilt-y*c.sinTilt;
        float z=d*c.sinTilt+y*c.cosTilt;
        float px=h*c.cosYaw-x*c.sinYaw, py=h*c.sinYaw+x*c.cosYaw;
        float rho2=px*px+py*py;
        float disk=(rho2>36 && rho2<324 && fabsf(z)<1) ? 0.21f*(1-fabsf(z)) : 0;
        float field=0,echo=0,spot=0;
        if(disk>0) for(const auto& foot:c.feet) {
            float dx=px-foot.x,dy=py-foot.y;
            spot+=0.24f*(0.1f+foot.stress)*fmaxf(0,1-(dx*dx+dy*dy+z*z)/2);
        }
        float r=sqrtf(rho2+z*z);
        if(r<=2) continue;
        float row=c.travel ? fminf(nRadius-1.001f,fmaxf(0,(logf(r-2)-float(qMin))/float(dq))) : 0;

        for(int j=0;j<c.count;++j) {
            auto p=c.pulses[j];
            float dx=px-p.x,dy=py-p.y;
            float radius=sqrtf(dx*dx+dy*dy+z*z);
            float travelTime=radius;
            float angular=p.gain*sqrtf(dx*dx+dy*dy)/((radius+0.1f)*(1+radius));
            if(c.travel) {
                float cosine=(px*p.x+py*p.y)*p.invR/r;
                float col=fminf(nAngle-1.001f,acosf(fminf(1,fmaxf(-1,cosine)))/float(da));
                const float* table=c.travel+p.table;
                travelTime=arrival(table,row,col);
                // Развёрнутый угол сохраняет второй класс обхода в той же плоскости.
                if(c.secondary)
                    echo+=angular*packet(p.age-arrival(table,row,nAngle-1-col));
            }
            field+=angular*packet(p.age-travelTime);
            if (radius<2 && p.age<4) spot+=p.gain*(1-radius/2)*(1-p.age/4);
        }
        float wave=fabsf(field)*0.82f;
        float later=fabsf(echo)*0.82f;
        float norm=disk+wave+spot+later;
        float weight=trans/(1+sqrtf(1+norm));
        weight/=sqrtf(1+norm);
        red+=weight*(disk*190+spot*255+later*180+wave*(field>0?255:38));
        green+=weight*(disk*104+spot*242+later*65+wave*(field>0?75:165));
        blue+=weight*(disk*32+spot*185+later*255+wave*(field>0?53:255));
        trans-=weight*norm;
        if(trans<0.015f) break;
    }
    float bg=b2<4 ? 1.f : 9.f;
    return (unsigned(red+trans*bg)<<16)|(unsigned(green+trans*bg)<<8)|unsigned(blue+trans*bg);
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned volumePixel(int pixel, int side, Orbit camera, const float* strength, bool magnetic) {
    // Ортографический луч пересекает сферические слои от наблюдателя вглубь.
    float x = ((pixel%side + 0.5f)/side - 0.5f)*camera.span;
    float y = (0.5f - (pixel/side + 0.5f)/side)*camera.span;
    if (camera.plasma) return diskPixel(x,y,camera);
    float b2 = x*x+y*y;
    float nearRadius = sqrtf(b2);
    float red=0, green=0, blue=0, trans=1;
    for (int pass=0; pass<2; ++pass) {
        if (pass && b2<4) break; // Горизонт скрывает дальнюю половину луча.
        for (int j=0; j<shellCount; ++j) {
            int k = pass ? j : shellCount-1-j;
            float inner = 2+k*shellWidth;
            float outer = inner+shellWidth;
            if (outer<=nearRadius || strength[k]==0) continue;
            float front = sqrtf(fmaxf(0,outer*outer-b2));
            float back = sqrtf(fmaxf(0,inner*inner-b2));
            float depth = (pass ? -0.5f : 0.5f)*(front+back);
            float cosTheta = (y*camera.cosTilt+depth*camera.sinTilt)/sqrtf(b2+depth*depth);
            float v = strength[k]*(magnetic ? sqrtf(fmaxf(0,1-cosTheta*cosTheta)) : cosTheta);
            float optical = fabsf(v)*16*(front-back);
            float weight = trans*optical/(1+optical);
            red += weight*(v>0 ? 255 : 42);
            green += weight*(v>0 ? 141 : 166);
            blue += weight*(v>0 ? 48 : 255);
            trans -= weight;
        }
    }
    float bg = b2<4 ? 1.f : 11.f;
    return (unsigned(red+trans*bg)<<16) | (unsigned(green+trans*bg)<<8) |
           unsigned(blue+trans*(b2<4 ? 2 : 21));
}
}
