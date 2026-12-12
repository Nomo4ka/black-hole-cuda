#define NOMINMAX
#define UNICODE
#define BLACK_HOLE_CUDA
#include <windows.h>
#include <algorithm>
#include <cstdio>
#include "../em_window.hpp"
int main() {
    em::DiskPlasma ordinary,fine,noField;
    for(auto& t:noField.tubes)t.stiffness=0;
    for(int i=0;i<1600;++i){ordinary.step(.075);fine.step(.0375);fine.step(.0375);noField.step(.075);}
    printf("120 M: events=%d fine=%d zeroField=%d first=%.4f fineFirst=%.4f firstEnergy=%.8f\n",ordinary.events,fine.events,noField.events,ordinary.first.time,fine.first.time,ordinary.first.energy);
    if(!ordinary.events || fine.events!=ordinary.events || noField.events || ordinary.first.energy<=0) return 20;
    em::FieldView v;
    v.render();
    if (!v.accelerated) return 1;
    auto first=v.pixels;
    v.tilt=1.1f; v.render(); if(v.pixels==first) return 2;
    auto tilted=v.pixels;
    v.span=56; v.render(); if(v.pixels==tilted) return 3;
    auto before=v.pixels;
    for(int i=0;i<200;++i) v.step();
    v.render(); if(before==v.pixels) return 4;
    for(int i=0;i<320;++i) v.step();
    v.render(); auto both=v.pixels;
    v.secondary=false; v.render(); int changed=0;
    for(size_t i=0;i<both.size();++i) if(both[i]!=v.pixels[i]) ++changed;
    if(!changed) return 11;
    float row=float((std::log(7.)-em::qMin)/em::dq);
    printf("t=%.2f: changed pixels=%d; r=9 angle=120: %.3f, %.3f M\n",v.wave.time(),changed,em::arrival(v.travel.data(),row,120),em::arrival(v.travel.data(),row,240));
    auto curved=v.pixels; v.gravity=false; v.render(); if(curved==v.pixels) return 9;
    double worst=0;
    for(int k=0;k<2;++k) for(int i=0;i<em::nRadius;++i) {
        double r=2+std::exp(em::qMin+i*em::dq), rs=k?14:9;
        double exact=std::abs(r-rs+2*std::log((r-2)/(rs-2)));
        worst=std::max(worst,std::abs(v.travel[k*em::tableSize+i*em::nAngle]-exact));
    }
    printf("Maximum radial error %.5f M\n",worst);
    if(worst>0.1) return 10;
    auto electric=v.pixels;
    v.disk=false; v.magnetic=true; v.render(); if(v.pixels==electric) return 5;
    auto volume=v.pixels;
    v.volume=false; v.render(); if(v.pixels==volume) return 6;
    if(!v.accelerated) return 7;
    v.accelerated=false; v.volume=true; v.render();
    if(v.imageSide!=192) return 8;
    puts("PASS: GPU orbit, zoom, propagation, components, slice and CPU fallback");
}




