#pragma once
#include <array>
#include <cmath>
#include <deque>
#include <algorithm>
namespace em {
// Два кольца плазмы связаны магнитными трубками. Углы отсчитываются
// в инерциальной системе, закрутка — от последнего пересоединения.
struct DiskPlasma {
    struct Tube {
        double inner,outer,wi,wo,twist,stiffness,limit;
    };
    struct Flash { double time,phase,energy; int ring; };
    std::array<Tube,4> tubes{};
    std::deque<Flash> history;
    Flash first{};
    int events{};
    double time{};
    static constexpr double innerInertia=81, outerInertia=196;
    DiskPlasma() {
        for(int i=0;i<4;++i) {
            double phase=1.57079632679*i;
            tubes[i]={phase,phase,1./27,1./std::sqrt(2744.),
                      0.,0.055+0.008*i,0.22+0.087*i};
        }
    }
    void step(double dt) {
        time+=dt;
        for(auto& t:tubes) {
            double torque=t.stiffness*t.twist;
            // Парные магнитные моменты противоположны. Фоновый диск
            // обменивается моментом с участками за время релаксации 35 M.
            t.wi+=dt*((1./27-t.wi)/35.-torque/innerInertia);
            t.wo+=dt*((1./std::sqrt(2744.)-t.wo)/35.+torque/outerInertia);
            t.inner+=dt*t.wi; t.outer+=dt*t.wo;
            t.twist+=dt*(t.wi-t.wo);
            if(t.stiffness<=0 || std::abs(t.twist)<t.limit) continue;
            double energy=0.5*t.stiffness*t.twist*t.twist;
            t.twist*=0.15;
            energy-=0.5*t.stiffness*t.twist*t.twist;
            // Освободившаяся энергия делится между концами трубки.
            for(int ring=0;ring<2;++ring) {
                Flash flash{time,ring?t.outer:t.inner,0.5*energy,ring};
                history.push_back(flash);
                if(events==0 && ring==0) first=flash;
            }
            ++events;
        }
        while(!history.empty() && time-history.front().time>128) history.pop_front();
    }
};
}
