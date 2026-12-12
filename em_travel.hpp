#pragma once
#include <cmath>
#include <vector>
#include <queue>
#include <functional>
#include <utility>
#include <algorithm>
namespace em {
// Оптическая длина в плоскости луча: dt² = dr²/f² + r² dθ²/f, f = 1−2/r.
// Сетка q=log(r−2) разрешает пригоризонтную область без пересечения горизонта.
constexpr int nRadius=257, nAngle=361, tableSize=nRadius*nAngle;
constexpr double qMin=-6, dq=0.04, da=6.28318530717958647692/(nAngle-1);
inline std::vector<float> makeTravelTimes() {
    std::vector<float> times(2*tableSize,1e9f);
    for(int source=0;source<2;++source) {
        float* t=times.data()+source*tableSize;
        using Item=std::pair<float,int>;
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
        double rs=source?14:9;
        int base=int((std::log(rs-2)-qMin)/dq);
        for(int i=base;i<=base+1;++i) {
            double r=2+std::exp(qMin+i*dq);
            t[i*nAngle]=float(std::abs(r-rs+2*std::log((r-2)/(rs-2))));
            queue.emplace(t[i*nAngle],i*nAngle);
        }
        // Кэшируем веса рёбер: метрика зависит только от радиуса.
        float cost[nRadius][7][7]{};
        for(int i=0;i<nRadius;++i) for(int u=-3;u<=3;++u) for(int v=-3;v<=3;++v) {
            double r=2+std::exp(qMin+(i+0.5*u)*dq);
            cost[i][u+3][v+3]=float(r*std::hypot(u*dq,v*da/std::sqrt(1-2/r)));
        }
        while(!queue.empty()) {
            auto [time,index]=queue.top(); queue.pop();
            if(time!=t[index]) continue;
            int i=index/nAngle,j=index%nAngle;
            for(int u=-3;u<=3;++u) for(int v=-3;v<=3;++v) {
                int a=i+u,b=j+v;
                if(a<0 || a>=nRadius || b<0 || b>=nAngle) continue;
                int next=a*nAngle+b;
                float candidate=time+cost[i][u+3][v+3];
                if(candidate<t[next]) {
                    t[next]=candidate; queue.emplace(candidate,next);
                }
            }
        }
    }
    return times;
}
}
