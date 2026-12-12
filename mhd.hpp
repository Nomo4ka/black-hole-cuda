#pragma once
namespace mhd {
struct Cell { float density,m[3],b[3],psi; };
constexpr int nx=96, ny=96, nz=32, cells=nx*ny*nz;
constexpr float spacing=0.4f, dt=0.04f;
struct Grid {
    Cell *a{}, *b{};
    unsigned* image{};
    float* samples{};
    int steps{};
    bool start();
    bool advance();
    bool render(unsigned*,int,float,float,float,int);
    ~Grid();
};
}
