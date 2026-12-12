#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define LENS_HD __host__ __device__
#else
#define LENS_HD
#endif

namespace lens {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double criticalImpact = 5.196152422706631881;
inline constexpr double diskInner = 6.0;
inline constexpr double diskOuter = 18.0;

struct Pixel {
    std::uint8_t red;
    std::uint8_t green;
    std::uint8_t blue;
};
static_assert(sizeof(Pixel) == 3);

template<class T>
struct Vec3 {
    T x;
    T y;
    T z;
};

template<class T>
struct View {
    Vec3<T> radial;
    Vec3<T> right;
    Vec3<T> up;
    T radius;
    T lapse;
    T halfHeight;
    T aspect;
    T diskTime{};
    T spin{};
    bool jets{};
};
static_assert(std::is_trivially_copyable_v<View<double>>);

template<class T, class U>
LENS_HD constexpr View<T> castView(const View<U>& source) {
    const auto vector = [](const Vec3<U>& v) {
        return Vec3<T>{static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z)};
    };
    return {vector(source.radial), vector(source.right), vector(source.up),
            static_cast<T>(source.radius), static_cast<T>(source.lapse),
            static_cast<T>(source.halfHeight), static_cast<T>(source.aspect),
            static_cast<T>(source.diskTime),static_cast<T>(source.spin),source.jets};
}

LENS_HD constexpr Pixel shadowPixel() {
    return {2, 4, 8};
}

// Варианты для float удерживают обычные лучи в одинарной точности на GPU.
LENS_HD inline float root(float x) { return ::sqrtf(x); }
LENS_HD inline double root(double x) { return ::sqrt(x); }
LENS_HD inline float sine(float x) { return ::sinf(x); }
LENS_HD inline double sine(double x) { return ::sin(x); }
LENS_HD inline float cosine(float x) { return ::cosf(x); }
LENS_HD inline double cosine(double x) { return ::cos(x); }
LENS_HD inline float exponential(float x) { return ::expf(x); }
LENS_HD inline double exponential(double x) { return ::exp(x); }
LENS_HD inline float arcSine(float x) { return ::asinf(x); }
LENS_HD inline double arcSine(double x) { return ::asin(x); }
LENS_HD inline float angleOf(float y, float x) { return ::atan2f(y, x); }
LENS_HD inline double angleOf(double y, double x) { return ::atan2(y, x); }

template<class T>
LENS_HD constexpr T absolute(T value) {
    return value < T(0) ? -value : value;
}

template<class T>
LENS_HD constexpr T clamp(T value, T minimum, T maximum) {
    if (value < minimum) return minimum;
    if (value > maximum) return maximum;
    return value;
}

template<class T>
struct Orbit {
    T u;
    T slope;
};

template<class T>
LENS_HD Orbit<T> advanceOrbit(const Orbit<T>& state, T h) {
    // Угловая форма нулевой геодезической. u = 1/r, u'' = 3u² - u.
    // Метод Рунге — Кутты проходит через радиальный разворот непрерывно.
    const auto acceleration = [](T u) { return u * (T(3) * u - T(1)); };
    const T half = h * T(0.5);
    const T k1 = acceleration(state.u);
    const T k2 = acceleration(state.u + half * state.slope);
    const T k3 = acceleration(state.u + half * (state.slope + half * k1));
    const T k4 = acceleration(state.u + h * (state.slope + half * k2));
    const T sixth = h / T(6);
    return {state.u + h * (state.slope + sixth * (k1 + k2 + k3)),
            state.slope + sixth * (k1 + T(2) * k2 + T(2) * k3 + k4)};
}

template<class T>
LENS_HD Vec3<T> directionAt(const Vec3<T>& radial, const Vec3<T>& tangent, T angle) {
    const T c = cosine(angle);
    const T s = sine(angle);
    return {c * radial.x + s * tangent.x, c * radial.y + s * tangent.y,
            c * radial.z + s * tangent.z};
}

LENS_HD inline std::uint32_t mixBits(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

template<class T>
LENS_HD Pixel skyColor(const Vec3<T>& direction) {
    // Процедурный фон закреплён на небесной сфере.
    constexpr int columns = 1400;
    constexpr int rows = 700;
    const T x = T(columns) * (T(0.5) + angleOf(direction.z, direction.x) / T(2 * pi));
    const T y = T(rows) * (T(0.5) + arcSine(clamp(direction.y, T(-1), T(1))) / T(pi));
    const int column = static_cast<int>(x);
    const int row = clamp(static_cast<int>(y), 0, rows - 1);
    const std::uint32_t noise = mixBits(static_cast<std::uint32_t>(row * columns + column % columns));
    const T latitude = direction.y - T(0.25) * direction.x;
    const T base = T(5) + T(5) * exponential(T(-11) * latitude * latitude);
    T light = T(0);
    if ((noise & 31u) < 3u) {
        const T offsetX = T(0.32) + T(0.36 / 255.0) * T((noise >> 5) & 255u);
        const T offsetY = T(0.32) + T(0.36 / 255.0) * T((noise >> 13) & 255u);
        const T dx = x - T(column) - offsetX;
        const T dy = y - T(row) - offsetY;
        const T strength = T(46) + T((noise >> 21) & 127u);
        light = strength * exponential(T(-23) * (dx * dx + dy * dy));
    }
    return {static_cast<std::uint8_t>(base + T(0.80) * light),
            static_cast<std::uint8_t>(base + T(3) + T(0.91) * light),
            static_cast<std::uint8_t>(base + T(10) + light)};
}

template<class T>
LENS_HD Pixel diskColor(T radius, const Vec3<T>& position, T lambda, T observerLapse, T diskTime, T spin=T(0)) {
    const T omega = T(1) / (radius * root(radius)+spin);
    // Узор переносится веществом диска. Внутренние кольца вращаются быстрее внешних.
    const T azimuth = angleOf(position.z, position.x) + omega * diskTime;
    const T warmth = (T(diskOuter) - radius) / T(diskOuter - diskInner);
    const T innerEdge = clamp((radius - T(diskInner)) * T(2), T(0), T(1));
    const T outerEdge = clamp((T(diskOuter) - radius) * T(0.9), T(0), T(1));
    const T bands = T(0.68) + T(0.20) * sine(T(5.5) * radius + T(1.6) * sine(T(7) * azimuth))
                            + T(0.12) * sine(T(16) * radius - T(5) * azimuth);
    // g учитывает частотный сдвиг вещества на круговой орбите вокруг оси Y.
    const T g = root(T(1) - T(3) / radius + T(2)*spin/(radius*root(radius))) / ((T(1)+spin/(radius*root(radius)))*observerLapse * (T(1) - omega * lambda));
    const T g2 = g * g;
    const T intensity = (T(0.30) + T(1.65) * warmth) * bands * innerEdge * outerEdge * g2 * g2;
    const auto channel = [intensity](T tone) {
        return static_cast<std::uint8_t>(T(255) * root(T(1) - exponential(-tone * intensity)));
    };
    return {channel(T(3.1)), channel(T(0.65) + T(1.25) * warmth), channel(T(0.14) + T(0.55) * warmth)};
}

// Нулевые геодезические Керра. Параметр Мино нормирован на энергию.
// u = 1/r, m = cos(theta). Второй порядок позволяет пройти точки разворота.
template<class T>
LENS_HD Pixel traceKerr(const View<T>& view,T x,T y,bool drawDisk) {
    const T a=view.spin, a2=a*a, r0=view.radius;
    T m=view.radial.y, u=T(1)/r0;
    const T sinTheta=root(T(1)-m*m);
    T phi=angleOf(view.radial.x,view.radial.z);
    const T sigma=r0*r0+a2*m*m, delta=r0*r0-T(2)*r0+a2;
    const T area=(r0*r0+a2)*(r0*r0+a2)-a2*delta*sinTheta*sinTheta;
    const T lapse=root(sigma*delta/area);
    const T norm=root(T(1)+x*x+y*y);
    // Локальный наблюдатель с нулевым угловым моментом. Луч идёт в прошлое.
    const T angular=-x*root(area/sigma)*sinTheta/norm;
    const T energy=lapse+T(2)*a*r0/area*angular;
    const T l=angular/energy;
    T dm=y*root(sigma)*sinTheta/(norm*energy);
    const T q=(dm*dm+l*l*m*m)/(sinTheta*sinTheta)-a2*m*m;
    const T k=q+(l-a)*(l-a), c=a2-l*l-q;
    T du=root(sigma*delta)/(r0*r0*norm*energy);
    const T horizon=T(1)+root(T(1)-a2);
    T core=0, sheath=0;
    Pixel base=shadowPixel();
    const auto radial=[=](T s){return s*(c+s*(T(3)*k-T(2)*a2*q*s));};
    const auto polar=[=](T s){return s*(c-T(2)*a2*s*s);};
    const T scale=root(l*l+absolute(q)+T(1));
    for(int step=0;step<640;++step){
        T r=T(1)/u;
        if(r<=horizon+T(.002))break;
        // На выходе разрешаем шаг через u=0, чтобы луч достиг фона.
        T h=T(.05)/scale;
        if(du>0 && h>T(.36)*u) h=T(.36)*u;
        T half=h*T(.5);
        T ru=radial(u),rm=polar(m);
        T su=radial(u+half*du),sm=polar(m+half*dm);
        T tu=radial(u+half*(du+half*ru)),tm=polar(m+half*(dm+half*rm));
        T nextU=u+h*(du+h*(ru+su+tu)/T(6));
        T nextM=clamp(m+h*(dm+h*(rm+sm+tm)/T(6)),T(-1),T(1));
        T nextDu=du+h*(ru+T(2)*(su+tu)+radial(u+h*(du+half*su)))/T(6);
        T nextDm=dm+h*(rm+T(2)*(sm+tm)+polar(m+h*(dm+half*sm)))/T(6);
        // Изменение азимута через проекцию касательной устойчиво около полюса.
        T mid=clamp(u+half*du,T(0),T(1)/horizon);
        T den=clamp(T(1)-T(2)*mid+a2*mid*mid,T(.001),T(2));
        T drift=a*mid*(T(2)-a*l*mid)/den;
        T dphi=angleOf(-l*h,T(1)-m*m-h*m*dm-half*h*(dm*dm+l*l))-h*drift;
        if(view.jets && absolute(m)>T(.90) && r>T(2.5) && r<T(40)){
            // Параболическая коллимация. Внешний слой движется медленнее оси.
            const T z=r*absolute(m);
            const T side=m<0?T(-1):T(1);
            const T width=T(.09)+T(.168)*root(z);
            const T rho=root((r*r+a2)*(T(1)-m*m))/width;
            if(rho<T(3.6)){
                const T mu=clamp((du*m-dm*u)*side,T(-1),T(1));
                const T edge=clamp((z-T(2.5))*T(.7),T(0),T(1))
                            *clamp((T(39)-z)*T(.12),T(0),T(1));
                const T column=h*r*r*edge*edge/(T(1)+T(.16)*z);
                const T beam=T(.39191836)/(T(1)-T(.92)*mu);
                const T outer=T(.7599342)/(T(1)-T(.65)*mu);
                // Структуры переносятся потоком. Фазы двух полюсов различаются.
                const T phase=z-T(.92)*view.diskTime;
                const T slow=z-T(.65)*view.diskTime;
                const T twist=T(2)*phi+side*T(.61)*slow+T(.8)*sine(slow*T(.44)+side);
                const T ridge=rho-T(.94)-T(.12)*sine(twist);
                const T filament=sine(T(4)*twist+T(1.7)*slow+T(3)*rho);
                const T texture=T(.55)+T(.22)*sine(twist)+T(.14)*filament
                               +T(.09)*sine(T(13)*rho+T(3)*phi-T(.83)*slow);
                const T knot=T(.5)+T(.5)*sine(T(.76)*phase+side+T(1.25)*sine(T(.37)*phase));
                core+=column*exponential(-T(6)*rho*rho)*(T(.48)+knot*knot)
                     *(T(.22)+beam*beam*beam);
                sheath+=column*texture*(exponential(-T(12)*ridge*ridge)
                         +T(.22)*exponential(-T(.53)*rho*rho))*outer*outer*outer;
            }
        }
        if(drawDisk && ((m<0)!=(nextM<0))){
            T f=m/(m-nextM),crossU=u+f*(nextU-u);
            if(crossU>=T(1/diskOuter) && crossU<=T(1/diskInner)){
                T az=phi+f*dphi;
                base=diskColor(T(1)/crossU,Vec3<T>{sine(az),0,cosine(az)},l,lapse,view.diskTime,a);
                break;
            }
        }
        phi+=dphi;
        if(nextU<=0){
            T fraction=u/(u-nextU);
            phi-=dphi*(T(1)-fraction);
            nextM=m+fraction*(nextM-m);
            T horizontal=root(T(1)-nextM*nextM);
            base=skyColor(Vec3<T>{horizontal*sine(phi),nextM,horizontal*cosine(phi)});
            break;
        }
        u=nextU;m=nextM;du=nextDu;dm=nextDm;
    }
    // Сжатие динамического диапазона сохраняет структуру при взгляде вдоль оси.
    core=core/root(T(1)+core);
    sheath=sheath/root(T(1)+sheath);
    const auto add=[=](int channel,T light){
        return static_cast<std::uint8_t>(T(255)-T(255-channel)*(T(1)/(T(1)+T(1.6)*light))+T(.5));
    };
    return {add(base.red,T(3.1)*core+T(.55)*sheath),
            add(base.green,T(3.7)*core+T(1.05)*sheath),
            add(base.blue,T(4.3)*core+T(1.7)*sheath)};
}
template<class T>
LENS_HD Pixel tracePixel(const View<T>& view, T screenX, T screenY, bool drawDisk = true) {
    const T x = screenX * view.halfHeight * view.aspect;
    const T y = screenY * view.halfHeight;
    if(view.spin!=0 || view.jets) return traceKerr(view,x,y,drawDisk);
    const T lateral = root(x * x + y * y);
    if (lateral < T(1e-12)) return shadowPixel();
    const Vec3<T> tangent{(x * view.right.x + y * view.up.x) / lateral, y * view.up.y / lateral,
                          (x * view.right.z + y * view.up.z) / lateral};
    const T cosAngle = T(1) / root(T(1) + lateral * lateral);
    const T b = view.radius * lateral * cosAngle / view.lapse;
    Orbit<T> state{T(1) / view.radius, cosAngle / b};

    // Пересечения с плоскостью диска находятся по углу, шаг до них укорачивается.
    T crossing = angleOf(-view.radial.y, tangent.y);
    if (crossing <= T(1e-9)) crossing += T(pi);
    if (crossing <= T(1e-9)) crossing += T(pi);
    const bool crossesDisk = drawDisk && (absolute(view.radial.y) + absolute(tangent.y) > T(1e-10));
    const T lambda = -b * (view.radial.z * tangent.x - view.radial.x * tangent.z);
    const T stepSize = b < T(0.04 / 0.09) ? T(0.09) * b : T(0.04);
    T angle = T(0);
    for (int i = 0; i < 1400; ++i) {
        const bool atDisk = crossesDisk && crossing - angle <= stepSize;
        const T h = atDisk ? crossing - angle : stepSize;
        const Orbit<T> next = advanceOrbit(state, h);
        if (next.u >= T(0.5)) return shadowPixel();
        if (next.u <= T(0)) {
            const T lastAngle = angle + h * state.u / (state.u - next.u);
            return skyColor(directionAt(view.radial, tangent, lastAngle));
        }
        angle = atDisk ? crossing : angle + h;
        if (atDisk) {
            const T radius = T(1) / next.u;
            if (radius >= T(diskInner) && radius <= T(diskOuter)) {
                return diskColor(radius, directionAt(view.radial, tangent, angle),
                                 lambda, view.lapse, view.diskTime);
            }
            crossing += T(pi);
        }
        state = next;
    }
    return shadowPixel();
}

} // namespace lens

#undef LENS_HD
