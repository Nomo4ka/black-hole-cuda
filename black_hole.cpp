#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <GL/gl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "em_window.hpp"
#include "lens_math.hpp"
#if defined(BLACK_HOLE_CUDA)
#include "lens_cuda.hpp"
#endif

namespace {

// Длины измеряются в единицах GM/c², поэтому масса в уравнениях равна 1.
constexpr double horizon = 2.0;
constexpr double photonSphere = 3.0;
constexpr double startRadius = 23.0;
constexpr double step = 0.02;
constexpr int sampleEvery = 5;
constexpr int maxSteps = 20'000;
constexpr double pi = 3.14159265358979323846;

struct State {
    double r;
    double radialVelocity;
    double phi;

    State operator+(const State& other) const {
        return {r + other.r, radialVelocity + other.radialVelocity, phi + other.phi};
    }

    State operator*(double factor) const {
        return {r * factor, radialVelocity * factor, phi * factor};
    }
};

struct Point {
    double x;
    double y;
};

enum class Outcome { Captured, Escaped, StepLimit };

struct Ray {
    double impact;
    Outcome outcome;
    double closestRadius;
    std::vector<Point> points;
};

// Нулевая геодезическая в экваториальной плоскости метрики Шварцшильда.
// Штрих означает производную по аффинному параметру. Энергия луча принята за 1.
// r' = v, v' = b²(r - 3)/r⁴, φ' = -b/r².
// При b > 0 выбранный знак φ' задаёт луч, который приходит слева выше оси x.
State derivative(const State& state, double b) {
    const double rSquared = state.r * state.r;
    const double angularSpeed = b / rSquared;
    return {
        state.radialVelocity,
        angularSpeed * angularSpeed * (state.r - photonSphere),
        -angularSpeed
    };
}

// Один шаг метода Рунге — Кутты четвёртого порядка.
State advance(const State& state, double b, double h) {
    const State k1 = derivative(state, b);
    const State k2 = derivative(state + k1 * (h / 2.0), b);
    const State k3 = derivative(state + k2 * (h / 2.0), b);
    const State k4 = derivative(state + k3 * h, b);
    return state + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0);
}

double radialSpeedSquared(double inverseRadius, double b) {
    const double ratio = b * inverseRadius;
    return 1.0 - ratio * ratio * (1.0 - horizon * inverseRadius);
}

double initialAngle(double b) {
    // Угол от бесконечности до стартовой окружности считаем методом Симпсона.
    // Замена u = 1/r превращает бесконечный интервал в отрезок [0, 1/r].
    // Все лучи приходят из одного направления на бесконечности.
    constexpr int intervals = 32;
    const double du = 1.0 / (startRadius * intervals);
    const auto integrand = [b](double u) {
        return b / std::sqrt(radialSpeedSquared(u, b));
    };

    double sum = integrand(0.0) + integrand(intervals * du);
    for (int i = 1; i < intervals; ++i) {
        sum += (i % 2 == 0 ? 2.0 : 4.0) * integrand(i * du);
    }
    return pi - sum * du / 3.0;
}

void addPoint(Ray& ray, double radius, double phi) {
    // Каждую геодезическую сначала рассчитываем в её орбитальной плоскости.
    ray.points.push_back({radius * std::cos(phi), radius * std::sin(phi)});
}

Ray trace(double b) {
    State state{startRadius, -std::sqrt(radialSpeedSquared(1.0 / startRadius, b)),
                initialAngle(b)};
    Ray ray{b, Outcome::StepLimit, startRadius, {}};
    addPoint(ray, state.r, state.phi);

    for (int i = 1; i <= maxSteps; ++i) {
        const State next = advance(state, b, step);
        const bool captured = next.r <= horizon;
        const bool escaped = next.r >= startRadius && next.radialVelocity > 0;
        if (captured || escaped) {
            // Ставим последний отсчёт на пересечённой окружности.
            const double boundary = captured ? horizon : startRadius;
            const double fraction = (boundary - state.r) / (next.r - state.r);
            addPoint(ray, boundary, std::lerp(state.phi, next.phi, fraction));
            ray.closestRadius = std::min(ray.closestRadius, boundary);
            ray.outcome = captured ? Outcome::Captured : Outcome::Escaped;
            break;
        }

        ray.closestRadius = std::min(ray.closestRadius, next.r);
        if (i % sampleEvery == 0) {
            addPoint(ray, next.r, next.phi);
        }
        state = next;
    }
    return ray;
}

std::vector<Ray> makeRays() {
    // Дополнительные значения около порога позволяют увидеть резкую смену траектории.
    std::vector<double> impacts{5.19, 5.195, 5.197, 5.21};
    for (int i = 0; i <= 110; ++i) {
        impacts.push_back(i / 10.0);
    }
    std::sort(impacts.begin(), impacts.end());

    std::vector<Ray> rays;
    rays.reserve(impacts.size());
    for (double b : impacts) {
        rays.push_back(trace(b));
    }
    return rays;
}

constexpr wchar_t windowClass[] = L"CodexBlackHoleWindow";
constexpr wchar_t sceneClass[] = L"CodexBlackHoleScene";
constexpr UINT_PTR animationTimer = 1;
constexpr UINT_PTR rotationTimer = 2;
constexpr int impactId = 101;
constexpr int compareId = 102;
constexpr int playId = 103;
constexpr int impactValueId = 104;
constexpr int outcomeId = 105;
constexpr int closestId = 106;
constexpr int resetId = 107;
constexpr int sceneId = 108;
constexpr int viewId = 109;
constexpr int qualityId = 110;
constexpr int rotationId = 111;
constexpr UINT lensFrameReady = WM_APP + 1;
constexpr std::array<std::size_t, 4> bundleCounts{0, 18, 72, 240};

struct Resolution {
    int width;
    int height;
    const wchar_t* label;
};

constexpr std::array<Resolution, 4> qualityLevels{{
    {1280, 720, L"720p"}, {1920, 1080, L"1080p (Full HD)"},
    {2560, 1440, L"1440p"}, {3840, 2160, L"2160p (4K)"}
}};

constexpr COLORREF background = RGB(235, 241, 247);
constexpr COLORREF panelBackground = RGB(255, 255, 255);
constexpr COLORREF ink = RGB(21, 33, 47);
constexpr COLORREF muted = RGB(65, 81, 102);
constexpr COLORREF border = RGB(202, 214, 225);

std::wstring lengthLabel(double value) {
    std::wostringstream text;
    text.imbue(std::locale::classic());
    text << std::fixed << std::setprecision(3) << value;
    std::wstring result = text.str();
    result.erase(result.find_last_not_of(L'0') + 1);
    if (result.back() == L'.') result.pop_back();
    std::replace(result.begin(), result.end(), L'.', L',');
    return result + L" GM/c²";
}

void fill(HDC dc, const RECT& rect, COLORREF color) {
    SetDCBrushColor(dc, color);
    FillRect(dc, &rect, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
}

void textAt(HDC dc, int x, int y, std::wstring_view text, HFONT font, COLORREF color) {
    SelectObject(dc, font);
    SetTextColor(dc, color);
    TextOutW(dc, x, y, text.data(), static_cast<int>(text.size()));
}

enum class Playback { Complete, Playing, Paused };

using Vec3 = lens::Vec3<double>;

struct BeamRay {
    std::size_t index;
    double azimuth;
};

struct Camera {
    double yaw{0.20};
    double pitch{0.34};
    double zoom{1.0};
    double spin{0.85};
    bool jets{true};

    void orbit(double horizontal, double vertical) {
        yaw = std::remainder(yaw + horizontal, 2 * pi);
        pitch = std::clamp(pitch + vertical, -1.50, 1.50);
    }

    void changeZoom(double notches) {
        zoom = std::clamp(zoom * std::pow(0.90, notches), 0.34, 3.0);
    }

    Vec3 direction() const {
        return {std::cos(pitch) * std::sin(yaw), std::sin(pitch),
                std::cos(pitch) * std::cos(yaw)};
    }
};

Vec3 rotateRay(const Point& point, double cosAzimuth, double sinAzimuth) {
    // Вращением вокруг оси X размещаем лучи в разных орбитальных плоскостях.
    // Радиус r, прицельный параметр и исход геодезической остаются теми же.
    return {point.x, point.y * cosAzimuth, point.y * sinAzimuth};
}

Vec3 spherePoint(double latitude, double longitude) {
    return {std::cos(latitude) * std::cos(longitude), std::sin(latitude),
            std::cos(latitude) * std::sin(longitude)};
}

void sphereVertex(const Vec3& normal, double radius) {
    glVertex3d(radius * normal.x, radius * normal.y, radius * normal.z);
}

using lens::Pixel;

#if !defined(BLACK_HOLE_CUDA)
struct CudaLens {
    bool available() const { return false; }
    bool render(const lens::View<double>&, Pixel*, int, int, int, int) { return false; }
};
#endif

struct LensView : lens::View<double> {
    explicit LensView(const Camera& camera, double sceneAspect, double simulationTime = 0.0)
        : lens::View<double>{
            camera.direction(), {std::cos(camera.yaw), 0.0, -std::sin(camera.yaw)},
            {-std::sin(camera.yaw) * std::sin(camera.pitch), std::cos(camera.pitch),
             -std::cos(camera.yaw) * std::sin(camera.pitch)},
            std::max(41.0, 40.0 / sceneAspect), 0.0,
            std::tan(19.0 * pi / 180.0) * camera.zoom, sceneAspect, simulationTime, camera.spin, camera.jets
          } {
        lapse = std::sqrt(1.0 - horizon / radius);
    }
};

struct LensFrame {
    int width;
    int height;
    unsigned generation;
    bool preview;
    bool cuda;
    int milliseconds;
    std::vector<Pixel> pixels;
};

struct LensTextureTile {
    GLuint texture{};
    int capacityWidth{};
    int capacityHeight{};
    int left{};
    int bottom{};
    int right{};
    int top{};
    double u0{};
    double v0{};
    double u1{};
    double v1{};
};

struct LensRequest {
    HWND window;
    Camera camera;
    double diskTime;
    int width;
    int height;
    std::size_t quality;
    bool animated;
    unsigned generation;
};

class LensRenderer {
public:
    LensRenderer() : worker{[this](std::stop_token stop) { run(stop); }} {}

    ~LensRenderer() {
        {
            std::lock_guard lock(mutex);
            worker.request_stop();
        }
        wake.notify_one();
    }

    void request(HWND window, const Camera& camera, double diskTime, int width, int height,
                 std::size_t quality, bool animated) {
        if (width <= 0 || height <= 0) return;
        std::lock_guard lock(mutex);
        pending = LensRequest{window, camera, diskTime, width, height, quality, animated, ++generation};
        wake.notify_one();
    }

    void cancel() {
        std::lock_guard lock(mutex);
        canceledThrough = ++generation;
        pending.reset();
        ready.reset();
    }

    std::shared_ptr<const LensFrame> takeFrame() {
        std::lock_guard lock(mutex);
        return std::exchange(ready, {});
    }

private:
    void render(CudaLens& accelerator, const LensRequest& job, bool preview, std::stop_token stop) {
        // При движении камеры быстрые кадры успевают обновляться, а устаревшие точные кадры пропускаются.
        const auto abandoned = [&] {
            return stop.stop_requested() || job.generation <= canceledThrough ||
                   (!preview && generation != job.generation);
        };
        if (abandoned()) return;
        const auto started = std::chrono::steady_clock::now();
        const LensView view(job.camera, static_cast<double>(job.width) / job.height, job.diskTime);
        const auto makeFrame = [&](bool gpu) {
            Resolution limits{};
            if (gpu) {
                if (job.animated) {
                    limits = qualityLevels[std::min(job.quality, std::size_t{1})];
                } else {
                    limits = preview ? Resolution{1280, 720, nullptr} : qualityLevels[job.quality];
                }
            } else {
                limits = job.animated ? Resolution{480, 270, nullptr}
                    : (preview ? Resolution{320, 220, nullptr} : Resolution{1024, 720, nullptr});
            }
            double scale = std::min(static_cast<double>(limits.width) / job.width,
                                    static_cast<double>(limits.height) / job.height);
            if (!gpu || (preview && !job.animated)) scale = std::min(1.0, scale);
            const int width = std::clamp(static_cast<int>(std::lround(job.width * scale)), 1, limits.width);
            const int height = std::clamp(static_cast<int>(std::lround(job.height * scale)), 1, limits.height);
            return std::make_shared<LensFrame>(LensFrame{width, height, job.generation, preview,
                gpu, 0, std::vector<Pixel>(static_cast<std::size_t>(width) * height)});
        };

        std::shared_ptr<LensFrame> frame;
        if (accelerator.available()) {
            frame = makeFrame(true);
            // Быстрый кадр передаём за один раз. Детальный кадр можно отменить между полосами.
            const int stripHeight = preview ? frame->height : 512;
            for (int row = 0; row < frame->height; row += stripHeight) {
                if (abandoned()) return;
                Pixel* target = frame->pixels.data() + static_cast<std::size_t>(row) * frame->width;
                const int rows = std::min(stripHeight, frame->height - row);
                if (!accelerator.render(view, target, frame->width, frame->height, row, rows)) {
                    frame.reset();
                    break;
                }
            }
        }
        if (!frame) {
            if (abandoned()) return;
            frame = makeFrame(false);
            std::atomic<int> nextRow{0};
            const auto traceRows = [&] {
                while (!abandoned()) {
                    const int y = nextRow.fetch_add(1, std::memory_order_relaxed);
                    if (y >= frame->height) return;
                    const double screenY = (2.0 * y + 1.0) / frame->height - 1.0;
                    Pixel* row = frame->pixels.data() + static_cast<std::size_t>(y) * frame->width;
                    for (int x = 0; x < frame->width; ++x) {
                        row[x] = lens::tracePixel<double>(view, (2.0 * x + 1.0) / frame->width - 1.0, screenY);
                    }
                }
            };
            // Резервный CPU-режим нужен, когда драйвер CUDA или совместимая GPU недоступны.
            const unsigned workers = std::clamp(std::thread::hardware_concurrency(), 1u, 6u);
            std::vector<std::jthread> extraWorkers;
            for (unsigned i = 1; i < workers; ++i) extraWorkers.emplace_back(traceRows);
            traceRows();
        }
        if (abandoned()) return;
        frame->milliseconds = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count());

        std::lock_guard lock(mutex);
        if (abandoned()) return;
        ready = std::move(frame);
        PostMessageW(job.window, lensFrameReady, 0, 0);
    }

    void run(std::stop_token stop) {
        // Контекст, очередь CUDA и рабочие буферы принадлежат фоновому потоку.
        CudaLens accelerator;
        while (!stop.stop_requested()) {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return stop.stop_requested() || pending.has_value(); });
            if (stop.stop_requested()) return;
            const LensRequest job = *pending;
            pending.reset();
            lock.unlock();
            // Во время вращения берём последнее положение и строим один быстрый кадр.
            // После паузы снова нужен детальный кадр с выбранным разрешением.
            render(accelerator, job, true, stop);
            if (!job.animated) render(accelerator, job, false, stop);
        }
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::atomic<unsigned> generation{0};
    std::atomic<unsigned> canceledThrough{0};
    std::optional<LensRequest> pending;
    std::shared_ptr<const LensFrame> ready;
    std::jthread worker;
};

struct App {
    explicit App(int dotsPerInch) : dpi{dotsPerInch}, rays{makeRays()} {
        selected = findRay(5.2);
        neighbours.reserve(bundleCounts.back());
        struct Ring { double impact; int count; double phase; };
        const std::array<Ring, 6> rings{{
            {2.0, 2, 0.4}, {4.0, 3, 0.7}, {5.2, 1, 2.5},
            {6.0, 3, 0.6}, {8.0, 4, 0.2}, {10.0, 5, 0.8}
        }};
        for (const Ring& ring : rings) {
            const std::size_t index = findRay(ring.impact);
            for (int i = 0; i < ring.count; ++i) {
                neighbours.push_back({index, ring.phase + 2 * pi * i / ring.count});
            }
        }

        // Золотой угол и радиус, пропорциональный корню, равномерно
        // распределяют новые лучи по поперечному сечению входящего пучка.
        const double goldenAngle = pi * (3.0 - std::sqrt(5.0));
        for (std::size_t level = 2; level < bundleCounts.size(); ++level) {
            const std::size_t extra = bundleCounts[level] - neighbours.size();
            for (std::size_t i = 0; i < extra; ++i) {
                const double sample = static_cast<double>(i);
                const double fraction = (sample + 0.5) / static_cast<double>(extra);
                const double impact = std::round(105.0 * std::sqrt(fraction)) / 10.0;
                const double azimuth = std::remainder(sample * goldenAngle + 0.33 * static_cast<double>(level),
                                                      2 * pi);
                neighbours.push_back({findRay(impact), azimuth});
            }
        }
    }

    ~App() {
        for (HFONT font : {titleFont, textFont, smallFont, valueFont}) {
            if (font) DeleteObject(font);
        }
    }

    int px(int logical) const {
        return MulDiv(logical, dpi, 96);
    }

    HFONT makeFont(int points, int weight = FW_NORMAL) const {
        return CreateFontW(-MulDiv(points, dpi, 72), 0, 0, 0, weight, FALSE, FALSE, FALSE,
                           DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                           CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    }

    std::size_t findRay(double impact) const {
        const auto found = std::find_if(rays.begin(), rays.end(), [impact](const Ray& ray) {
            return ray.impact == impact;
        });
        return static_cast<std::size_t>(found - rays.begin());
    }

    HWND addControl(const wchar_t* type, const wchar_t* text, DWORD style, int id, HFONT font) {
        HWND child = CreateWindowExW(0, type, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 0, 0,
                                     window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                     GetModuleHandleW(nullptr), nullptr);
        if (child) SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(font), FALSE);
        return child;
    }

    bool create(HWND handle) {
        window = handle;
        titleFont = makeFont(28, FW_SEMIBOLD);
        textFont = makeFont(10);
        smallFont = makeFont(9);
        valueFont = makeFont(23, FW_SEMIBOLD);
        if (!titleFont || !textFont || !smallFont || !valueFont) return false;

        slider = addControl(TRACKBAR_CLASSW, L"Прицельный параметр",
                            WS_TABSTOP | TBS_HORZ | TBS_NOTICKS, impactId, textFont);
        compare = addControl(L"COMBOBOX", L"", WS_TABSTOP | WS_VSCROLL | CBS_DROPDOWNLIST,
                             compareId, textFont);
        play = addControl(L"BUTTON", L"Запустить анимацию", WS_TABSTOP | BS_PUSHBUTTON,
                          playId, textFont);
        resetView = addControl(L"BUTTON", L"Сбросить вид", WS_TABSTOP | BS_PUSHBUTTON,
                               resetId, textFont);
        changeView = addControl(L"BUTTON", L"Траектории", WS_TABSTOP | BS_PUSHBUTTON,
                                viewId, textFont);
        quality = addControl(L"COMBOBOX", L"", WS_TABSTOP | CBS_DROPDOWNLIST | WS_VSCROLL,
                             qualityId, textFont);
        rotation = addControl(L"BUTTON", L"Автоповорот", WS_TABSTOP | BS_PUSHBUTTON,
                              rotationId, textFont);
        spinButton = addControl(L"BUTTON",L"Спин +0.85",WS_TABSTOP,113,textFont);
        jetButton = addControl(L"BUTTON",L"Джеты: вкл",WS_TABSTOP,114,textFont);
        fieldButton = addControl(L"BUTTON", L"ЭМ-поле", WS_TABSTOP | BS_PUSHBUTTON, 112, textFont);
        impactValue = addControl(L"STATIC", L"", SS_LEFT, impactValueId, valueFont);
        outcomeValue = addControl(L"STATIC", L"", SS_LEFT, outcomeId, textFont);
        closestValue = addControl(L"STATIC", L"", SS_LEFT, closestId, textFont);
        if (!slider || !compare || !play || !resetView || !changeView || !quality || !rotation ||
            !impactValue || !outcomeValue || !closestValue) {
            return false;
        }
        SendMessageW(slider, TBM_SETRANGEMAX, FALSE, static_cast<LPARAM>(rays.size() - 1));
        SendMessageW(slider, TBM_SETPOS, TRUE, static_cast<LPARAM>(selected));
        for (const Resolution& preset : qualityLevels) {
            SendMessageW(quality, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(preset.label));
        }
        SendMessageW(quality, CB_SETCURSEL, static_cast<WPARAM>(qualityIndex), 0);
        for (const wchar_t* option : {L"Один луч", L"19 лучей", L"73 луча", L"241 луч"}) {
            SendMessageW(compare, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(option));
        }
        SendMessageW(compare, CB_SETCURSEL, 2, 0);
        refreshLabels();
        // У сцены собственный контекст OpenGL, а кнопки остаются обычными элементами Windows.
        scene = CreateWindowExW(0, sceneClass, L"Трёхмерная сцена", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                                0, 0, 0, 0, window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(sceneId)),
                                GetModuleHandleW(nullptr), this);
        if (scene) showViewControls();
        return scene != nullptr;
    }

    void layout(int width, int height) {
        const int margin = px(24);
        const int panelWidth = px(246);
        const int top = px(107);
        const int bottom = std::max(top + px(365), height - px(100));
        panel = {width - margin - panelWidth, top, width - margin, bottom + px(38)};
        graph = {margin, top, panel.left - px(16), bottom};
        const int labelX = panel.left + px(17);
        const int fieldWidth = panelWidth - px(34);
        MoveWindow(rotation, labelX, px(43), fieldWidth/2, px(34), TRUE);
        MoveWindow(fieldButton, labelX + fieldWidth/2 + px(4), px(43), fieldWidth-fieldWidth/2-px(4), px(34), TRUE);
        MoveWindow(impactValue, labelX, top + px(41), fieldWidth, px(43), TRUE);
        MoveWindow(slider, labelX - px(4), top + px(86), fieldWidth + px(8), px(29), TRUE);
        MoveWindow(outcomeValue, labelX, top + px(166), fieldWidth, px(21), TRUE);
        MoveWindow(closestValue, labelX, top + px(218), fieldWidth, px(21), TRUE);
        MoveWindow(compare, labelX, top + px(262), fieldWidth, px(132), TRUE);
        MoveWindow(quality, labelX, top + px(257), fieldWidth, px(132), TRUE);
        MoveWindow(spinButton,labelX,top+px(301),fieldWidth/2,px(38),TRUE);
        MoveWindow(jetButton,labelX+fieldWidth/2+px(4),top+px(301),fieldWidth/2-px(4),px(38),TRUE);
        MoveWindow(play, labelX, top + px(301), fieldWidth, px(38), TRUE);
        const int half = (fieldWidth - px(8)) / 2;
        MoveWindow(changeView, labelX, top + px(349), half, px(33), TRUE);
        MoveWindow(resetView, labelX + half + px(8), top + px(349), fieldWidth - half - px(8), px(33), TRUE);
        MoveWindow(scene, graph.left, graph.top, std::max<LONG>(0, graph.right - graph.left),
                   graph.bottom - graph.top, TRUE);
        InvalidateRect(window, nullptr, FALSE);
    }

    void invalidateScene() const {
        if (scene) InvalidateRect(scene, nullptr, FALSE);
    }

    void resetCamera() {
        if (lensMode) lensCamera = Camera{0.20, 0.14, 1.0,lensCamera.spin,lensCamera.jets};
        else camera = Camera{};
        cameraChanged();
    }

    Camera& activeCamera() {
        return lensMode ? lensCamera : camera;
    }

    void cameraChanged() {
        if (!scene) return;
        if (lensMode) {
            RECT area{};
            GetClientRect(scene, &area);
            lensRenderer.request(scene, lensCamera, diskTime, area.right, area.bottom,
                                 qualityIndex, autoRotating);
        }
        invalidateScene();
    }

    void toggleAutoRotation() {
        if (autoRotating) {
            KillTimer(window, rotationTimer);
            autoRotating = false;
            SetWindowTextW(rotation, L"Автоповорот");
            if (lensMode) lensRenderer.cancel();
        } else {
            if (!SetTimer(window, rotationTimer, 16, nullptr)) return;
            autoRotating = true;
            rotationUpdatedAt = std::chrono::steady_clock::now();
            SetWindowTextW(rotation, L"Остановить");
        }
        cameraChanged();
    }

    void tickRotation() {
        if (!autoRotating) return;
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::clamp(
            std::chrono::duration<double>(now - rotationUpdatedAt).count(), 0.0, 0.12);
        rotationUpdatedAt = now;
        if (IsIconic(window)) return;

        // Ручное перетаскивание временно управляет камерой, даже когда включён автоповорот.
        diskTime += 9.0 * seconds;
        if (!dragging) {
            const double previousTilt = std::sin(rotationPhase);
            rotationPhase = std::remainder(rotationPhase + 0.52 * seconds, 2 * pi);
            activeCamera().orbit(0.38 * seconds, 0.31 * (std::sin(rotationPhase) - previousTilt));
        }
        cameraChanged();
    }

    void showViewControls() const {
        for (HWND control : {slider, compare, play, impactValue, outcomeValue, closestValue}) {
            ShowWindow(control, lensMode ? SW_HIDE : SW_SHOW);
        }
        ShowWindow(spinButton,lensMode?SW_SHOW:SW_HIDE);
        ShowWindow(jetButton,lensMode?SW_SHOW:SW_HIDE);
        ShowWindow(quality, lensMode ? SW_SHOW : SW_HIDE);
        SetWindowTextW(changeView, lensMode ? L"Траектории" : L"Вид из камеры");
    }

    void changeQuality() {
        const LRESULT choice = SendMessageW(quality, CB_GETCURSEL, 0, 0);
        if (choice >= 0 && static_cast<std::size_t>(choice) < qualityLevels.size()) {
            qualityIndex = static_cast<std::size_t>(choice);
            cameraChanged();
        }
    }

    void toggleView() {
        lensMode = !lensMode;
        if (lensMode) {
            stopAnimation(Playback::Complete, L"Запустить анимацию");
        } else {
            lensRenderer.cancel();
        }
        showViewControls();
        cameraChanged();
        InvalidateRect(window, nullptr, FALSE);
    }

    void acceptLensFrame() {
        if (auto latest = lensRenderer.takeFrame(); lensMode && latest) {
            lensFrame = std::move(latest);
            InvalidateRect(window, &panel, FALSE);
            invalidateScene();
        }
    }

    void refreshLabels() const {
        const Ray& ray = rays[selected];
        const std::wstring impact = L"b = " + lengthLabel(ray.impact);
        const std::wstring closest = lengthLabel(ray.closestRadius);
        SetWindowTextW(impactValue, impact.c_str());
        SetWindowTextW(closestValue, closest.c_str());
        const wchar_t* outcome = L"Не определён";
        if (ray.outcome == Outcome::Captured) outcome = L"Захват";
        if (ray.outcome == Outcome::Escaped) outcome = L"Пролёт мимо";
        SetWindowTextW(outcomeValue, outcome);
    }

    void changeImpact() {
        selected = static_cast<std::size_t>(SendMessageW(slider, TBM_GETPOS, 0, 0));
        stopAnimation(Playback::Complete, L"Запустить анимацию");
        refreshLabels();
        invalidateScene();
    }

    std::size_t neighbourCount() const {
        const auto level = static_cast<std::size_t>(SendMessageW(compare, CB_GETCURSEL, 0, 0));
        return level < bundleCounts.size() ? bundleCounts[level] : 0;
    }

    void stopAnimation(Playback next, const wchar_t* label) {
        KillTimer(window, animationTimer);
        playback = next;
        SetWindowTextW(play, label);
    }

    void toggleAnimation() {
        if (playback == Playback::Playing) {
            stopAnimation(Playback::Paused, L"Продолжить");
            return;
        }
        if (!SetTimer(window, animationTimer, 16, nullptr)) return;
        if (playback == Playback::Complete) shownSamples = 1.0;
        playback = Playback::Playing;
        updatedAt = std::chrono::steady_clock::now();
        SetWindowTextW(play, L"Пауза");
        invalidateScene();
    }

    void tick() {
        if (playback != Playback::Playing) return;
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - updatedAt).count();
        updatedAt = now;
        shownSamples += std::min(seconds, 0.1) * 90.0;
        std::size_t longest = rays[selected].points.size();
        const std::size_t count = neighbourCount();
        for (std::size_t i = 0; i < count; ++i) {
            longest = std::max(longest, rays[neighbours[i].index].points.size());
        }
        if (shownSamples >= static_cast<double>(longest)) {
            stopAnimation(Playback::Complete, L"Повторить анимацию");
        }
        invalidateScene();
    }

    bool createScene(HWND handle) {
        sceneDc = GetDC(handle);
        if (!sceneDc) return false;
        PIXELFORMATDESCRIPTOR descriptor{};
        descriptor.nSize = sizeof(descriptor);
        descriptor.nVersion = 1;
        descriptor.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
        descriptor.iPixelType = PFD_TYPE_RGBA;
        descriptor.cColorBits = 24;
        descriptor.cDepthBits = 24;
        descriptor.iLayerType = PFD_MAIN_PLANE;
        const int format = ChoosePixelFormat(sceneDc, &descriptor);
        if (format && SetPixelFormat(sceneDc, format, &descriptor)) {
            sceneContext = wglCreateContext(sceneDc);
        }
        if (sceneContext) return true;
        ReleaseDC(handle, sceneDc);
        sceneDc = nullptr;
        return false;
    }

    void destroyScene(HWND handle) {
        lensRenderer.cancel();
        if (sceneContext) {
            if (wglGetCurrentContext() == sceneContext) wglMakeCurrent(nullptr, nullptr);
            wglDeleteContext(sceneContext);
        }
        if (sceneDc) ReleaseDC(handle, sceneDc);
        sceneContext = nullptr;
        sceneDc = nullptr;
        scene = nullptr;
    }

    void drawRay(const Ray& ray, double azimuth, bool primary, GLfloat alpha) const {
        const std::size_t count = playback == Playback::Complete
            ? ray.points.size()
            : std::min(ray.points.size(), static_cast<std::size_t>(shownSamples));
        if (ray.outcome == Outcome::Captured) {
            glColor4f(1.0f, 0.61f, 0.34f, alpha);
        } else if (ray.outcome == Outcome::Escaped) {
            glColor4f(0.35f, 0.88f, 0.95f, alpha);
        } else {
            glColor4f(0.70f, 0.76f, 0.83f, alpha);
        }
        const double cosAzimuth = std::cos(azimuth);
        const double sinAzimuth = std::sin(azimuth);
        glLineWidth(static_cast<GLfloat>(primary ? px(2) : px(1)));
        glBegin(GL_LINE_STRIP);
        for (std::size_t i = 0; i < count; ++i) {
            const Vec3 point = rotateRay(ray.points[i], cosAzimuth, sinAzimuth);
            glVertex3d(point.x, point.y, point.z);
        }
        glEnd();

        if (primary) {
            const Vec3 head = rotateRay(ray.points[count - 1], cosAzimuth, sinAzimuth);
            glPointSize(static_cast<GLfloat>(px(7)));
            glBegin(GL_POINTS);
            glVertex3d(head.x, head.y, head.z);
            glEnd();
        }
    }

    void drawGrid() const {
        glLineWidth(1.0f);
        glColor3f(0.12f, 0.19f, 0.26f);
        glBegin(GL_LINES);
        for (int x = -25; x <= 25; x += 5) {
            glVertex3d(x, -10.0, -15.0);
            glVertex3d(x, -10.0, 15.0);
        }
        for (int z = -15; z <= 15; z += 5) {
            glVertex3d(-25.0, -10.0, z);
            glVertex3d(25.0, -10.0, z);
        }
        glEnd();
    }

    void drawHorizon() const {
        constexpr int bands = 24;
        constexpr int segments = 48;
        const Vec3 eye = camera.direction();
        const auto vertex = [&eye](double latitude, double longitude) {
            const Vec3 normal = spherePoint(latitude, longitude);
            // Слабый контур делает силуэт различимым на тёмном фоне.
            const double facing = std::abs(eye.x * normal.x + eye.y * normal.y + eye.z * normal.z);
            const GLfloat edge = static_cast<GLfloat>((1.0 - facing) * (1.0 - facing));
            glColor3f(0.010f + 0.09f * edge, 0.019f + 0.22f * edge, 0.033f + 0.30f * edge);
            sphereVertex(normal, horizon);
        };
        for (int band = 0; band < bands; ++band) {
            const double lower = pi * (static_cast<double>(band) / bands - 0.5);
            const double upper = lower + pi / bands;
            glBegin(GL_QUAD_STRIP);
            for (int i = 0; i <= segments; ++i) {
                const double longitude = 2 * pi * i / segments;
                vertex(lower, longitude);
                vertex(upper, longitude);
            }
            glEnd();
        }
    }

    void drawPhotonSphere() const {
        constexpr int segments = 96;
        glLineWidth(1.0f);
        glColor4f(0.59f, 0.73f, 0.89f, 0.36f);
        glLineStipple(1, 0x0F0F);
        glEnable(GL_LINE_STIPPLE);
        for (int ring = -1; ring <= 1; ++ring) {
            glBegin(GL_LINE_LOOP);
            for (int i = 0; i < segments; ++i) {
                sphereVertex(spherePoint(ring * pi / 6, 2 * pi * i / segments), photonSphere);
            }
            glEnd();
        }
        for (int ring = 0; ring < 3; ++ring) {
            glBegin(GL_LINE_LOOP);
            for (int i = 0; i < segments; ++i) {
                sphereVertex(spherePoint(2 * pi * i / segments, ring * pi / 3), photonSphere);
            }
            glEnd();
        }
        glDisable(GL_LINE_STIPPLE);
    }

    void renderScene(int width, int height) const {
        if (width < 1 || height < 1) return;
        glViewport(0, 0, width, height);
        glClearColor(0.035f, 0.062f, 0.095f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_LINE_SMOOTH);
        glEnable(GL_POINT_SMOOTH);

        // Перспективная камера всегда смотрит на центр чёрной дыры.
        const double aspect = static_cast<double>(width) / height;
        const double distance = camera.zoom * std::max(41.0, 44.0 / aspect);
        const double halfHeight = std::tan(21.0 * pi / 180.0);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glFrustum(-halfHeight * aspect, halfHeight * aspect, -halfHeight, halfHeight, 1.0, 500.0);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glTranslated(0.0, 0.0, -distance);
        glRotated(camera.pitch * 180.0 / pi, 1.0, 0.0, 0.0);
        glRotated(-camera.yaw * 180.0 / pi, 0.0, 1.0, 0.0);

        drawGrid();
        drawHorizon();

        // Сфера заслоняет дальние лучи. Прозрачная сетка и линии пучка видны друг сквозь друга.
        glDepthMask(GL_FALSE);
        drawPhotonSphere();
        const std::size_t count = neighbourCount();
        const GLfloat opacity = count > bundleCounts[2] ? 0.16f : count > bundleCounts[1] ? 0.34f : 0.62f;
        for (std::size_t i = 0; i < count; ++i) {
            const BeamRay& neighbour = neighbours[i];
            drawRay(rays[neighbour.index], neighbour.azimuth, false, opacity);
        }
        drawRay(rays[selected], 0.0, true, 1.0f);
        glDepthMask(GL_TRUE);
    }

    void uploadLensFrame(const LensFrame& image) {
        if (tileExtent == 0) {
            GLint maximum = 0;
            glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximum);
            int capacity = 4;
            while (capacity * 2 <= std::min(maximum, 1024)) capacity *= 2;
            tileExtent = capacity - 2;
        }
        const auto powerOfTwo = [](int length) {
            int capacity = 1;
            while (capacity < length) capacity *= 2;
            return capacity;
        };
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, image.width);
        activeTiles = 0;
        for (int bottom = 0; bottom < image.height; bottom += tileExtent) {
            const int top = std::min(bottom + tileExtent, image.height);
            for (int left = 0; left < image.width; left += tileExtent) {
                const int right = std::min(left + tileExtent, image.width);
                if (activeTiles == lensTiles.size()) lensTiles.emplace_back();
                LensTextureTile& tile = lensTiles[activeTiles++];
                tile.left = left;
                tile.right = right;
                tile.bottom = bottom;
                tile.top = top;

                // Соседний пиксель по краям плитки сохраняет непрерывную фильтрацию кадра.
                const int sourceLeft = std::max(0, left - 1);
                const int sourceBottom = std::max(0, bottom - 1);
                const int sourceWidth = std::min(image.width, right + 1) - sourceLeft;
                const int sourceHeight = std::min(image.height, top + 1) - sourceBottom;
                if (!tile.texture) {
                    glGenTextures(1, &tile.texture);
                    glBindTexture(GL_TEXTURE_2D, tile.texture);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                } else {
                    glBindTexture(GL_TEXTURE_2D, tile.texture);
                }
                if (sourceWidth > tile.capacityWidth || sourceHeight > tile.capacityHeight) {
                    tile.capacityWidth = std::max(tile.capacityWidth, powerOfTwo(sourceWidth));
                    tile.capacityHeight = std::max(tile.capacityHeight, powerOfTwo(sourceHeight));
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, tile.capacityWidth, tile.capacityHeight, 0,
                                 GL_RGB, GL_UNSIGNED_BYTE, nullptr);
                }
                const Pixel* data = image.pixels.data() +
                    static_cast<std::size_t>(sourceBottom) * image.width + sourceLeft;
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, sourceWidth, sourceHeight,
                                GL_RGB, GL_UNSIGNED_BYTE, data);
                tile.u0 = (left - sourceLeft + (left == 0 ? 0.5 : 0.0)) / tile.capacityWidth;
                tile.v0 = (bottom - sourceBottom + (bottom == 0 ? 0.5 : 0.0)) / tile.capacityHeight;
                tile.u1 = (right - sourceLeft - (right == image.width ? 0.5 : 0.0)) / tile.capacityWidth;
                tile.v1 = (top - sourceBottom - (top == image.height ? 0.5 : 0.0)) / tile.capacityHeight;
            }
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        uploadedGeneration = image.generation;
        uploadedPreview = image.preview;
    }

    void drawLensFrame(int width, int height) {
        if (width <= 0 || height <= 0) return;
        glViewport(0, 0, width, height);
        glClearColor(0.018f, 0.032f, 0.055f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        if (!lensFrame) return;
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();

        const LensFrame& image = *lensFrame;
        if (image.generation != uploadedGeneration || image.preview != uploadedPreview) {
            uploadLensFrame(image);
        }
        glEnable(GL_TEXTURE_2D);
        glColor3f(1.0f, 1.0f, 1.0f);
        for (std::size_t i = 0; i < activeTiles; ++i) {
            const LensTextureTile& tile = lensTiles[i];
            const double x0 = 2.0 * tile.left / image.width - 1.0;
            const double x1 = 2.0 * tile.right / image.width - 1.0;
            const double y0 = 2.0 * tile.bottom / image.height - 1.0;
            const double y1 = 2.0 * tile.top / image.height - 1.0;
            glBindTexture(GL_TEXTURE_2D, tile.texture);
            glBegin(GL_QUADS);
            glTexCoord2d(tile.u0, tile.v0); glVertex2d(x0, y0);
            glTexCoord2d(tile.u1, tile.v0); glVertex2d(x1, y0);
            glTexCoord2d(tile.u1, tile.v1); glVertex2d(x1, y1);
            glTexCoord2d(tile.u0, tile.v1); glVertex2d(x0, y1);
            glEnd();
        }
        glDisable(GL_TEXTURE_2D);
    }

    void paintScene(HWND handle) {
        PAINTSTRUCT paintInfo{};
        BeginPaint(handle, &paintInfo);
        RECT bounds{};
        GetClientRect(handle, &bounds);
        if (sceneContext && wglMakeCurrent(sceneDc, sceneContext)) {
            if (lensMode) drawLensFrame(bounds.right, bounds.bottom);
            else renderScene(bounds.right, bounds.bottom);
            SwapBuffers(sceneDc);
            wglMakeCurrent(nullptr, nullptr);
        }
        EndPaint(handle, &paintInfo);
    }

    void render(HDC dc, const RECT& bounds) const {
        fill(dc, bounds, background);
        SetBkMode(dc, TRANSPARENT);
        textAt(dc, px(24), px(17), L"Свет у чёрной дыры", titleFont, ink);
        textAt(dc, px(26), px(69), lensMode && lensCamera.spin!=0 ? L"Вращающаяся чёрная дыра · Керр" : L"Чёрная дыра · Шварцшильд", textFont, muted);

        fill(dc, panel, border);
        const RECT inside{panel.left + 1, panel.top + 1, panel.right - 1, panel.bottom - 1};
        fill(dc, inside, panelBackground);
        const int labelX = panel.left + px(17);
        if (lensMode) {
            textAt(dc, labelX, panel.top + px(15), L"Лучи на кадр", textFont, ink);
            if (lensFrame) {
                std::wstring samples = std::to_wstring(lensFrame->pixels.size());
                for (std::size_t split = samples.size(); split > 3;) {
                    split -= 3;
                    samples.insert(split, 1, L' ');
                }
                textAt(dc, labelX, panel.top + px(41), samples, valueFont, ink);
                textAt(dc, labelX, panel.top + px(116), L"Разрешение", smallFont, muted);
                const std::wstring resolution = std::to_wstring(lensFrame->width) + L" × " +
                                                std::to_wstring(lensFrame->height);
                textAt(dc, labelX, panel.top + px(139), resolution, textFont, ink);
                const std::wstring backend = lensFrame->cuda ? L"CUDA на GPU" : L"CPU · резервный режим";
                const std::wstring timing = backend + L" · " + std::to_wstring(lensFrame->milliseconds) + L" мс";
                textAt(dc, labelX, panel.top + px(174), timing, smallFont, muted);
                if (lensFrame->preview && !autoRotating) {
                    textAt(dc, labelX, panel.top + px(196), L"Уточнение кадра…", smallFont, muted);
                }
            } else {
                textAt(dc, labelX, panel.top + px(49), L"Расчёт первого кадра…", textFont, muted);
            }
            textAt(dc, labelX, panel.top + px(237), L"Качество кадра", smallFont, muted);
        } else {
            textAt(dc, labelX, panel.top + px(15), L"Прицельный параметр", textFont, ink);
            textAt(dc, labelX, panel.top + px(116), L"0", smallFont, muted);
            SetTextAlign(dc, TA_RIGHT | TA_TOP);
            textAt(dc, panel.right - px(17), panel.top + px(116), L"11 GM/c²", smallFont, muted);
            SetTextAlign(dc, TA_LEFT | TA_TOP);
            textAt(dc, labelX, panel.top + px(146), L"Исход", smallFont, muted);
            textAt(dc, labelX, panel.top + px(198), L"Минимальный радиус на графике", smallFont, muted);
            textAt(dc, labelX, panel.top + px(243), L"Количество лучей", smallFont, muted);
        }
        const int legendY = graph.bottom + px(10);
        int legendX = graph.left;
        const std::array<COLORREF, 4> colors{RGB(178, 78, 28), RGB(12, 118, 130), ink, muted};
        const auto labels = lensMode
            ? std::array<std::wstring_view, 4>{L"Аккреционный диск", L"Фон", L"Тень чёрной дыры", L""}
            : std::array<std::wstring_view, 4>{L"Захват", L"Пролёт мимо", L"Горизонт событий", L"Фотонная сфера"};
        for (std::size_t i = 0; i < labels.size() && !labels[i].empty(); ++i) {
            const RECT mark{legendX, legendY + px(7), legendX + px(12), legendY + px(10)};
            fill(dc, mark, colors[i]);
            textAt(dc, legendX + px(17), legendY, labels[i], smallFont, ink);
            SIZE labelSize{};
            GetTextExtentPoint32W(dc, labels[i].data(), static_cast<int>(labels[i].size()), &labelSize);
            legendX += px(31) + labelSize.cx;
        }

        textAt(dc, graph.left, graph.bottom + px(34),
               L"Перетащите сцену мышью для вращения. Колёсико меняет масштаб.", smallFont, ink);
        RECT note{graph.left, graph.bottom + px(57), panel.right, bounds.bottom - px(9)};
        SelectObject(dc, smallFont);
        SetTextColor(dc, muted);
        const wchar_t* caption = lensMode
            ? L"Луч от каждого пикселя прослеживается до диска, дальнего фона или горизонта."
            : L"Лучи входят вдоль оси X. Порог захвата b = 3√3 GM/c² ≈ 5,196 GM/c². "
              L"Вблизи порога луч может сделать полный оборот вокруг чёрной дыры.";
        DrawTextW(dc, caption, -1, &note, DT_LEFT | DT_TOP | DT_WORDBREAK | DT_NOPREFIX);
    }

    void paint() const {
        PAINTSTRUCT paintInfo{};
        const HDC display = BeginPaint(window, &paintInfo);
        RECT bounds{};
        GetClientRect(window, &bounds);
        const HDC buffer = CreateCompatibleDC(display);
        const HBITMAP image = CreateCompatibleBitmap(display, bounds.right, bounds.bottom);
        if (buffer && image) {
            // Буфер убирает мерцание при перерисовке лучей по таймеру.
            const HGDIOBJ oldImage = SelectObject(buffer, image);
            render(buffer, bounds);
            const RECT& area = paintInfo.rcPaint;
            BitBlt(display, area.left, area.top, area.right - area.left, area.bottom - area.top,
                   buffer, area.left, area.top, SRCCOPY);
            SelectObject(buffer, oldImage);
        } else {
            render(display, bounds);
        }
        if (image) DeleteObject(image);
        if (buffer) DeleteDC(buffer);
        EndPaint(window, &paintInfo);
    }

    int dpi;
    std::vector<Ray> rays;
    std::vector<BeamRay> neighbours;
    std::size_t selected{};
    HWND window{};
    HWND scene{};
    HWND slider{};
    HWND compare{};
    HWND play{};
    HWND resetView{};
    HWND impactValue{};
    HWND outcomeValue{};
    HWND closestValue{};
    HFONT titleFont{};
    HFONT textFont{};
    HFONT smallFont{};
    HFONT valueFont{};
    RECT graph{};
    RECT panel{};
    HDC sceneDc{};
    HGLRC sceneContext{};
    Camera camera;
    Camera lensCamera{0.20, 0.14, 1.0};
    HWND changeView{};
    HWND quality{};
    HWND rotation{}, fieldButton{}, spinButton{}, jetButton{};
    std::size_t qualityIndex{1};
    bool lensMode{true};
    bool autoRotating{};
    double diskTime{};
    double rotationPhase{};
    std::chrono::steady_clock::time_point rotationUpdatedAt{};
    LensRenderer lensRenderer;
    std::shared_ptr<const LensFrame> lensFrame;
    std::vector<LensTextureTile> lensTiles;
    std::size_t activeTiles{};
    int tileExtent{};
    unsigned uploadedGeneration{};
    bool uploadedPreview{};
    POINT previousMouse{};
    bool dragging{};
    Playback playback{Playback::Complete};
    double shownSamples{1.0};
    std::chrono::steady_clock::time_point updatedAt{};
};

LRESULT CALLBACK sceneProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        const auto* info = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(info->lpCreateParams));
    }
    auto* app = reinterpret_cast<App*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (!app) return DefWindowProcW(window, message, wParam, lParam);

    switch (message) {
        case WM_CREATE:
            return app->createScene(window) ? 0 : -1;
        case WM_PAINT:
            app->paintScene(window);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_SIZE:
            app->cameraChanged();
            return 0;
        case lensFrameReady:
            app->acceptLensFrame();
            return 0;
        case WM_LBUTTONDOWN:
            SetFocus(window);
            SetCapture(window);
            app->previousMouse = {GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
            app->dragging = true;
            return 0;
        case WM_MOUSEMOVE:
            if (app->dragging) {
                const POINT mouse{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
                const double factor = 1.0 / app->px(100);
                app->activeCamera().orbit((app->previousMouse.x - mouse.x) * factor,
                                          (mouse.y - app->previousMouse.y) * factor);
                app->previousMouse = mouse;
                app->cameraChanged();
            }
            return 0;
        case WM_LBUTTONUP:
            if (GetCapture() == window) ReleaseCapture();
            app->dragging = false;
            return 0;
        case WM_CAPTURECHANGED:
            app->dragging = false;
            return 0;
        case WM_MOUSEWHEEL:
            app->activeCamera().changeZoom(static_cast<double>(GET_WHEEL_DELTA_WPARAM(wParam)) / WHEEL_DELTA);
            app->cameraChanged();
            return 0;
        case WM_GETDLGCODE:
            return DLGC_WANTARROWS;
        case WM_KEYDOWN:
            switch (wParam) {
                case VK_LEFT: app->activeCamera().orbit(-0.09, 0.0); break;
                case VK_RIGHT: app->activeCamera().orbit(0.09, 0.0); break;
                case VK_UP: app->activeCamera().orbit(0.0, 0.09); break;
                case VK_DOWN: app->activeCamera().orbit(0.0, -0.09); break;
                default: return DefWindowProcW(window, message, wParam, lParam);
            }
            app->cameraChanged();
            return 0;
        case WM_DESTROY:
            app->destroyScene(window);
            return 0;
    }
    return DefWindowProcW(window, message, wParam, lParam);
}

LRESULT CALLBACK windowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        const auto* info = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(info->lpCreateParams));
    }
    auto* app = reinterpret_cast<App*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (!app) return DefWindowProcW(window, message, wParam, lParam);

    switch (message) {
        case WM_CREATE:
            return app->create(window) ? 0 : -1;
        case WM_GETMINMAXINFO: {
            auto* sizes = reinterpret_cast<MINMAXINFO*>(lParam);
            sizes->ptMinTrackSize = {app->px(805), app->px(605)};
            return 0;
        }
        case WM_SIZE:
            if (wParam != SIZE_MINIMIZED) app->layout(LOWORD(lParam), HIWORD(lParam));
            return 0;
        case WM_HSCROLL:
            if (reinterpret_cast<HWND>(lParam) == app->slider) app->changeImpact();
            return 0;
        case WM_COMMAND:
            if (LOWORD(wParam) == compareId && HIWORD(wParam) == CBN_SELCHANGE) app->invalidateScene();
            if (LOWORD(wParam) == qualityId && HIWORD(wParam) == CBN_SELCHANGE) app->changeQuality();
            if (HIWORD(wParam) == BN_CLICKED) {
                if (LOWORD(wParam) == playId) app->toggleAnimation();
                if (LOWORD(wParam) == resetId) app->resetCamera();
                if (LOWORD(wParam) == viewId) app->toggleView();
                if (LOWORD(wParam)==113) {
                    auto& spin=app->lensCamera.spin;
                    spin=spin>0 ? -0.85 : (spin<0 ? 0.0 : 0.85);
                    SetWindowTextW(app->spinButton,spin>0?L"Спин +0.85":(spin<0?L"Спин −0.85":L"Спин 0"));
                    InvalidateRect(window,nullptr,FALSE);
                    app->cameraChanged();
                }
                if (LOWORD(wParam)==114) {
                    auto& jets=app->lensCamera.jets;
                    jets=!jets;
                    SetWindowTextW(app->jetButton,jets?L"Джеты: вкл":L"Джеты: выкл");
                    app->cameraChanged();
                }
                if (LOWORD(wParam) == 112) em::openWindow(window);
                if (LOWORD(wParam) == rotationId) app->toggleAutoRotation();
            }
            return 0;
        case WM_MOUSEWHEEL: {
            RECT sceneBounds{};
            const POINT pointer{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
            if (GetWindowRect(app->scene, &sceneBounds) && PtInRect(&sceneBounds, pointer)) {
                return SendMessageW(app->scene, message, wParam, lParam);
            }
            return DefWindowProcW(window, message, wParam, lParam);
        }
        case WM_TIMER:
            if (wParam == animationTimer) app->tick();
            if (wParam == rotationTimer) app->tickRotation();
            return 0;
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN: {
            const auto dc = reinterpret_cast<HDC>(wParam);
            SetTextColor(dc, ink);
            SetBkColor(dc, panelBackground);
            return reinterpret_cast<LRESULT>(GetStockObject(WHITE_BRUSH));
        }
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT:
            app->paint();
            return 0;
        case WM_PRINTCLIENT: {
            RECT client{};
            GetClientRect(window, &client);
            app->render(reinterpret_cast<HDC>(wParam), client);
            return 0;
        }
        case WM_DESTROY:
            KillTimer(window, animationTimer);
            KillTimer(window, rotationTimer);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(window, message, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    SetProcessDPIAware();
    const HDC screen = GetDC(nullptr);
    const int dpi = screen ? GetDeviceCaps(screen, LOGPIXELSX) : 96;
    if (screen) ReleaseDC(nullptr, screen);
    const INITCOMMONCONTROLSEX controls{sizeof(INITCOMMONCONTROLSEX), ICC_BAR_CLASSES};
    if (!InitCommonControlsEx(&controls)) {
        MessageBoxW(nullptr, L"Не удалось инициализировать элементы управления.",
                    L"Свет у чёрной дыры", MB_OK | MB_ICONERROR);
        return 1;
    }

    App app(dpi);
    WNDCLASSW type{};
    type.lpfnWndProc = windowProc;
    type.hInstance = instance;
    type.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    type.lpszClassName = windowClass;
    if (!RegisterClassW(&type)) return 1;

    WNDCLASSW sceneType{};
    sceneType.style = CS_OWNDC;
    sceneType.lpfnWndProc = sceneProc;
    sceneType.hInstance = instance;
    sceneType.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32646)); // Курсор для вращения сцены.
    sceneType.lpszClassName = sceneClass;
    if (!RegisterClassW(&sceneType)) return 1;

    const HWND window = CreateWindowExW(WS_EX_CONTROLPARENT, windowClass, L"Свет у чёрной дыры",
                                        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
                                        CW_USEDEFAULT, app.px(1090), app.px(710),
                                        nullptr, nullptr, instance, &app);
    if (!window) {
        MessageBoxW(nullptr, L"Не удалось открыть окно симуляции с OpenGL.",
                    L"Свет у чёрной дыры", MB_OK | MB_ICONERROR);
        return 1;
    }
    ShowWindow(window, show);
    UpdateWindow(window);
    MSG message{};
    int result;
    while ((result = GetMessageW(&message, nullptr, 0, 0)) > 0) {
        // IsDialogMessage позволяет переключать элементы управления клавишей Tab.
        if (!IsDialogMessageW(window, &message)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
    return result == -1 ? 1 : static_cast<int>(message.wParam);
}
