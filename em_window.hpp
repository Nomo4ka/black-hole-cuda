#pragma once
#include "em_wave.hpp"
#include "em_pixel.hpp"
#include "mhd.hpp"

namespace em {
struct FieldView {
    static constexpr int side = 512;
    bool gridView{},gridError{};
    int diagnostic{};
#ifdef BLACK_HOLE_CUDA
    mhd::Grid grid;
#endif
    Wave wave;
    DiskPlasma plasma;
    void step() {
#ifdef BLACK_HOLE_CUDA
        if(gridView){if(!gridError)gridError=!grid.advance();return;}
#endif
        wave.step(); plasma.step(Wave::dt()); }
    void reset() {
#ifdef BLACK_HOLE_CUDA
        if(gridView){gridError=!grid.start();return;}
#endif
        wave.reset(); plasma=DiskPlasma{}; }
    std::vector<Sample> samples = std::vector<Sample>(side*side);
    std::vector<unsigned> pixels = std::vector<unsigned>(side*side);
    bool gravity{true}, single{false}, secondary{true};
    const std::vector<float> travel=makeTravelTimes();
    bool disk{true}, magnetic{}, paused{}, volume{true}, dragging{};
    int mouseX{}, mouseY{}, imageSide{side};
    float yaw{0.6f}, tilt{0.32f}, span{96.f};
#ifdef BLACK_HOLE_CUDA
    FieldGpu gpu;
    bool accelerated{};
#endif
    FieldView() {
        // Меридиональное сечение с вертикальной осью диполя и радиусом обзора 45 M.
        for (int y=0; y<side; ++y) for (int x=0; x<side; ++x) {
            double z = (side/2-y-0.5)*90/side;
            double h = (x+0.5-side/2)*90/side;
            double r = std::hypot(h,z);
            if (r <= 2) continue;
            double node = (tortoiseAt(r)-Wave::xMin())/Wave::dx();
            int i = static_cast<int>(node);
            samples[y*side+x] = {i, float(node-i), float(2*z/(r*r*r)),
                                  float(std::abs(h)/(r*r*std::sqrt(1-2/r)))};
        }
#ifdef BLACK_HOLE_CUDA
        accelerated = gpu.initialize(samples.data(), side*side, int(wave.values().size()));
#endif
    }
    void render() {
        #ifdef BLACK_HOLE_CUDA
        if(gridView){
            imageSide=side;
            if(!gridError)gridError=!grid.render(pixels.data(),imageSide,yaw,tilt,span*.50f,diagnostic);
            if(gridError)std::fill(pixels.begin(),pixels.end(),0);
            return;
        }
#endif
        const auto& field = magnetic ? wave.velocity() : wave.values();
        imageSide=side;
        if (volume) {
            float strength[shellCount];
            for (int k=0;k<shellCount;++k) {
                double r=2+(k+0.5)*shellWidth;
                double node=(tortoiseAt(r)-Wave::xMin())/Wave::dx();
                int i=int(node);
                double amplitude=field[i]+(node-i)*(field[i+1]-field[i]);
                strength[k]=float(amplitude*(magnetic ? 1/(r*std::sqrt(1-2/r)) : 2/(r*r)));
            }
            // Для диска учитываем азимут камеры и историю вспышек.
            Orbit camera{std::sin(tilt),std::cos(tilt),span};
            if (disk && gravity) camera.travel=travel.data();
            camera.secondary=secondary;
            if (disk) diskEmission(camera,plasma,yaw,single);
#ifdef BLACK_HOLE_CUDA
            if (accelerated && gpu.drawVolume(strength,pixels.data(),side,camera,magnetic)) return;
            accelerated=false;
#endif
            imageSide=disk?128:192;
            for (int i=0;i<imageSide*imageSide;++i)
                pixels[i]=volumePixel(i,imageSide,camera,strength,magnetic);
            return;
        }
#ifdef BLACK_HOLE_CUDA
        if (accelerated && gpu.draw(field.data(), int(field.size()), pixels.data(), side*side, magnetic)) return;
        accelerated = false;
#endif
        for (size_t i=0; i<pixels.size(); ++i) pixels[i]=shade(samples[i],field.data(),magnetic);
    }
};
inline LRESULT CALLBACK fieldProc(HWND w, UINT msg, WPARAM wp, LPARAM lp) {
    auto* v = reinterpret_cast<FieldView*>(GetWindowLongPtrW(w,GWLP_USERDATA));
    switch (msg) {
    case WM_CREATE: {
        v = new FieldView;
        SetWindowLongPtrW(w,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(v));
        const wchar_t* labels[] = {L"Гравитация: вкл",L"Пауза",L"Сначала",L"Срез 2D",L"Диск / диполь",L"Серия вспышек",L"Два пути",L"МГД 3D"};
        for (int i=0;i<8;++i)
            CreateWindowW(L"BUTTON",labels[i], WS_CHILD|WS_VISIBLE|BS_PUSHBUTTON,
                          8+124*i,6,118,30,w,reinterpret_cast<HMENU>(INT_PTR(i+1)),GetModuleHandleW(nullptr),nullptr);

        EnableWindow(GetDlgItem(w,4),FALSE);
#ifdef BLACK_HOLE_CUDA
        EnableWindow(GetDlgItem(w,8),v->accelerated);
#else
        EnableWindow(GetDlgItem(w,8),FALSE);
#endif
        SetTimer(w,1,33,nullptr);
        return 0;
    }
    case WM_COMMAND:
        if (!v) break;
        switch (LOWORD(wp)) {
        case 8:
#ifdef BLACK_HOLE_CUDA
            v->gridView=!v->gridView;
            if(v->gridView && !v->grid.a)v->gridError=!v->grid.start();
            SetWindowTextW(GetDlgItem(w,8),v->gridView?L"ЭМ-поле":L"МГД 3D");
            for(int id: {4,5,6,7}) EnableWindow(GetDlgItem(w,id),!v->gridView && (id==5 || (id==4?!v->disk:v->disk && (id==6 || v->gravity))));
            SetWindowTextW(GetDlgItem(w,1),v->gridView?L"Диагностика":(v->disk?(v->gravity?L"Гравитация: вкл":L"Гравитация: выкл"):(v->magnetic?L"Показать Er":L"Показать Bφ")));
#endif
            break;
        case 1: if(v->gridView){v->diagnostic=(v->diagnostic+1)%3;break;}
                if(v->disk) {
                    v->gravity=!v->gravity;
                    EnableWindow(GetDlgItem(w,7),v->gravity);
                    SetWindowTextW(GetDlgItem(w,1),v->gravity?L"Гравитация: вкл":L"Гравитация: выкл");
                    break;
                }
                v->magnetic=!v->magnetic;
                SetWindowTextW(GetDlgItem(w,1),v->magnetic?L"Показать Er":L"Показать Bφ"); break;
        case 2: v->paused=!v->paused; break;
        case 6: v->single=!v->single; v->reset(); v->paused=false;
            SetWindowTextW(GetDlgItem(w,6),v->single?L"Одна вспышка":L"Серия вспышек"); break;
        case 7: v->secondary=!v->secondary;
            SetWindowTextW(GetDlgItem(w,7),v->secondary?L"Два пути":L"Первый путь"); break;
        case 5:
            v->disk=!v->disk; v->volume=true;
            SetWindowTextW(GetDlgItem(w,1),v->disk?(v->gravity?L"Гравитация: вкл":L"Гравитация: выкл"):(v->magnetic?L"Показать Er":L"Показать Bφ"));
            EnableWindow(GetDlgItem(w,4),!v->disk);
            EnableWindow(GetDlgItem(w,6),v->disk);
            EnableWindow(GetDlgItem(w,7),v->disk && v->gravity);
            SetWindowTextW(GetDlgItem(w,4),L"Срез 2D");
            break;
        case 4: v->volume=!v->volume;
                SetWindowTextW(GetDlgItem(w,4),v->volume?L"Срез 2D":L"Объём 3D"); break;
        case 3: v->reset(); v->paused=false; break;
        }
        SetWindowTextW(GetDlgItem(w,2),v->paused?L"Продолжить":L"Пауза");
        InvalidateRect(w,nullptr,FALSE);
        return 0;
    case WM_LBUTTONDOWN:
        if (v && (v->volume || v->gridView) && short(HIWORD(lp))>=92) {
            v->dragging=true; v->mouseX=short(LOWORD(lp)); v->mouseY=short(HIWORD(lp)); SetCapture(w);
        }
        return 0;
    case WM_MOUSEMOVE:
        if (v && v->dragging) {
            int x=short(LOWORD(lp)), y=short(HIWORD(lp));
            v->yaw+=(x-v->mouseX)*0.008f;
            v->tilt=std::clamp(v->tilt+(y-v->mouseY)*0.008f,-1.56f,1.56f);
            v->mouseX=x; v->mouseY=y; InvalidateRect(w,nullptr,FALSE);
        }
        return 0;
    case WM_LBUTTONUP:
        if (GetCapture()==w) ReleaseCapture();
        return 0;
    case WM_CAPTURECHANGED:
        if (v) v->dragging=false;
        return 0;
    case WM_MOUSEWHEEL:
        if (v && (v->volume || v->gridView)) {
            v->span=std::clamp(v->span*std::pow(0.85f,short(HIWORD(wp))/120.f),12.f,150.f);
            InvalidateRect(w,nullptr,FALSE);
        }
        return 0;
    case WM_TIMER:
        if (v && !v->paused && !IsIconic(w)) {
            for (int i=0;i<3;++i) v->step();
            InvalidateRect(w,nullptr,FALSE);
        }
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps{};
        HDC dc=BeginPaint(w,&ps);
        RECT rc{}; GetClientRect(w,&rc);

        if (v) {
            v->render();
            int side=std::max(0,int(std::min(rc.right,rc.bottom-94)));
            BITMAPINFO info{};
            info.bmiHeader={sizeof(BITMAPINFOHEADER),v->imageSide,-v->imageSide,1,32,BI_RGB};
            // Очищаем только поля окна, сохраняя прошлый кадр до вывода нового.
            int left=(rc.right-side)/2;
            int saved=SaveDC(dc);
            ExcludeClipRect(dc,left,92,left+side,92+side);
            FillRect(dc,&rc,(HBRUSH)GetStockObject(BLACK_BRUSH));
            RestoreDC(dc,saved);
            SetStretchBltMode(dc,HALFTONE);
            SetBrushOrgEx(dc,0,0,nullptr);
            StretchDIBits(dc,(rc.right-side)/2,92,side,side,0,0,v->imageSide,v->imageSide,
                          v->pixels.data(),&info,DIB_RGB_COLORS,SRCCOPY);
            wchar_t label[160];
            swprintf_s(label,L"%ls     t = %.1f M     Оранжевый (+)     Голубой (−)",v->disk?L"Диск · E⊥":(v->magnetic?L"Bφ":L"Er"),v->wave.time());
#ifdef BLACK_HOLE_CUDA
            if(v->gridView){
                const wchar_t* names[]={L"Скорость притока",L"Завихренность |ωz|",L"Магнитное поле |B|"};
                swprintf_s(label,L"МГД · %ls     t = %.2f M     %ls",names[v->diagnostic],v->grid.steps*double(mhd::dt),v->gridError?L"Ошибка CUDA":L"Золотой — больше, синий — меньше");
            }
#endif
            SetTextColor(dc,RGB(235,235,235)); SetBkMode(dc,TRANSPARENT);
            TextOutW(dc,10,46,label,lstrlenW(label));
            if (v->volume || v->gridView) {
                const wchar_t* hint=!v->gridView && v->disk && v->gravity && v->secondary ? L"Фиолетовый — обход с другой стороны     ЛКМ — вращение     Колесо — масштаб" : L"ЛКМ — вращение камеры     Колесо — масштаб";
                TextOutW(dc,10,68,hint,lstrlenW(hint));
                // Проекции мировых осей показывают азимут даже у осесимметричной волны.
                int cx=(rc.right-side)/2+48, cy=92+side-48;
                float sn=std::sin(v->yaw), cs=std::cos(v->yaw), st=std::sin(v->tilt);
                float dx[]={-sn,cs,0}, dy[]={cs*st,sn*st,-std::cos(v->tilt)};
                auto pen=SelectObject(dc,GetStockObject(DC_PEN));
                SetDCPenColor(dc,RGB(165,180,200));
                for (int axis=0;axis<3;++axis) {
                    int x=cx+int(27*dx[axis]), y=cy+int(27*dy[axis]);
                    MoveToEx(dc,cx,cy,nullptr); LineTo(dc,x,y);
                    TextOutW(dc,x,y,L"XYZ"+axis,1);
                }
                SelectObject(dc,pen);
            }
        }
        EndPaint(w,&ps); return 0;
    }
    case WM_NCDESTROY:
        SetWindowLongPtrW(w,GWLP_USERDATA,0);
        delete v; break;
    }
    return DefWindowProcW(w,msg,wp,lp);
}
inline void openWindow(HWND owner) {
    constexpr auto name=L"SchwarzschildDipoleView";
    if (HWND existing=FindWindowW(name,nullptr); existing && GetWindow(existing,GW_OWNER)==owner) {
        ShowWindow(existing,SW_RESTORE); SetForegroundWindow(existing); return;
    }
    WNDCLASSW cls{};
    cls.hInstance=GetModuleHandleW(nullptr); cls.lpfnWndProc=fieldProc; cls.lpszClassName=name;
    cls.hCursor=LoadCursorW(nullptr,IDC_ARROW);
    RegisterClassW(&cls);
    CreateWindowW(name,L"ЭМ-поле — источники излучения",WS_OVERLAPPEDWINDOW|WS_VISIBLE|WS_CLIPCHILDREN,
                  CW_USEDEFAULT,CW_USEDEFAULT,1050,700,owner,nullptr,cls.hInstance,nullptr);
}
}
