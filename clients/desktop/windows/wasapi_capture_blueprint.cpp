//
//  wasapi_capture_blueprint.cpp
//  Trans2VN Windows 10/11 System-Wide Client Blueprint (C++17 / Win32)
//
//  Covers all Windows Hard Invariants:
//  1. WASAPI Process Loopback (`AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`)
//     targeting exact video player PID (16 kHz Mono PCM16).
//  2. QPC Monotonic Silence Clock (`QueryPerformanceCounter` / `QueryPerformanceFrequency`)
//     driving 20 ms VAD ticks + End-of-Utterance Flush (`0x02`) when loopback pauses.
//  3. `IMMNotificationClient::OnDefaultDeviceChanged` lock-free atomic rebind flag.
//  4. Layered Click-Through Overlay Window:
//     `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`
//     with `Per-Monitor V2` DPI Awareness (`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`).
//  5. Exact 6-byte binary audio header matching `contracts/protocol.schema.json`.
//

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <avrt.h>
#include <mmdeviceapi.h>
#include <wrl/client.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace trans2vn {

// ============================================================================
// 1. Binary Audio Frame Builder (`contracts/protocol.schema.json` — 6B Header)
// ============================================================================

enum class AudioFrameType : uint8_t {
    OpusAudio           = 0x01,
    EndOfUtteranceFlush = 0x02,
    Pcm16LocalOnly      = 0x03,
};

enum class LangFlag : uint8_t {
    Auto = 0,
    En   = 1,
    Ja   = 2,
    Zh   = 3,
};

inline std::vector<uint8_t> BuildBinaryAudioFrame(
    AudioFrameType type,
    LangFlag lang,
    uint32_t seqId,
    const uint8_t* payload,
    size_t payloadBytes
) {
    std::vector<uint8_t> frame(6 + payloadBytes);
    frame[0] = static_cast<uint8_t>(type);
    frame[1] = static_cast<uint8_t>(lang);
    // uint32_le seq_id at bytes 2..5
    frame[2] = static_cast<uint8_t>(seqId & 0xFFu);
    frame[3] = static_cast<uint8_t>((seqId >> 8) & 0xFFu);
    frame[4] = static_cast<uint8_t>((seqId >> 16) & 0xFFu);
    frame[5] = static_cast<uint8_t>((seqId >> 24) & 0xFFu);
    if (payload && payloadBytes > 0) {
        std::memcpy(frame.data() + 6, payload, payloadBytes);
    }
    return frame;
}

// ============================================================================
// 2. IMMNotificationClient — Safe Rebind on Headphone / Audio Device Change
// ============================================================================

class DeviceNotificationClient final : public IMMNotificationClient {
public:
    explicit DeviceNotificationClient(std::atomic<bool>& rebindFlag)
        : refCount_(1), rebindRequested_(rebindFlag) {}

    // IUnknown
    ULONG STDMETHODCALLTYPE AddRef() override {
        return InterlockedIncrement(&refCount_);
    }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG count = InterlockedDecrement(&refCount_);
        if (count == 0) {
            delete this;
        }
        return count;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IMMNotificationClient)) {
            *ppvObject = static_cast<IMMNotificationClient*>(this);
            AddRef();
            return S_OK;
        }
        *ppvObject = nullptr;
        return E_NOINTERFACE;
    }

    // IMMNotificationClient — NEVER block or call IAudioClient inside callback!
    HRESULT STDMETHODCALLTYPE OnDefaultDeviceChanged(
        EDataFlow flow,
        ERole role,
        LPCWSTR /*pwstrDefaultDeviceId*/
    ) override {
        if (flow == eRender && (role == eConsole || role == eMultimedia)) {
            rebindRequested_.store(true, std::memory_order_release);
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE OnDeviceStateChanged(LPCWSTR, DWORD) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnDeviceAdded(LPCWSTR) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnDeviceRemoved(LPCWSTR) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE OnPropertyValueChanged(LPCWSTR, const PROPERTYKEY) override { return S_OK; }

private:
    ~DeviceNotificationClient() = default;
    LONG refCount_;
    std::atomic<bool>& rebindRequested_;
};

// ============================================================================
// 3. ActivateAudioInterfaceAsync Completion Handler for Process Loopback
// ============================================================================

class LoopbackActivationHandler final
    : public IActivateAudioInterfaceCompletionHandler,
      public IAgileObject {
public:
    LoopbackActivationHandler()
        : refCount_(1), activateResult_(E_FAIL),
          completedEvent_(CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}

    ~LoopbackActivationHandler() {
        if (completedEvent_) CloseHandle(completedEvent_);
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return InterlockedIncrement(&refCount_); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG count = InterlockedDecrement(&refCount_);
        if (count == 0) delete this;
        return count;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        if (riid == __uuidof(IUnknown) ||
            riid == __uuidof(IActivateAudioInterfaceCompletionHandler) ||
            riid == __uuidof(IAgileObject)) {
            *ppvObject = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppvObject = nullptr;
        return E_NOINTERFACE;
    }

    HRESULT STDMETHODCALLTYPE ActivateCompleted(
        IActivateAudioInterfaceAsyncOperation* operation
    ) override {
        HRESULT hrActivate = E_FAIL;
        ComPtr<IUnknown> audioInterface;
        HRESULT hr = operation->GetActivateResult(&hrActivate, &audioInterface);
        if (SUCCEEDED(hr) && SUCCEEDED(hrActivate) && audioInterface) {
            activateResult_ = audioInterface.As(&audioClient_);
        } else {
            activateResult_ = FAILED(hr) ? hr : hrActivate;
        }
        SetEvent(completedEvent_);
        return S_OK;
    }

    HRESULT WaitAndGetClient(ComPtr<IAudioClient>& outClient, DWORD timeoutMs = 3000) {
        DWORD wait = WaitForSingleObject(completedEvent_, timeoutMs);
        if (wait != WAIT_OBJECT_0) return HRESULT_FROM_WIN32(ERROR_TIMEOUT);
        if (SUCCEEDED(activateResult_)) {
            outClient = audioClient_;
        }
        return activateResult_;
    }

private:
    LONG refCount_;
    HRESULT activateResult_;
    HANDLE completedEvent_;
    ComPtr<IAudioClient> audioClient_;
};

// ============================================================================
// 4. WASAPI Process Loopback + QPC Monotonic 20 ms Silence Clock + VAD
// ============================================================================

class ProcessLoopbackCapture {
public:
    using FrameCallback = std::function<void(const std::vector<uint8_t>& binaryFrame)>;

    static constexpr uint32_t kSampleRateHz = 16000;
    static constexpr uint16_t kChannels = 1;
    static constexpr size_t kFrameSamples20ms = 320; // 20 ms @ 16 kHz
    static constexpr float kVadEnergyThreshold = 0.008f;
    static constexpr int kVadHangoverFrames = 20;    // 400 ms hangover

    ProcessLoopbackCapture(DWORD targetPid, LangFlag lang, FrameCallback onFrame)
        : targetPid_(targetPid), lang_(lang), onFrame_(std::move(onFrame)) {}

    ~ProcessLoopbackCapture() { Stop(); }

    void Start() {
        if (running_.exchange(true)) return;
        worker_ = std::thread([this]() { RunLoop(); });
    }

    void Stop() {
        if (!running_.exchange(false)) return;
        if (worker_.joinable()) worker_.join();
    }

private:
    HRESULT InitializeLoopbackClient(
        ComPtr<IAudioClient>& audioClient,
        ComPtr<IAudioCaptureClient>& captureClient
    ) {
        AUDIOCLIENT_ACTIVATION_PARAMS params = {};
        params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
        params.ProcessLoopbackParams.TargetProcessId = targetPid_;
        params.ProcessLoopbackParams.ProcessLoopbackMode =
            PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;

        PROPVARIANT activateParams = {};
        activateParams.vt = VT_BLOB;
        activateParams.blob.cbSize = sizeof(params);
        activateParams.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

        auto* handler = new LoopbackActivationHandler();
        ComPtr<IActivateAudioInterfaceAsyncOperation> asyncOp;
        HRESULT hr = ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            __uuidof(IAudioClient),
            &activateParams,
            handler,
            &asyncOp
        );
        if (SUCCEEDED(hr)) {
            hr = handler->WaitAndGetClient(audioClient);
        }
        handler->Release();
        if (FAILED(hr) || !audioClient) return hr;

        WAVEFORMATEX wfx = {};
        wfx.wFormatTag = WAVE_FORMAT_PCM;
        wfx.nChannels = kChannels;
        wfx.nSamplesPerSec = kSampleRateHz;
        wfx.wBitsPerSample = 16;
        wfx.nBlockAlign = (wfx.nChannels * wfx.wBitsPerSample) / 8;
        wfx.nAvgBytesPerSec = wfx.nSamplesPerSec * wfx.nBlockAlign;

        const DWORD streamFlags = AUDCLNT_STREAMFLAGS_LOOPBACK
                                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // 100 ms buffer duration (in 100-ns units)
        constexpr REFERENCE_TIME hnsBufferDuration = 1000000;
        hr = audioClient->Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            streamFlags,
            hnsBufferDuration,
            0,
            &wfx,
            nullptr
        );
        if (FAILED(hr)) return hr;

        hr = audioClient->GetService(IID_PPV_ARGS(&captureClient));
        if (FAILED(hr)) return hr;

        return audioClient->Start();
    }

    void RunLoop() {
        HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        DWORD mmcssTaskIdx = 0;
        HANDLE mmcssHandle = AvSetMmThreadCharacteristicsW(L"Pro Audio", &mmcssTaskIdx);

        // Register IMMNotificationClient to detect headphone/output switch.
        ComPtr<IMMDeviceEnumerator> enumerator;
        DeviceNotificationClient* notifier = nullptr;
        if (SUCCEEDED(CoCreateInstance(
                __uuidof(MMDeviceEnumerator),
                nullptr,
                CLSCTX_ALL,
                IID_PPV_ARGS(&enumerator)))) {
            notifier = new DeviceNotificationClient(rebindRequested_);
            enumerator->RegisterEndpointNotificationCallback(notifier);
        }

        LARGE_INTEGER qpcFreq = {};
        QueryPerformanceFrequency(&qpcFreq);
        const int64_t ticksPer20ms = qpcFreq.QuadPart / 50; // Exact monotonic 20 ms tick

        std::vector<int16_t> pcmAccumulator;
        pcmAccumulator.reserve(kFrameSamples20ms * 4);

        while (running_.load(std::memory_order_acquire)) {
            rebindRequested_.store(false, std::memory_order_release);

            ComPtr<IAudioClient> audioClient;
            ComPtr<IAudioCaptureClient> captureClient;
            if (FAILED(InitializeLoopbackClient(audioClient, captureClient))) {
                Sleep(250);
                continue;
            }

            LARGE_INTEGER nextTick = {};
            QueryPerformanceCounter(&nextTick);

            while (running_.load(std::memory_order_acquire) &&
                   !rebindRequested_.load(std::memory_order_acquire)) {
                nextTick.QuadPart += ticksPer20ms;

                // Drain all available WASAPI packets for this 20 ms tick.
                bool deviceInvalidated = false;
                bool receivedAnyPacket = false;
                UINT32 packetFrames = 0;

                while (SUCCEEDED(captureClient->GetNextPacketSize(&packetFrames)) &&
                       packetFrames > 0) {
                    BYTE* dataPtr = nullptr;
                    UINT32 numFrames = 0;
                    DWORD flags = 0;
                    HRESULT hrBuf = captureClient->GetBuffer(
                        &dataPtr, &numFrames, &flags, nullptr, nullptr
                    );
                    if (hrBuf == AUDCLNT_E_DEVICE_INVALIDATED ||
                        hrBuf == AUDCLNT_E_SERVICE_NOT_RUNNING) {
                        deviceInvalidated = true;
                        break;
                    }
                    if (FAILED(hrBuf)) break;

                    receivedAnyPacket = true;
                    if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || dataPtr == nullptr) {
                        pcmAccumulator.insert(pcmAccumulator.end(), numFrames, 0);
                    } else {
                        const auto* samples = reinterpret_cast<const int16_t*>(dataPtr);
                        pcmAccumulator.insert(pcmAccumulator.end(), samples, samples + numFrames);
                    }
                    captureClient->ReleaseBuffer(numFrames);
                }

                if (deviceInvalidated) {
                    rebindRequested_.store(true, std::memory_order_release);
                    break;
                }

                // QPC Monotonic Silence Clock: if WASAPI delivered no packets during this
                // 20 ms window (video paused / silent), synthesize 320 zero samples so VAD
                // hangover completes deterministically and emits End-of-Utterance Flush (0x02).
                if (!receivedAnyPacket && pcmAccumulator.size() < kFrameSamples20ms) {
                    pcmAccumulator.insert(pcmAccumulator.end(), kFrameSamples20ms, 0);
                }

                // Process complete 20 ms frames through Energy VAD.
                size_t offset = 0;
                while (offset + kFrameSamples20ms <= pcmAccumulator.size()) {
                    ProcessFrame20ms(pcmAccumulator.data() + offset);
                    offset += kFrameSamples20ms;
                }
                if (offset > 0) {
                    pcmAccumulator.erase(pcmAccumulator.begin(), pcmAccumulator.begin() + offset);
                }

                // Sleep until next monotonic QPC 20 ms boundary.
                LARGE_INTEGER now = {};
                QueryPerformanceCounter(&now);
                int64_t remainingTicks = nextTick.QuadPart - now.QuadPart;
                if (remainingTicks > 0) {
                    DWORD sleepMs = static_cast<DWORD>((remainingTicks * 1000) / qpcFreq.QuadPart);
                    if (sleepMs > 0) Sleep(sleepMs);
                } else {
                    // Resync clock if thread was delayed by OS scheduler.
                    nextTick = now;
                }
            }

            audioClient->Stop();
            if (rebindRequested_.load(std::memory_order_acquire)) {
                Sleep(150); // Brief settle delay before rebinding to new default audio device.
            }
        }

        if (enumerator && notifier) {
            enumerator->UnregisterEndpointNotificationCallback(notifier);
            notifier->Release();
        }
        if (mmcssHandle) AvRevertMmThreadCharacteristics(mmcssHandle);
        if (SUCCEEDED(hrCom)) CoUninitialize();
    }

    void ProcessFrame20ms(const int16_t* samples) {
        double sumSq = 0.0;
        for (size_t i = 0; i < kFrameSamples20ms; ++i) {
            double v = static_cast<double>(samples[i]) / 32768.0;
            sumSq += v * v;
        }
        float rms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(kFrameSamples20ms)));

        if (rms >= kVadEnergyThreshold) {
            speechActive_ = true;
            silentFrames_ = 0;
            EmitPcmFrame(samples);
        } else if (speechActive_) {
            ++silentFrames_;
            if (silentFrames_ <= kVadHangoverFrames) {
                EmitPcmFrame(samples);
            } else {
                speechActive_ = false;
                silentFrames_ = 0;
                ++seqId_;
                if (onFrame_) {
                    onFrame_(BuildBinaryAudioFrame(
                        AudioFrameType::EndOfUtteranceFlush, lang_, seqId_, nullptr, 0
                    ));
                }
            }
        }
    }

    void EmitPcmFrame(const int16_t* samples) {
        ++seqId_;
        if (onFrame_) {
            onFrame_(BuildBinaryAudioFrame(
                AudioFrameType::Pcm16LocalOnly,
                lang_,
                seqId_,
                reinterpret_cast<const uint8_t*>(samples),
                kFrameSamples20ms * sizeof(int16_t)
            ));
        }
    }

    DWORD targetPid_;
    LangFlag lang_;
    FrameCallback onFrame_;
    std::atomic<bool> running_{false};
    std::atomic<bool> rebindRequested_{false};
    std::thread worker_;

    bool speechActive_ = false;
    int silentFrames_ = 0;
    uint32_t seqId_ = 0;
};

// ============================================================================
// 5. Per-Monitor V2 DPI Layered Click-Through Subtitle Overlay Window
// ============================================================================

class SubtitleOverlayWindow {
public:
    static constexpr wchar_t kWindowClassName[] = L"Trans2VNClickThroughOverlay";

    bool Create(HINSTANCE hInstance) {
        // HARD INVARIANT: Per-Monitor V2 DPI Awareness before creating HWND.
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

        WNDCLASSEXW wc = {};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &SubtitleOverlayWindow::WndProc;
        wc.hInstance = hInstance;
        wc.lpszClassName = kWindowClassName;
        RegisterClassExW(&wc);

        int screenW = GetSystemMetrics(SM_CXSCREEN);
        int screenH = GetSystemMetrics(SM_CYSCREEN);
        int width = (screenW * 75) / 100;
        int height = 130;
        int posX = (screenW - width) / 2;
        int posY = screenH - height - 64;

        // HARD INVARIANT: Click-through layered topmost non-activating tool window.
        constexpr DWORD exStyle = WS_EX_LAYERED
                                | WS_EX_TRANSPARENT
                                | WS_EX_TOPMOST
                                | WS_EX_NOACTIVATE
                                | WS_EX_TOOLWINDOW;

        hwnd_ = CreateWindowExW(
            exStyle,
            kWindowClassName,
            L"Trans2VN Live Subtitle",
            WS_POPUP,
            posX,
            posY,
            width,
            height,
            nullptr,
            nullptr,
            hInstance,
            this
        );
        if (!hwnd_) return false;

        currentDpi_ = GetDpiForWindow(hwnd_);
        ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
        RenderSubtitle(L"Trans2VN Windows Overlay (Local Sidecar ws://127.0.0.1:8765)");
        return true;
    }

    void RenderSubtitle(const std::wstring& text) {
        if (!hwnd_) return;
        currentText_ = text;

        RECT rc = {};
        GetWindowRect(hwnd_, &rc);
        int w = rc.right - rc.left;
        int h = rc.bottom - rc.top;
        if (w <= 0 || h <= 0) return;

        HDC screenDC = GetDC(nullptr);
        HDC memDC = CreateCompatibleDC(screenDC);

        BITMAPINFO bmi = {};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = w;
        bmi.bmiHeader.biHeight = -h; // Top-down DIB
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        void* bits = nullptr;
        HBITMAP dib = CreateDIBSection(screenDC, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
        HGDIOBJ oldBmp = SelectObject(memDC, dib);

        // Fill semi-transparent dark backdrop (premultiplied BGRA: alpha ~204 / 0xCC).
        if (bits) {
            auto* pixels = static_cast<uint32_t*>(bits);
            constexpr uint32_t bgPremul = (0xCCu << 24) | (0x0Eu << 16) | (0x10u << 8) | 0x16u;
            std::fill(pixels, pixels + (w * h), bgPremul);
        }

        int fontPx = MulDiv(26, static_cast<int>(currentDpi_), 96);
        HFONT font = CreateFontW(
            -fontPx, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI"
        );
        HGDIOBJ oldFont = SelectObject(memDC, font);
        SetBkMode(memDC, TRANSPARENT);
        SetTextColor(memDC, RGB(255, 255, 255));

        RECT textRect = { 20, 12, w - 20, h - 12 };
        DrawTextW(memDC, currentText_.c_str(), -1, &textRect, DT_CENTER | DT_VCENTER | DT_WORDBREAK);

        // Ensure text pixels have full alpha in layered surface (production code uses Direct2D).
        if (bits) {
            auto* pixels = static_cast<uint32_t*>(bits);
            for (int i = 0; i < w * h; ++i) {
                uint32_t px = pixels[i];
                if ((px & 0x00FFFFFFu) != 0x000E1016u) {
                    pixels[i] = px | 0xFF000000u;
                }
            }
        }

        POINT ptSrc = { 0, 0 };
        POINT ptDst = { rc.left, rc.top };
        SIZE sizeWnd = { w, h };
        BLENDFUNCTION blend = {};
        blend.BlendOp = AC_SRC_OVER;
        blend.SourceConstantAlpha = 255;
        blend.AlphaFormat = AC_SRC_ALPHA;

        UpdateLayeredWindow(hwnd_, screenDC, &ptDst, &sizeWnd, memDC, &ptSrc, 0, &blend, ULW_ALPHA);

        SelectObject(memDC, oldFont);
        DeleteObject(font);
        SelectObject(memDC, oldBmp);
        DeleteObject(dib);
        DeleteDC(memDC);
        ReleaseDC(nullptr, screenDC);
    }

    HWND handle() const { return hwnd_; }

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        auto* self = reinterpret_cast<SubtitleOverlayWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
            self = static_cast<SubtitleOverlayWindow*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            return TRUE;
        }

        switch (msg) {
        case WM_NCHITTEST:
            return HTTRANSPARENT; // Belt-and-suspenders click-through guarantee.

        case WM_DPICHANGED:
            if (self) {
                self->currentDpi_ = HIWORD(wParam);
                const auto* suggested = reinterpret_cast<const RECT*>(lParam);
                SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    suggested->left,
                    suggested->top,
                    suggested->right - suggested->left,
                    suggested->bottom - suggested->top,
                    SWP_NOZORDER | SWP_NOACTIVATE
                );
                self->RenderSubtitle(self->currentText_);
            }
            return 0;

        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;

        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        }
    }

    HWND hwnd_ = nullptr;
    UINT currentDpi_ = 96;
    std::wstring currentText_;
};

} // namespace trans2vn

// Example entry point demonstrating Process Loopback + Overlay lifecycle.
int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int) {
    trans2vn::SubtitleOverlayWindow overlay;
    if (!overlay.Create(hInstance)) return 1;

    // In production, targetPid comes from the user's selected video player process
    // and binary frames are streamed via WinHTTP WebSocket to ws://127.0.0.1:8765
    // (Auth + 25s Heartbeat + {"t":"cap"} -> overlay.RenderSubtitle).
    DWORD targetPid = GetCurrentProcessId();
    trans2vn::ProcessLoopbackCapture capture(
        targetPid,
        trans2vn::LangFlag::Auto,
        [](const std::vector<uint8_t>& /*binaryFrame*/) {
            // Send binaryFrame directly over WinHttpWebSocketSend(WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE).
        }
    );
    capture.Start();

    MSG msg = {};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    capture.Stop();
    return 0;
}

#endif // _WIN32
