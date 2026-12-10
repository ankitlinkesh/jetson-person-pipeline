// Minimal C ABI around TensorRT 8.2 so Rust can load a serialized engine and run it.
// Single input binding (0) and single output binding (1), float32, static shapes.
// Host buffers are pinned (cudaHostAlloc) so the H2D/D2H copies are faster than pageable memory.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace nvinfer1;

namespace {
struct Logger : ILogger {
    void log(Severity s, const char* m) noexcept override {
        if (s <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", m);
    }
} gLogger;

struct Ctx {
    IRuntime* rt = nullptr;
    ICudaEngine* eng = nullptr;
    IExecutionContext* ctx = nullptr;
    void* dev[2] = {nullptr, nullptr};
    size_t elems[2] = {0, 0};
    cudaStream_t stream = nullptr;
    uint8_t* d_frame = nullptr;
    size_t frame_bytes = 0;
};
}  // namespace

extern "C" {

// Returns an opaque handle or nullptr on failure.
void* vp_create(const char* engine_path) {
    std::ifstream f(engine_path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", engine_path); return nullptr; }
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto* c = new Ctx();
    c->rt = createInferRuntime(gLogger);
    c->eng = c->rt ? c->rt->deserializeCudaEngine(blob.data(), blob.size()) : nullptr;
    c->ctx = c->eng ? c->eng->createExecutionContext() : nullptr;
    if (!c->ctx || c->eng->getNbBindings() != 2) { fprintf(stderr, "engine load failed\n"); delete c; return nullptr; }
    for (int i = 0; i < 2; i++) {
        Dims d = c->eng->getBindingDimensions(i);
        size_t n = 1;
        for (int k = 0; k < d.nbDims; k++) n *= (size_t)d.d[k];
        c->elems[i] = n;
        if (cudaMalloc(&c->dev[i], n * sizeof(float)) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); return nullptr; }
    }
    cudaStreamCreate(&c->stream);
    return c;
}

// Fills dims[0..4) with the binding's shape (padded with 1) and returns the number of dims.
int vp_dims(void* h, int binding, int* dims) {
    auto* c = (Ctx*)h;
    Dims d = c->eng->getBindingDimensions(binding);
    for (int k = 0; k < 4; k++) dims[k] = k < d.nbDims ? d.d[k] : 1;
    return d.nbDims;
}

// Pinned host allocation helpers (n floats).
float* vp_host_alloc(size_t n) {
    void* p = nullptr;
    return cudaHostAlloc(&p, n * sizeof(float), cudaHostAllocDefault) == cudaSuccess ? (float*)p : nullptr;
}
void vp_host_free(float* p) { cudaFreeHost(p); }

// Copy input to the GPU, run the engine, copy the output back. Returns 0 on success.
int vp_infer(void* h, const float* in, float* out) {
    auto* c = (Ctx*)h;
    if (cudaMemcpyAsync(c->dev[0], in, c->elems[0] * sizeof(float), cudaMemcpyHostToDevice, c->stream)) return 1;
    if (!c->ctx->enqueueV2(c->dev, c->stream, nullptr)) return 2;
    if (cudaMemcpyAsync(out, c->dev[1], c->elems[1] * sizeof(float), cudaMemcpyDeviceToHost, c->stream)) return 3;
    return cudaStreamSynchronize(c->stream) ? 4 : 0;
}

// ---- GPU preprocessing path: upload the raw u8 BGR frame, letterbox/normalise it on the GPU straight into the
// engine's input tensor, run the engine, copy the output back. ----
void vp_preproc_launch(const uint8_t*, float*, int, int, int, int, int, int, int, int, int, cudaStream_t);

// Allocates a pinned host buffer (and the matching device buffer) for a source frame of `nbytes`.
uint8_t* vp_frame_alloc(void* h, size_t nbytes) {
    auto* c = (Ctx*)h;
    void* p = nullptr;
    if (cudaHostAlloc(&p, nbytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    if (cudaMalloc((void**)&c->d_frame, nbytes) != cudaSuccess) return nullptr;
    c->frame_bytes = nbytes;
    return (uint8_t*)p;
}

int vp_infer_frame(void* h, const uint8_t* frame, int src_w, int src_h, int sw, int sh, int W, int H,
                      int left, int top, int swap_rb, float* out) {
    auto* c = (Ctx*)h;
    if (cudaMemcpyAsync(c->d_frame, frame, c->frame_bytes, cudaMemcpyHostToDevice, c->stream)) return 1;
    vp_preproc_launch(c->d_frame, (float*)c->dev[0], src_w, src_h, sw, sh, W, H, left, top, swap_rb, c->stream);
    if (cudaGetLastError() != cudaSuccess) return 5;
    if (!c->ctx->enqueueV2(c->dev, c->stream, nullptr)) return 2;
    if (cudaMemcpyAsync(out, c->dev[1], c->elems[1] * sizeof(float), cudaMemcpyDeviceToHost, c->stream)) return 3;
    return cudaStreamSynchronize(c->stream) ? 4 : 0;
}

void vp_destroy(void* h) {
    auto* c = (Ctx*)h;
    if (!c) return;
    if (c->d_frame) cudaFree(c->d_frame);
    for (auto p : c->dev) if (p) cudaFree(p);
    if (c->stream) cudaStreamDestroy(c->stream);
    delete c->ctx; delete c->eng; delete c->rt;  // TensorRT 8: destroy via delete
    delete c;
}

}  // extern "C"
