// GPU letterbox + bilinear resize + BGR->RGB + /255 + HWC->CHW. Same maths as letterbox_chw() in src/lib.rs
// (half-pixel centres, edge clamp, padding 114/255), one thread per output pixel of the (W, H) model input.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void letterbox_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                 int src_w, int src_h, int sw, int sh, int W, int H,
                                 int left, int top, int swap_rb) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const int plane = W * H, o = y * W + x;
    const int ix = x - left, iy = y - top;
    if (ix < 0 || iy < 0 || ix >= sw || iy >= sh) {
        const float pad = 114.0f / 255.0f;
        dst[o] = pad; dst[plane + o] = pad; dst[2 * plane + o] = pad;
        return;
    }
    const float fx = (float)src_w / (float)sw, fy = (float)src_h / (float)sh;
    const float sy = fmaxf(((float)iy + 0.5f) * fy - 0.5f, 0.0f);
    const float sx = fmaxf(((float)ix + 0.5f) * fx - 0.5f, 0.0f);
    const int y0 = min((int)floorf(sy), src_h - 1), y1 = min(y0 + 1, src_h - 1);
    const int x0 = min((int)floorf(sx), src_w - 1), x1 = min(x0 + 1, src_w - 1);
    const float wy = sy - (float)y0, wx = sx - (float)x0;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const float v = (float)src[(y0 * src_w + x0) * 3 + c] * (1.0f - wx) * (1.0f - wy)
                      + (float)src[(y0 * src_w + x1) * 3 + c] * wx * (1.0f - wy)
                      + (float)src[(y1 * src_w + x0) * 3 + c] * (1.0f - wx) * wy
                      + (float)src[(y1 * src_w + x1) * 3 + c] * wx * wy;
        dst[(swap_rb ? 2 - c : c) * plane + o] = v / 255.0f;
    }
}

extern "C" void vp_preproc_launch(const uint8_t* d_src, float* d_dst, int src_w, int src_h, int sw, int sh,
                                     int W, int H, int left, int top, int swap_rb, cudaStream_t stream) {
    dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
    letterbox_kernel<<<grid, block, 0, stream>>>(d_src, d_dst, src_w, src_h, sw, sh, W, H, left, top, swap_rb);
}
