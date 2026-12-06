#include <arm_sve.h>
#include "../../repack.h"
#include "q8-sve256.h"

static inline svfloat32_t ggml_q8_0_sve_scales(const ggml_half * d) {
    // FP16 widening takes the low half of each 32-bit lane.
    const svuint32_t scales = svld1uh_u32(svptrue_pat_b32(SV_VL4), d);
    return svcvt_f32_f16_x(svptrue_b32(), svreinterpret_f16_u32(scales));
}

static inline svfloat32_t ggml_q8_0_sve_accumulate(svfloat32_t sum, svint32_t dot, svfloat32_t a, svfloat32_t b) {
    const svbool_t all = svptrue_b32();
    // The DOTPROD kernel rounds the scaled product before the accumulator add.
    const svfloat32_t scaled = svmul_f32_x(all, svcvt_f32_s32_x(all, dot), svmul_f32_x(all, a, b));
    return svadd_f32_x(all, sum, scaled);
}

static inline void ggml_q8_0_sve_store_rows(float * dst, size_t stride, svfloat32_t sum, svuint32_t row_major) {
    const svfloat32_t rows = svtbl_f32(sum, row_major);
    const svbool_t four = svptrue_pat_b32(SV_VL4);
    svst1_f32(four, dst, rows);
    svst1_f32(four, dst + stride, svext_f32(rows, rows, 4));
}

void ggml_gemm_q8_0_8x8_sve256(float * GGML_RESTRICT dst, size_t stride, const void * packed_weights,
                                      const void * packed_input, int blocks, int rows, int cols) {
    const auto * weights = static_cast<const block_q8_0x4 *>(packed_weights);
    const auto * input = static_cast<const block_q8_0x4 *>(packed_input);
    // The DOTPROD buffer interleaves four bytes from each row. SMMLA takes eight.
    static const uint32_t weights_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    static const uint32_t first_rows[8] = {0, 4, 1, 5, 0, 4, 1, 5};
    static const uint32_t last_rows[8] = {2, 6, 3, 7, 2, 6, 3, 7};
    const svuint32_t worder = svld1(svptrue_b32(), weights_order);
    const svuint32_t xfirst = svld1(svptrue_b32(), first_rows);
    const svuint32_t xlast = svld1(svptrue_b32(), last_rows);
    // SMMLA produces two 2x2 tiles in one SVE256 vector. Keep this lane order until the final store.
    static const uint32_t first_pair[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    static const uint32_t last_pair[8]  = {2, 2, 3, 3, 2, 2, 3, 3};
    static const uint32_t col_pairs[8]  = {0, 1, 0, 1, 2, 3, 2, 3};
    static const uint32_t row_order[8]  = {0, 1, 4, 5, 2, 3, 6, 7};
    const svuint32_t a01 = svld1(svptrue_b32(), first_pair);
    const svuint32_t a23 = svld1(svptrue_b32(), last_pair);
    const svuint32_t bcols = svld1(svptrue_b32(), col_pairs);
    const svuint32_t order = svld1(svptrue_b32(), row_order);

    for (int y = 0; y < rows; y += 8) {
        const block_q8_0x4 * a0 = input + (y / 4) * blocks;
        const block_q8_0x4 * a4 = a0 + blocks;
        for (int x = 0; x < cols; x += 8) {
            const block_q8_0x4 * b0 = weights + (x / 4) * blocks;
            const block_q8_0x4 * b4 = b0 + blocks;
            svfloat32_t sum00 = svdup_f32(0), sum04 = svdup_f32(0);
            svfloat32_t sum20 = svdup_f32(0), sum24 = svdup_f32(0);
            svfloat32_t sum40 = svdup_f32(0), sum44 = svdup_f32(0);
            svfloat32_t sum60 = svdup_f32(0), sum64 = svdup_f32(0);
            for (int b = 0; b < blocks; ++b) {
                svint32_t dot00 = svdup_s32(0), dot04 = svdup_s32(0);
                svint32_t dot20 = svdup_s32(0), dot24 = svdup_s32(0);
                svint32_t dot40 = svdup_s32(0), dot44 = svdup_s32(0);
                svint32_t dot60 = svdup_s32(0), dot64 = svdup_s32(0);
                for (int i = 0; i < 4; ++i) {
                    const svuint32_t b0q = svreinterpret_u32_s8(svld1_s8(svptrue_b8(), b0[b].qs + 32 * i));
                    const svuint32_t b4q = svreinterpret_u32_s8(svld1_s8(svptrue_b8(), b4[b].qs + 32 * i));
                    const svuint32_t a0q = svreinterpret_u32_s8(svld1_s8(svptrue_b8(), a0[b].qs + 32 * i));
                    const svuint32_t a4q = svreinterpret_u32_s8(svld1_s8(svptrue_b8(), a4[b].qs + 32 * i));
                    const svint8_t w0 = svreinterpret_s8_u32(svtbl_u32(b0q, worder));
                    const svint8_t w4 = svreinterpret_s8_u32(svtbl_u32(b4q, worder));
                    const svint8_t x0 = svreinterpret_s8_u32(svtbl_u32(a0q, xfirst));
                    const svint8_t x2 = svreinterpret_s8_u32(svtbl_u32(a0q, xlast));
                    const svint8_t x4 = svreinterpret_s8_u32(svtbl_u32(a4q, xfirst));
                    const svint8_t x6 = svreinterpret_s8_u32(svtbl_u32(a4q, xlast));
                    dot00 = svmmla_s32(dot00, x0, w0);
                    dot04 = svmmla_s32(dot04, x0, w4);
                    dot20 = svmmla_s32(dot20, x2, w0);
                    dot24 = svmmla_s32(dot24, x2, w4);
                    dot40 = svmmla_s32(dot40, x4, w0);
                    dot44 = svmmla_s32(dot44, x4, w4);
                    dot60 = svmmla_s32(dot60, x6, w0);
                    dot64 = svmmla_s32(dot64, x6, w4);
                }

                // Scale each 32-element integer product by its original Q8_0 deltas before the next block.
                const svfloat32_t ws0 = svtbl_f32(ggml_q8_0_sve_scales(b0[b].d), bcols);
                const svfloat32_t ws4 = svtbl_f32(ggml_q8_0_sve_scales(b4[b].d), bcols);
                const svfloat32_t as0 = ggml_q8_0_sve_scales(a0[b].d);
                const svfloat32_t as4 = ggml_q8_0_sve_scales(a4[b].d);
                const svfloat32_t r0 = svtbl_f32(as0, a01), r2 = svtbl_f32(as0, a23);
                const svfloat32_t r4 = svtbl_f32(as4, a01), r6 = svtbl_f32(as4, a23);
                sum00 = ggml_q8_0_sve_accumulate(sum00, dot00, r0, ws0);
                sum04 = ggml_q8_0_sve_accumulate(sum04, dot04, r0, ws4);
                sum20 = ggml_q8_0_sve_accumulate(sum20, dot20, r2, ws0);
                sum24 = ggml_q8_0_sve_accumulate(sum24, dot24, r2, ws4);
                sum40 = ggml_q8_0_sve_accumulate(sum40, dot40, r4, ws0);
                sum44 = ggml_q8_0_sve_accumulate(sum44, dot44, r4, ws4);
                sum60 = ggml_q8_0_sve_accumulate(sum60, dot60, r6, ws0);
                sum64 = ggml_q8_0_sve_accumulate(sum64, dot64, r6, ws4);
            }
            float * out = dst + y * stride + x;
            ggml_q8_0_sve_store_rows(out, stride, sum00, order);
            ggml_q8_0_sve_store_rows(out + 4, stride, sum04, order);
            ggml_q8_0_sve_store_rows(out + 2 * stride, stride, sum20, order);
            ggml_q8_0_sve_store_rows(out + 2 * stride + 4, stride, sum24, order);
            ggml_q8_0_sve_store_rows(out + 4 * stride, stride, sum40, order);
            ggml_q8_0_sve_store_rows(out + 4 * stride + 4, stride, sum44, order);
            ggml_q8_0_sve_store_rows(out + 6 * stride, stride, sum60, order);
            ggml_q8_0_sve_store_rows(out + 6 * stride + 4, stride, sum64, order);
        }
    }
}
