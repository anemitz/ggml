#pragma once
#include <cstddef>

void ggml_gemm_q8_0_8x8_sve256(float * dst, size_t stride, const void * weights, const void * input,
                               int blocks, int rows, int cols);
