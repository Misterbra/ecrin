/* Banc x64 uniquement. Reproduit les opérations utilisées sur des vecteurs Clang. */
#if !defined(__x86_64__) || !defined(ECRIN_TEST_ARM)
#error "En-tête réservé au banc x64 de test du produit MXFP4."
#endif
#include <stdint.h>

typedef uint8_t uint8x16_t __attribute__((vector_size(16)));
typedef int8_t int8x16_t __attribute__((vector_size(16)));
typedef int8_t int8x8_t __attribute__((vector_size(8)));
typedef int16_t int16x8_t __attribute__((vector_size(16)));
typedef int16_t int16x4_t __attribute__((vector_size(8)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef float float32x4_t __attribute__((vector_size(16)));
typedef struct { float32x4_t val[2]; } float32x4x2_t;

static inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t v;
    __builtin_memcpy(&v,p,16);
    return v;
}
static inline int8x16_t vld1q_s8(const int8_t *p) {
    return (int8x16_t)vld1q_u8((const uint8_t *)p);
}
static inline uint8x16_t vdupq_n_u8(uint8_t x) {
    return (uint8x16_t){0} + x;
}
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { return a & b; }
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { return a >> n; }
static inline int8x16_t vqtbl1q_s8(int8x16_t table, uint8x16_t idx) {
    int8x16_t result;
    for (int i=0; i<16; ++i) result[i] = idx[i]<16 ? table[idx[i]] : 0;
    return result;
}
static inline int8x8_t vget_low_s8(int8x16_t x) {
    return __builtin_shufflevector(x,x,0,1,2,3,4,5,6,7);
}
static inline int16x8_t vmovl_s8(int8x8_t x) {
    return __builtin_convertvector(x,int16x8_t);
}
static inline int16x8_t vmovl_high_s8(int8x16_t x) {
    return vmovl_s8(__builtin_shufflevector(x,x,8,9,10,11,12,13,14,15));
}
static inline int16x4_t vget_low_s16(int16x8_t x) {
    return __builtin_shufflevector(x,x,0,1,2,3);
}
static inline int32x4_t vmovl_s16(int16x4_t x) {
    return __builtin_convertvector(x,int32x4_t);
}
static inline int32x4_t vmovl_high_s16(int16x8_t x) {
    return vmovl_s16(__builtin_shufflevector(x,x,4,5,6,7));
}
static inline float32x4_t vcvtq_n_f32_s32(int32x4_t x, int n) {
    return __builtin_convertvector(x,float32x4_t) / (float)(1u << n);
}
static inline float32x4x2_t vld2q_f32(const float *p) {
    float32x4x2_t result;
    for (int i=0; i<8; ++i) result.val[i%2][i/2] = p[i];
    return result;
}
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return a*b; }
static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return a+b; }
static inline float vaddvq_f32(float32x4_t x) { return (x[0]+x[1])+(x[2]+x[3]); }
