/* Variante de laboratoire x64, activée après vérification de la capacité AVX2.
 * Deux codes E2M1 adjacents par octet. Contrairement à un produit Q8, le
 * vecteur d'entrée conserve ses valeurs F32 d'origine.
 */
#ifndef ECRIN_LAB_AVX2_H
#define ECRIN_LAB_AVX2_H
#include <immintrin.h>

/* Les 16 valeurs E2M1 sont toutes représentables en BF16
   (signe, huit bits d’exposant et sept de mantisse). Deux tables d'octets restituent leurs
   bits, puis deux extensions sans signe donnent 16 coefficients F32. */
__attribute__((target("avx2")))
static inline __m256 ecr_dot16(__m128i codes,const float *x) {
    const __m128i low=_mm_setr_epi8(0,0,-128,-64,0,64,-128,-64,0,0,-128,-64,0,64,-128,-64);
    const __m128i high=_mm_setr_epi8(0,63,63,63,64,64,64,64,-128,-65,-65,-65,-64,-64,-64,-64);
    __m128i l=_mm_shuffle_epi8(low,codes);
    __m128i h=_mm_shuffle_epi8(high,codes);
    __m256i u=_mm256_cvtepu16_epi32(_mm_unpacklo_epi8(l,h));
    __m256i v=_mm256_cvtepu16_epi32(_mm_unpackhi_epi8(l,h));
    __m256 a=_mm256_castsi256_ps(_mm256_slli_epi32(u,16));
    __m256 b=_mm256_castsi256_ps(_mm256_slli_epi32(v,16));
    return _mm256_add_ps(_mm256_mul_ps(a,_mm256_loadu_ps(x)),
                         _mm256_mul_ps(b,_mm256_loadu_ps(x+8)));
}

__attribute__((target("avx2")))
float oss_test_dot(const uint8_t *packed,const uint8_t *scales,
                   const float *x,uint32_t columns,float result) {
    const __m128i mask=_mm_set1_epi8(15);
    for (uint32_t j=0;j<columns;j+=32,packed+=16) {
        uint32_t exp=scales[j/32];
        if (exp==255)return nan_value();
        __m128i bytes=_mm_loadu_si128((const __m128i*)packed);
        __m128i lo=_mm_and_si128(bytes,mask);
        __m128i hi=_mm_and_si128(_mm_srli_epi16(bytes,4),mask);
        __m256 a=ecr_dot16(_mm_unpacklo_epi8(lo,hi),x+j);
        __m256 b=ecr_dot16(_mm_unpackhi_epi8(lo,hi),x+j+16);
        __m256 pair=_mm256_add_ps(a,b);
        __m128 half=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
        __m128 two=_mm_add_ps(half,_mm_movehl_ps(half,half));
        float dot=_mm_cvtss_f32(_mm_add_ss(two,_mm_shuffle_ps(two,two,0x55)));
        result+=dot*block_size(exp);
    }
    return result;
}
#endif
