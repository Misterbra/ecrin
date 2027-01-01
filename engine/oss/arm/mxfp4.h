/* SPDX-License-Identifier: Apache-2.0
 * Adaptation Écrin du calcul MXFP4 du moteur TriPi™ de VisorCraft.
 * https://github.com/visorcraft/tripi/blob/08b601e3711384334db988bd23364369932e506c/csrc/tripi_quant.inc#L47-L87
 * La version Écrin traite les codes voisins et les échelles séparées, convertit
 * par pas de 1/2, réduit par paires, ajoute le biais et rejette 255.
 * Voir LICENSE et NOTICE.
 */
#ifndef ECRIN_ARM_MXFP4_H
#define ECRIN_ARM_MXFP4_H
#include <arm_neon.h>

/* Quatre octets portent quatre couples de poids consécutifs.
   LD2 répartit les entrées paires et impaires dans deux vecteurs. */
static inline float32x4_t ecr_arm_pairs(const float *input, int32x4_t even, int32x4_t odd) {
    float32x4x2_t x = vld2q_f32(input);
    return vaddq_f32(vmulq_f32(x.val[0], vcvtq_n_f32_s32(even, 1)),
                     vmulq_f32(x.val[1], vcvtq_n_f32_s32(odd, 1)));
}

static inline float32x4_t ecr_arm_half(const float *input, int16x8_t even, int16x8_t odd) {
    float32x4_t a = ecr_arm_pairs(input, vmovl_s16(vget_low_s16(even)),
                                         vmovl_s16(vget_low_s16(odd)));
    float32x4_t b = ecr_arm_pairs(input + 8, vmovl_high_s16(even), vmovl_high_s16(odd));
    return vaddq_f32(a, b);
}

/* Par tranche de 32 colonnes, fournir 16 octets, une échelle et 32 entrées F32.
   Le nombre de colonnes doit être un multiple de 32. */
static inline float ecr_arm_mxfp4(const uint8_t *packed, const uint8_t *scales,
                                  const float *input, uint32_t columns, float bias) {
    static const int8_t twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t table = vld1q_s8(twice);
    const uint8x16_t mask = vdupq_n_u8(15);
    float total = bias;
    for (uint32_t b = 0; b < columns / 32; ++b, packed += 16, input += 32) {
        uint32_t exponent = scales[b];
        union { uint32_t bits; float f; } scale;
        if (exponent == 255) {
            scale.bits = 0x7fc00000u;
            return scale.f;
        }
        /* Échelle 2^(e-127). Le facteur 1/2 est déjà dans SCVTF. */
        scale.bits = exponent ? exponent << 23 : 0x00400000u;
        uint8x16_t bytes = vld1q_u8(packed);
        int8x16_t even = vqtbl1q_s8(table, vandq_u8(bytes, mask));
        int8x16_t odd = vqtbl1q_s8(table, vshrq_n_u8(bytes, 4));
        float32x4_t a = ecr_arm_half(input, vmovl_s8(vget_low_s8(even)),
                                             vmovl_s8(vget_low_s8(odd)));
        float32x4_t b_hi = ecr_arm_half(input + 16, vmovl_high_s8(even), vmovl_high_s8(odd));
        total += scale.f * vaddvq_f32(vaddq_f32(a, b_hi));
    }
    return total;
}
#endif
