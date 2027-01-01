/* Conversion IEEE 754, valeurs finies dans [-65504,65504] contrôlées
   avant l'appel. Arrondi au plus proche, égalités vers le pair. */
#ifndef ECRIN_HALF_H
#define ECRIN_HALF_H
static inline uint16_t ecr_half_bits(float value) {
    union { float f; uint32_t u; } x={.f=value};
    uint32_t sign=(x.u>>16)&0x8000u;
    uint32_t exponent=(x.u>>23)&255u;
    uint32_t mantissa=x.u&0x7fffffu;
    if (exponent<102)return (uint16_t)sign;
    uint32_t shift=13,base=0;
    if (exponent<113) {
        mantissa|=0x800000u;
        shift+=113-exponent;
    } else {
        base=(exponent-112)<<10;
    }
    uint32_t kept=mantissa>>shift;
    uint32_t tail=mantissa-(kept<<shift);
    uint32_t halfway=1u<<(shift-1);
    if (tail>halfway || (tail==halfway && (kept&1)))kept++;
    return (uint16_t)(sign|(base+kept));
}

static inline float ecr_half_value(uint16_t input) {
    uint32_t sign=(uint32_t)(input&0x8000u)<<16;
    uint32_t exp=(input>>10)&31u,mantissa=input&1023u;
    if (!exp) {
        float v=(float)mantissa*0x1p-24f;
        return sign?-v:v;
    }
    union { float f; uint32_t u; } x={.u=sign|((exp+112)<<23)|(mantissa<<13)};
    return x.f;
}

static inline void ecr_write_half(unsigned char *dst,float x) {
    uint16_t bits=ecr_half_bits(x);
    dst[0]=(unsigned char)bits;
    dst[1]=(unsigned char)(bits>>8);
}
#endif
