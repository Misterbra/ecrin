/* L'objet ARM et la DLL de test exposent la même fonction du même en-tête. */
#include "mxfp4.h"

int _fltused = 0;
float probe(const uint8_t *packed, const uint8_t *scales, const float *input,
            uint32_t columns, float bias) {
    return ecr_arm_mxfp4(packed, scales, input, columns, bias);
}
