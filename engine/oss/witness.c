#include "oss.h"
#include "witness.h"
#include "mini_data.h"
#define mini_bytes (sizeof mini)
/* Témoin mono-session partagé par le banc, le service et l’autotest Linux. */
static _Alignas(8) unsigned char memory[98304];
int witness_open(void) {
    OssBlob table[63];
    size_t index=0;
    for (unsigned i=0;i<63;i++) {
        uint64_t bytes=oss_size(OSS_MINI,i);
        if (!bytes || bytes>mini_bytes-index) return -1;
        table[i]=(OssBlob){mini+index,bytes};
        index+=(size_t)bytes;
    }
    if (index!=mini_bytes) return -1;
    return oss_open(memory,sizeof memory,OSS_MINI,128,table,63);
}
int witness_next(unsigned id) { return oss_step(memory,id); }
unsigned witness_count(void) { return oss_position(memory); }
int witness_check(void) {
    static const unsigned expected[]={127,127,13,156,140,125,156,125,125,156,38,20,53,247};
    if (witness_open()!=0) return 0;
    for (unsigned n=0;n<sizeof expected / sizeof *expected;n++) {
        unsigned token=n<3?n+1:expected[n-1];
        if (witness_next(token)!=(int)expected[n]) return 0;
    }
    return 1;
}
