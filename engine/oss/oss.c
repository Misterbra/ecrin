/* Décodeur à pas unique. Option NEON pour les projections, sans tas ni libm. */
#include "oss.h"
#include "craft/half.h"
#include "frequencies.h"
#ifdef ECR_ARM_MXFP4
#include "arm/mxfp4.h"
#endif
typedef uint32_t U;
typedef uint64_t Z;
typedef const unsigned char *Ptr;

typedef struct {
    U d, layers, vocab, heads, groups, head, hidden, experts, top, window, max;
} Geo;

static const Geo small = {32,4,256,4,2,16,64,4,2,8,128};
static const Geo full = {2880,36,201088,64,8,64,2880,128,4,128,131072};
static const Geo *geometry(U profile) {
    return profile==OSS_MINI ? &small : profile==OSS_120B ? &full : NULL;
}
static U minimum(U a,U b) { return a<b?a:b; }
enum {
    NA, SINK, WQKV, BQKV, WO, BO, NM, WG, BG,
    W1, S1, B1, W2, S2, B2, FIELDS
};
typedef struct {
    const Geo *g;
    U limit, pos, ok, has;
    Ptr part[3+FIELDS*36];
    float *kv, *scores, *x, *normed, *qkv, *attended, *gate, *z;
    float *logits;
    U routing[36*4];
} Session;

U oss_count(U profile) {
    const Geo *g=geometry(profile);
    return g?3+FIELDS*g->layers:0;
}
Z oss_size(U profile, U slot) {
    const Geo *g=geometry(profile);
    if (!g || slot>=oss_count(profile)) return 0;
    Z d=g->d, q=g->heads*g->head, k=g->groups*g->head;
    Z e=g->experts, f=g->hidden;
    if (slot<3) return slot==1 ? d*4 : g->vocab*d*2;
    switch ((slot-3)%FIELDS) {
        case NA: case NM: return 4*d;
        case SINK: return 2*g->heads;
        case WQKV: return 2*d*(q+2*k);
        case BQKV: return 2*(q+2*k);
        case WO: return 2*q*d;
        case BO: return 2*d;
        case WG: return 2*e*d;
        case BG: return 2*e;
        case W1: return e*f*d;
        case S1: return e*f*d/16;
        case B1: return 4*e*f;
        case W2: return e*f*d/2;
        case S2: return e*f*d/32;
        case B2: return 2*e*d;
        default: return 0;
    }
}
Z oss_weights(U profile) {
    Z total=0;
    for (U i=0;i<oss_count(profile);i++) total+=oss_size(profile,i);
    return total;
}
Z oss_kv(U profile,U cap) {
    const Geo *g=geometry(profile);
    if (!g || cap==0 || cap>g->max) return 0;
    Z width=(Z)g->groups*g->head;
    return (Z)g->layers*width*(cap+minimum(cap,g->window))*sizeof(float);
}
Z oss_memory(U profile,U cap) {
    const Geo *g=geometry(profile);
    Z persistent=oss_kv(profile,cap);
    if (!persistent) return 0;
    Z temps=cap+2*g->d+2*(g->heads+g->groups)*g->head+g->experts+2*g->hidden+g->vocab;
    Z total=sizeof(Session)+persistent+sizeof(float)*temps;
    return total>SIZE_MAX?0:total;
}

static int overlaps(const void *p,Z x,const void *q,Z y) {
    uintptr_t a=(uintptr_t)p,b=(uintptr_t)q;
    return a<b ? b-a<x : a-b<y;
}

static int usable(const Session *s) {
    return s && s->ok==0xec050501u && (s->g==&small || s->g==&full);
}
int oss_open(void *space,Z bytes,U profile,U cap,const OssBlob *parts,U count) {
    return oss_open_split(space,bytes,profile,cap,parts,count,0);
}
int oss_open_split(void *space,Z bytes,U profile,U cap,const OssBlob *parts,U count,Z layers) {
    Z needed=oss_memory(profile,cap);
    if (!needed || !space || ((uintptr_t)space & 7) || !parts) return OSS_E_ARG;
    if (bytes<needed || count!=oss_count(profile)) return OSS_E_LENGTH;
    if ((layers>>geometry(profile)->layers) ||
        ((uintptr_t)parts%_Alignof(OssBlob)) ||
        overlaps(space,needed,parts,count*sizeof *parts)) return OSS_E_ARG;
    for (U i=0;i<count;i++) {
        if (i>=3 && (i-3)%FIELDS>=W1 && ((layers>>((i-3)/FIELDS))&1)) {
            if (parts[i].data || parts[i].size) return OSS_E_LENGTH;
            continue;
        }
        if (!parts[i].data || parts[i].size!=oss_size(profile,i) || parts[i].size>SIZE_MAX)
            return OSS_E_LENGTH;
        if (overlaps(space,needed,parts[i].data,parts[i].size)) return OSS_E_ARG;
    }
    Session *s=(Session*)space;
    s->ok=0;
    const Geo *g=geometry(profile);
    s->g=g;
    s->limit=cap;
    for (U i=0;i<count;i++) s->part[i]=parts[i].data;
    float *p=(float*)(s+1);
    s->kv=p; p+=oss_kv(profile,cap)/sizeof(float);
    s->scores=p; p+=cap;
    s->x=p; p+=g->d;
    s->normed=p; p+=g->d;
    s->qkv=p; p+=(g->heads+2*g->groups)*g->head;
    s->attended=p; p+=g->heads*g->head;
    s->gate=p; p+=g->experts;
    s->z=p; p+=2*g->hidden;
    s->logits=p;
    s->ok=0xec050501u;
    return oss_reset(space);
}
int oss_reset(void *space) {
    Session *s=space;
    if (!usable(s)) return OSS_E_ARG;
    /* Le premier pas réécrit toutes les cases qu'il rend visibles. */
    s->pos=0;
    s->has=0;
    return 0;
}
U oss_position(const void *space) {
    const Session *s=space;
    return usable(s)?s->pos:0;
}
const float *oss_logits(const void *space) {
    const Session *s=space;
    return usable(s) && s->has?s->logits:NULL;
}
const U *oss_routes(const void *space) {
    const Session *s=space;
    return usable(s) && s->has?s->routing:NULL;
}

typedef union { U bits; float f; } Word;
static float from_bits(U n) { Word t={.bits=n}; return t.f; }
static int sane(float x) { Word v={.f=x}; return (v.bits&0x7f800000u)!=0x7f800000u; }
static int vector_ok(const float *v,U size) {
    for (U i=0;i<size;i++) if (!sane(v[i])) return 0;
    return 1;
}
static float as_bfloat(Ptr p) { return from_bits(((U)p[0]<<16)|((U)p[1]<<24)); }
static float as_float(Ptr p) {
    return from_bits((U)p[0]|((U)p[1]<<8)|((U)p[2]<<16)|((U)p[3]<<24));
}
static float nan_value(void) { return from_bits(0x7fc00000); }
static const float fp4[16]={0,.5f,1,1.5f,2,3,4,6,-0.0f,-.5f,-1,-1.5f,-2,-3,-4,-6};
static float block_size(U exp) {
    return exp==255?nan_value():from_bits(exp?exp<<23:0x00400000u);
}
float oss_decode4(U code,U scale) {
    if (code>=16 || scale>=255) return nan_value();
    return fp4[code]*block_size(scale);
}
/* Toutes les exponentielles sont de signe négatif après recentrage. */
static float down_exp(float x) {
    if (!sane(x) || x>0) return nan_value();
    if (x < -87) return 0;
    U n=(U)(-x*1.4426950408889634f+0.5f);
    double r=x+(double)n*0.6931471805599453;
    double y=1+r*(1+r*(.5+r*(1./6+r*(1./24+r*(1./120+r*(1./720+r/5040))))));
    return (float)y*from_bits((127-n)<<23);
}
static int normalize(U d,const float *x,Ptr w,float *out) {
    double sum=0;
    for (U i=0;i<d;i++) sum+=(double)x[i]*x[i];
    float q=(float)(sum/d+1e-5);
    if (!sane(q)) return 0;
    float inv=1.0f/__builtin_sqrtf(q);
    for (U i=0;i<d;i++) out[i]=x[i]*inv*as_float(w+4*i);
    return vector_ok(out,d);
}
static float inner_bf(U n, Ptr row, const float *x) {
    float a=0,b=0,c=0,d=0;
    for (U j=0;j<n;j+=4,row+=8) {
        a+=x[j]*as_bfloat(row);
        b+=x[j+1]*as_bfloat(row+2);
        c+=x[j+2]*as_bfloat(row+4);
        d+=x[j+3]*as_bfloat(row+6);
    }
    return (a+c)+(b+d);
}
static void dense(U rows,U n,Ptr w,Ptr bias,const float *x,float *out,int skip) {
    for (U i=0;i<rows;i++,w+=n*2) {
        float v=inner_bf(n,w,x)+(bias?as_bfloat(bias+2*i):0);
        out[i]=skip?out[i]+v:v;
    }
}
#ifdef ECR_X64_MXFP4
#include "layer/avx2.h"
#endif
#ifdef ECR_ROW_PREFETCH
/* Adapted from the Strata CPU row prefetch approach. See LICENSES/strata.txt.
 * Bound every hint to the current expert. Block codes and E8M0 scales use
 * separate arrays. Fetch two rows ahead without changing arithmetic. */
static inline void prefetch_expert_row(Ptr data, U bytes) {
    for (U offset = 0; offset < bytes; offset += 64)
        __builtin_prefetch(data + 2 * bytes + offset, 0, 2);
}
#endif
static int expert_projection(U id,U rows,U cols,Ptr const *t,const float *x,
                             float *out,float weight,int skip) {
    Z start=(Z)id*rows;
    Ptr weights=t[0]+start*(cols/2);
    Ptr scales=t[1]+start*(cols/32);
    Ptr bias=t[2]+start*2;
    for (U row=0; row<rows; row++) {
#ifdef ECR_ROW_PREFETCH
        if (row + 2 < rows) {
            prefetch_expert_row(weights, cols / 2);
            prefetch_expert_row(scales, cols / 32);
        }
#endif
        float value=as_bfloat(bias+row*2);
#if defined(ECR_ARM_MXFP4) || defined(ECR_X64_MXFP4)
#ifdef ECR_ARM_MXFP4
        value=ecr_arm_mxfp4(weights,scales,x,cols,value);
#else
        value=oss_test_dot(weights,scales,x,cols,value);
#endif
        weights+=cols/2;
        scales+=cols/32;
#else
        for (U j=0;j<cols;j+=32,weights+=16,scales++) {
            float dot=0;
            for (U k=0;k<16;k++) {
                U bits=weights[k];
                dot+=fp4[bits & 15]*x[j+k*2]+fp4[bits>>4]*x[j+k*2+1];
            }
            value+=dot*block_size(*scales);
        }
#endif
        if (!sane(value)) return 0;
        out[row]=(skip?out[row]:0)+value*weight;
    }
    return 1;
}
/* Réduction en quadrants. L'angle maximum est borné par la longueur du profil. */
static void circle(double angle,float *sine,float *cosine,double gain) {
    U n=(U)(angle*0.63661977236758134+0.5);
    double x=angle-(double)n*1.57079632679489662;
    double x2=x*x;
    double sn=x*(1+x2*(-1./6+x2*(1./120+x2*(-1./5040+x2*(1./362880-x2/39916800)))));
    double co=1+x2*(-.5+x2*(1./24+x2*(-1./720+x2*(1./40320-x2/3628800))));
    double a=n&1?co:sn, b=n&1?-sn:co;
    *sine=(float)((n&2?-a:a)*gain);
    *cosine=(float)((n&2?-b:b)*gain);
}
static void rotate(Session *s) {
    const Geo *g=s->g;
    const double *omega=g->head==16?omega16:omega64;
    for (U i=0;i<g->head/2;i++) {
        float sn,co;
        circle(s->pos*omega[i],&sn,&co,focus);
        for (U j=0;j<g->heads+g->groups;j++) {
            float *p=s->qkv+j*g->head+i;
            float a=p[0], b=p[g->head/2];
            p[0]=a*co-b*sn;
            p[g->head/2]=a*sn+b*co;
        }
    }
}
static int attention(Session *s, U l, Ptr const *t) {
    const Geo *g=s->g;
    U d=g->d, r=g->head, q=g->heads*r, kv=g->groups*r;
    if (!normalize(d,s->x,t[NA],s->normed)) return 0;
    dense(q+2*kv,d,t[WQKV],t[BQKV],s->normed,s->qkv,0);
    if (!vector_ok(s->qkv,q+2*kv)) return 0;
    rotate(s);
    U window=minimum(g->window,s->limit);
    U length=l&1?s->limit:window;
    Z slot=(Z)(l/2)*(s->limit+window)+(l&1?window:0);
    float *cache=s->kv+2*kv*slot;
    float *row=cache+2*kv*(s->pos%length);
    for (U j=0;j<2*kv;j++) row[j]=s->qkv[q+j];
    U past=minimum(length,s->pos+1);
    U first=s->pos+1-past;
    float scale=1/__builtin_sqrtf((float)r);
    for (U h=0;h<g->heads;h++) {
        U group=h/(g->heads/g->groups);
        float *a=s->attended+h*r, *query=s->qkv+h*r;
        float sink=as_bfloat(t[SINK]+2*h), peak=sink;
        for (U p=0;p<past;p++) {
            const float *key=cache+2*kv*((first+p)%length)+group*r;
            float dot=0;
            for (U j=0;j<r;j++) dot+=query[j]*key[j];
            s->scores[p]=dot*scale;
            if (s->scores[p]>peak) peak=s->scores[p];
        }
        double sum=down_exp(sink-peak);
        for (U j=0;j<r;j++) a[j]=0;
        for (U p=0;p<past;p++) {
            const float *value=cache+2*kv*((first+p)%length)+group*r+kv;
            float coeff=down_exp(s->scores[p]-peak);
            sum+=coeff;
            for (U j=0;j<r;j++) a[j]+=coeff*value[j];
        }
        for (U j=0;j<r;j++) a[j]/=(float)sum;
    }
    dense(d,q,t[WO],t[BO],s->attended,s->x,1);
    return vector_ok(s->x,d);
}

_Static_assert(sizeof(OssRequest)==56,"ABI de chaque transfert");
static int compute(const Geo *g,Ptr const *t,const U *ids,const float *p,
                   const float *input,float *out,float *z) {
    for (U i=0;i<g->top;i++) {
        U e=ids[i];
        if (!expert_projection(e,2*g->hidden,g->d,t,input,z,1,0)) return OSS_E_NUMERIC;
        for (U j=0;j<g->hidden;j++) {
            float gate=z[2*j], up=z[2*j+1];
            if (gate>7) gate=7;
            up=up>7?7:up< -7?-7:up;
            /* Éviter un débordement avant la coupure de down_exp à -87. */
            float v=gate < -87.0f/1.702f ? 0 : down_exp((gate<0?gate:-gate)*1.702f);
            z[j]=gate*(gate<0?v:1)/(1+v)*(1+up);
        }
        if (!expert_projection(e,g->d,g->hidden,t+3,z,out,p[i],i!=0)) return OSS_E_NUMERIC;
    }
    return vector_ok(out,g->d)?0:OSS_E_NUMERIC;
}
Z oss_expert_memory(U profile) {
    const Geo *g=geometry(profile);
    return g?(Z)2*g->hidden*sizeof(float):0;
}
static int valid_request(const Geo *g,const OssRequest *r) {
    if (!g || r->layer>=g->layers || r->position>=g->max || r->width!=g->d ||
        r->experts!=g->experts || r->selected!=g->top) return 0;
    double sum=0;
    for (U i=0;i<4;i++) {
        U id=r->ids[i];
        float x=r->probability[i];
        if (i>=g->top) {
            if (x!=0 || id) return 0;
            continue;
        }
        if (!sane(x) || x<0 || x>1 || id>=g->experts || (i && x>r->probability[i-1]))return 0;
        for (U j=0;j<i;j++)if(id==r->ids[j])return 0;
        sum+=x;
    }
    return sum>=1.0-2e-6 && sum<=1.0+2e-6;
}
int oss_craft_pack(const OssRequest *r,const float *hidden,U width,unsigned char *dst,Z bytes) {
    if (!r || !hidden || !dst || (uintptr_t)r%_Alignof(OssRequest) || ((uintptr_t)hidden&3) ||
        r->profile!=OSS_120B || !valid_request(&full,r))return OSS_E_ARG;
    if (width!=full.d || bytes!=OSS_CRAFT_INPUT_BYTES)return OSS_E_LENGTH;
    if (overlaps(dst,bytes,hidden,width*sizeof(float)) ||
        overlaps(dst,bytes,r,sizeof *r))return OSS_E_ARG;
    for (U j=0;j<width;j++) {
        float x=hidden[j];
        if (!sane(x) || x>65504.f || x< -65504.f)return OSS_E_NUMERIC;
    }
    for (U j=0;j<width;j++)ecr_write_half(dst+2*j,hidden[j]);
    /* Les poids sont indexés par numéro d'expert, et non par leur rang.
       Le routeur a déjà normalisé le top 4. Aucune seconde normalisation. */
    for (U j=OSS_CRAFT_IDS;j<OSS_CRAFT_INPUT_BYTES;j++)dst[j]=0;
    for (U i=0;i<full.top;i++) {
        U id=r->ids[i];
        dst[OSS_CRAFT_IDS+4*i]=(unsigned char)id; /* id < 128, trois octets hauts nuls */
        ecr_write_half(dst+OSS_CRAFT_PROBS+2*id,r->probability[i]);
    }
    return 0;
}
int oss_craft_unpack(Ptr src,Z bytes,float *dst,U width) {
    if (!src || !dst || ((uintptr_t)dst&3))return OSS_E_ARG;
    if (bytes!=OSS_CRAFT_OUTPUT_BYTES || width!=full.d)return OSS_E_LENGTH;
    if (overlaps(src,bytes,dst,width*sizeof(float)))return OSS_E_ARG;
    for (U i=0;i<width;i++)
        if ((src[2*i+1]&0x7cu)==0x7cu)return OSS_E_NUMERIC;
    for (U i=0;i<width;i++)dst[i]=ecr_half_value((uint16_t)(src[2*i]|((U)src[2*i+1]<<8)));
    return 0;
}

int oss_experts(const OssRequest *r,const OssBlob *parts,U count,const float *input,
                float *output,void *memory,Z bytes) {
    if (!r || !parts || !input || !output || !memory ||
        (((uintptr_t)memory|(uintptr_t)output|(uintptr_t)input)&3))return OSS_E_ARG;
    const Geo *g=geometry(r->profile);
    if (!valid_request(g,r)) return OSS_E_ARG;
    Z scratch=oss_expert_memory(r->profile), vector=g->d*sizeof(float);
    if (count!=6 || bytes<scratch)return OSS_E_LENGTH;
    if (overlaps(output,vector,input,vector) || overlaps(memory,scratch,output,vector) ||
        overlaps(memory,scratch,input,vector) || overlaps(output,vector,r,sizeof *r) ||
        overlaps(memory,scratch,r,sizeof *r) || overlaps(output,vector,parts,count*sizeof *parts) ||
        overlaps(memory,scratch,parts,count*sizeof *parts))return OSS_E_ARG;
    Ptr weights[6];
    for (U i=0;i<6;i++) {
        Z size=oss_size(r->profile,3+r->layer*FIELDS+W1+i);
        if (!parts[i].data || parts[i].size!=size || size>SIZE_MAX) return OSS_E_LENGTH;
        if (overlaps(output,vector,parts[i].data,size) || overlaps(memory,scratch,parts[i].data,size))
            return OSS_E_ARG;
        weights[i]=parts[i].data;
    }
    if (!vector_ok(input,g->d))return OSS_E_NUMERIC;
    return compute(g,weights,r->ids,r->probability,input,output,memory);
}

/* Même normalisation, classement et pondération pour la session complète
   et pour une couche isolée. À score égal, conserver l'indice le plus bas. */
static int route(const Geo *g,U layer,U pos,Ptr scale,Ptr matrix,Ptr bias,
                 const float *input,float *normalized,float *gate,OssRequest *out) {
    if (!normalize(g->d,input,scale,normalized))return OSS_E_NUMERIC;
    dense(g->experts,g->d,matrix,bias,normalized,gate,0);
    if (!vector_ok(gate,g->experts))return OSS_E_NUMERIC;
    OssRequest job={g==&small?OSS_MINI:OSS_120B,layer,pos,g->d,g->experts,g->top,{0},{0}};
    U *ids=job.ids;
    for (U e=0;e<g->experts;e++) {
        U index=minimum(e,g->top);
        while (index && gate[e]>gate[ids[index-1]]) {
            if (index<g->top) ids[index]=ids[index-1];
            index--;
        }
        if (index<g->top) ids[index]=e;
    }
    float sum=0;
    for (U i=0;i<g->top;i++) {
        job.probability[i]=down_exp(gate[ids[i]]-gate[ids[0]]);
        sum+=job.probability[i];
    }
    for (U i=0;i<g->top;i++)job.probability[i]/=sum;
    if (!valid_request(g,&job))return OSS_E_NUMERIC;
    *out=job;
    return 0;
}

int oss_route(U profile,U layer,U pos,const OssBlob *parts,U count,const float *input,
              U width,float *normalized,OssRequest *job) {
    const Geo *g=geometry(profile);
    if (!g || layer>=g->layers || pos>=g->max || !parts || !input || !normalized || !job ||
        (uintptr_t)parts%_Alignof(OssBlob) || (uintptr_t)job%_Alignof(OssRequest) ||
        (((uintptr_t)input|(uintptr_t)normalized)&3))return OSS_E_ARG;
    if (count!=3 || width!=g->d)return OSS_E_LENGTH;
    Z bytes=width*sizeof(float);
    if (overlaps(normalized,bytes,input,bytes) || overlaps(job,sizeof *job,input,bytes) ||
        overlaps(job,sizeof *job,normalized,bytes) ||
        overlaps(job,sizeof *job,parts,count*sizeof *parts) ||
        overlaps(normalized,bytes,parts,count*sizeof *parts))return OSS_E_ARG;
    for (U i=0;i<count;i++) {
        Z size=oss_size(profile,3+layer*FIELDS+NM+i);
        if (!parts[i].data || parts[i].size!=size)return OSS_E_LENGTH;
        if (overlaps(job,sizeof *job,parts[i].data,size) ||
            overlaps(normalized,bytes,parts[i].data,size))return OSS_E_ARG;
    }
    float gate[128];
    return route(g,layer,pos,parts[0].data,parts[1].data,parts[2].data,input,normalized,gate,job);
}

static int mixture(Session *s,U l,Ptr const *t,const OssLink *link) {
    const Geo *g=s->g;
    OssRequest job;
    int status=route(g,l,s->pos,t[NM],t[WG],t[BG],s->x,s->normed,s->gate,&job);
    if (status)return status;
    U *ids=s->routing+l*g->top;
    for (U i=0;i<g->top;i++)ids[i]=job.ids[i];
    /* L'attention est terminée. Son tampon contient 64 ou 4096 flottants,
       donc toujours au moins width, sans empiéter sur le cache KV. */
    float *out=s->attended;
    if (!t[W1]) {
        for (U j=0;j<g->d;j++)out[j]=nan_value();
        if (link->execute(link->user,&job,s->normed,out) || !vector_ok(out,g->d))
            return OSS_E_REMOTE;
    } else {
        int rc=compute(g,t+W1,ids,job.probability,s->normed,out,s->z);
        if (rc) return rc;
    }
    for (U j=0;j<g->d;j++)s->x[j]+=out[j];
    return vector_ok(s->x,g->d)?0:OSS_E_NUMERIC;
}
int oss_step(void *space,U token) {
    return oss_step_split(space,token,NULL);
}
int oss_step_split(void *space,U token,const OssLink *link) {
    Session *s=space;
    if (!usable(s) || token>=s->g->vocab) return OSS_E_ARG;
    if (s->pos>=s->limit) return OSS_E_CONTEXT;
    const Geo *g=s->g;
    Z layers=link?link->layers:0;
    if ((layers>>g->layers) || (layers && !link->execute))return OSS_E_ARG;
    for (U l=0;l<g->layers;l++)
        if (((layers>>l)&1)!=(!s->part[3+l*FIELDS+W1])) return OSS_E_ARG;
    s->has=0;
    s->ok=0; /* Plus d'historique utilisable si un transfert ou un calcul échoue. */
    Ptr embedding=s->part[0]+(Z)token*g->d*2;
    for (U j=0;j<g->d;j++) s->x[j]=as_bfloat(embedding+j*2);
    for (U l=0;l<g->layers;l++) {
        Ptr const *t=s->part+3+l*FIELDS;
        if (!attention(s,l,t)) return OSS_E_NUMERIC;
        int rc=mixture(s,l,t,link);
        if (rc) return rc;
    }
    if (!normalize(g->d,s->x,s->part[1],s->normed)) return OSS_E_NUMERIC;
    dense(g->vocab,g->d,s->part[2],NULL,s->normed,s->logits,0);
    if (!vector_ok(s->logits,g->vocab)) return OSS_E_NUMERIC;
    U best=0;
    for (U j=1;j<g->vocab;j++) if (s->logits[j]>s->logits[best]) best=j;
    s->pos++;
    s->has=1;
    s->ok=0xec050501u;
    return (int)best;
}

#ifdef ECR_DENSE_BF16
#include "dense.h"
#endif
