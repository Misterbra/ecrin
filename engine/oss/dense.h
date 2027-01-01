/* BF16 decoder for tied embeddings, SiLU, GQA and ordinary split-half RoPE.
   Included by oss.c so both paths share BF16 conversion and numerical checks.
   Four positions share each matrix read during prompt processing on AVX2. */
#ifndef ECR_DENSE_INCLUDED
#define ECR_DENSE_INCLUDED

enum { DB_TILE=4, DB_MAGIC=0x44ec1201u };
enum { DB_NA, DB_Q, DB_K, DB_V, DB_O, DB_NM, DB_GATE, DB_UP, DB_DOWN,
       DB_BQ, DB_BK, DB_BV };
typedef struct {
    U width, layers, vocab, heads, groups, hidden, fields;
    float eps;
    double ratio; /* theta^(-2/64) */
} DenseShape;
static const DenseShape dense_shapes[]={
    {576,30,49152,9,3,1536,9,1e-5f,0.6978305848598664},
    {896,24,151936,14,2,4864,12,1e-6f,0.6493816315762113},
    {128,2,256,2,1,192,9,1e-5f,0.6978305848598664},
    {128,2,256,2,1,192,12,1e-6f,0.6493816315762113}
};
typedef struct {
    U ok, profile, cap, pos;
    U mode, first, layers, worker, next, batch;
    Z bytes;
    float penalty;
    U prompt_batch;
    Ptr weights[2+12*30];
    float *kv, *scores, *x, *norm, *q, *att, *gate, *up, *logits;
    unsigned char *seen;
} DenseState;

static const DenseShape *db_shape(U profile) {
    return profile>=1 && profile<=sizeof dense_shapes/sizeof *dense_shapes ?
           &dense_shapes[profile-1] : NULL;
}
static int db_alive(const DenseState *s) {
    return s && s->ok==DB_MAGIC && db_shape(s->profile);
}
static Z db_size(const DenseShape *g,U id) {
    Z d=g->width, k=g->groups*64;
    if (id==0) return 2*d*g->vocab;
    if (id==1) return 2*d;
    switch ((id-2)%g->fields) {
        case DB_NA: case DB_NM: case DB_BQ: return 2*d;
        case DB_BK: case DB_BV: return 2*k;
        case DB_Q: case DB_O: return 2*d*d;
        case DB_K: case DB_V: return 2*d*k;
        default: return 2*d*g->hidden;
    }
}
static Z db_cache(const DenseShape *g,U cap,U mode,U layers,U worker) {
    U n=mode==OSS_DENSE_BLOCK ? (worker?layers:g->layers-layers) : (worker?0:g->layers);
    return (Z)cap*n*2*g->groups*64;
}
Z oss_dense_slice_memory(U profile,U cap,U mode,U first,U layers,U worker) {
    return oss_dense_slice_memory_batched(profile,cap,mode,first,layers,worker,DB_TILE);
}
Z oss_dense_slice_memory_batched(U profile,U cap,U mode,U first,U layers,U worker,
                                U prompt_batch) {
    if (prompt_batch!=4 && prompt_batch!=8 && prompt_batch!=16) return 0;
    const DenseShape *g=db_shape(profile);
    if (!g || !cap || cap>2048 || worker>1 || mode>OSS_DENSE_BLOCK) return 0;
    if (mode==0) {
        if (first || layers || worker) return 0;
    } else if (first>=g->layers || !layers || layers>g->layers-first) return 0;
    Z cache=db_cache(g,cap,mode,layers,worker);
    Z vocab=worker ? 0 : g->vocab;
    Z work=prompt_batch*(4*g->width+2*g->hidden)+cap+vocab;
    return sizeof(DenseState)+sizeof(float)*(cache+work)+vocab;
}
Z oss_dense_memory(U profile,U cap) {
    return oss_dense_slice_memory(profile,cap,0,0,0,0);
}
static int db_remote_part(const DenseShape *g,U i,U mode,U first,U layers) {
    if (i<2 || !mode) return 0;
    U layer=(i-2)/g->fields, field=(i-2)%g->fields;
    if (layer<first || layer-first>=layers) return 0;
    return mode==OSS_DENSE_BLOCK || (field>=DB_GATE && field<=DB_DOWN);
}
int oss_dense_reset(void *space) {
    DenseState *s=space;
    if (!db_alive(s)) return OSS_E_ARG;
    s->pos=0; s->next=s->first; s->batch=0;
    if (!s->worker && s->penalty!=1.0f) {
        U n=db_shape(s->profile)->vocab;
        for (U j=0;j<n;j++) s->seen[j]=0;
    }
    return 0;
}
int oss_dense_open(void *space,Z bytes,U profile,U cap,const OssBlob *parts,
                   U count,float penalty) {
    return oss_dense_slice_open(space,bytes,profile,cap,parts,count,penalty,0,0,0,0);
}
int oss_dense_slice_open(void *space,Z bytes,U profile,U cap,const OssBlob *parts,
                         U count,float penalty,U mode,U first,U layers,U worker) {
    return oss_dense_slice_open_batched(space,bytes,profile,cap,parts,count,penalty,
                                        mode,first,layers,worker,DB_TILE);
}
int oss_dense_slice_open_batched(void *space,Z bytes,U profile,U cap,const OssBlob *parts,
                                 U count,float penalty,U mode,U first,U layers,U worker,
                                 U prompt_batch) {
    const DenseShape *g=db_shape(profile);
    Z needed=oss_dense_slice_memory_batched(profile,cap,mode,first,layers,worker,prompt_batch);
    if (!needed || !space || ((uintptr_t)space & 7) || !parts ||
        !sane(penalty) || penalty<1.0f || penalty>2.0f) return OSS_E_ARG;
    if (bytes<needed || count!=2+g->fields*g->layers) return OSS_E_LENGTH;
    if ((uintptr_t)parts%_Alignof(OssBlob) ||
        overlaps(space,needed,parts,count*sizeof *parts)) return OSS_E_ARG;
    for (U i=0;i<count;i++) {
        if (db_remote_part(g,i,mode,first,layers)!=(int)worker) {
            if (parts[i].data || parts[i].size) return OSS_E_LENGTH;
            continue;
        }
        if (!parts[i].data || parts[i].size!=db_size(g,i)) return OSS_E_LENGTH;
        if (overlaps(space,needed,parts[i].data,parts[i].size)) return OSS_E_ARG;
    }
    DenseState *s=space;
    s->profile=profile; s->cap=cap; s->penalty=penalty;
    s->bytes=needed; s->mode=mode; s->worker=worker;
    s->first=first; s->layers=layers; s->prompt_batch=prompt_batch;
    for (U i=0;i<count;i++) s->weights[i]=parts[i].data;
    float *p=(float *)(s+1);
    s->kv=p; p+=db_cache(g,cap,mode,layers,worker);
    s->scores=p; p+=cap;
    s->x=p; p+=prompt_batch*g->width;
    s->norm=p; p+=prompt_batch*g->width;
    s->q=p; p+=prompt_batch*g->width;
    s->att=p; p+=prompt_batch*g->width;
    s->gate=p; p+=prompt_batch*g->hidden;
    s->up=p; p+=prompt_batch*g->hidden;
    s->logits=worker?NULL:p;
    s->seen=worker?NULL:(unsigned char *)(p+g->vocab);
    s->ok=DB_MAGIC;
    return oss_dense_reset(s);
}
U oss_dense_position(const void *space) {
    const DenseState *s=space;
    return db_alive(s)?s->pos:0;
}
const float *oss_dense_logits(const void *space) {
    const DenseState *s=space;
    return db_alive(s) && s->pos?s->logits:NULL;
}

#ifdef __AVX2__
#include <immintrin.h>
static inline __m256 db_load(Ptr p) {
    __m128i lo=_mm_loadu_si128((const __m128i *)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo),16));
}
static inline float db_sum(__m256 sum) {
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}
#endif

/* All input widths are multiples of 16. The same reduction order is used
   for the prompt and the one-position decode path on a given CPU. */
static inline void db_row(Ptr w,U n,const float *x,float *out,U step,U batch,
                          float bias,int residual) {
#ifdef __AVX2__
    __m256 a[DB_TILE], b[DB_TILE];
    for (U i=0;i<batch;i++) a[i]=b[i]=_mm256_setzero_ps();
    for (U j=0;j<n;j+=16) {
        __m256 wa=db_load(w+2*j), wb=db_load(w+2*j+16);
        for (U i=0;i<batch;i++) {
            const float *row=x+i*n+j;
            a[i]=_mm256_add_ps(a[i],_mm256_mul_ps(wa,_mm256_loadu_ps(row)));
            b[i]=_mm256_add_ps(b[i],_mm256_mul_ps(wb,_mm256_loadu_ps(row+8)));
        }
    }
#endif
    for (U i=0;i<batch;i++) {
#ifdef __AVX2__
        float v=db_sum(_mm256_add_ps(a[i],b[i]))+bias;
#else
        float v=inner_bf(n,w,x+i*n)+bias;
#endif
        out[i*step]=residual?out[i*step]+v:v;
    }
}
static void db_linear(U rows,U n,Ptr w,Ptr bias,const float *x,float *out,
                       U step,U batch,int residual) {
    for (U i=0;i<rows;i++,w+=2*n) {
        float z=bias?as_bfloat(bias+2*i):0;
        /* Keep the same reduction order on every transfer. db_row has
           registers for at most four positions, including on wider prompts. */
        U j=0;
        for (;j+DB_TILE<=batch;j+=DB_TILE)
            db_row(w,n,x+j*n,out+i+j*step,step,DB_TILE,z,residual);
        for (;j<batch;j++)
            db_row(w,n,x+j*n,out+i+j*step,step,1,z,residual);
    }
}
static int db_norm(const DenseShape *g,U batch,const float *x,Ptr scale,float *out) {
    U d=g->width;
    for (U i=0;i<batch;i++,x+=d,out+=d) {
        double sum=0;
        for (U j=0;j<d;j++) sum+=(double)x[j]*x[j];
        float v=(float)(sum/d+g->eps);
        if (!sane(v)) return 0;
        float inv=1.0f/__builtin_sqrtf(v);
        for (U j=0;j<d;j++) out[j]=x[j]*inv*as_bfloat(scale+2*j);
        if (!vector_ok(out,d)) return 0;
    }
    return 1;
}
static void db_rotate(const DenseShape *g,float *query,float *key,U pos) {
    double freq=1.;
    for (U j=0;j<32;j++,freq*=g->ratio) {
        float sn,co;
        circle((float)pos*(float)freq,&sn,&co,1.);
        for (U h=0;h<g->heads+g->groups;h++) {
            float *p=h<g->heads ? query+h*64+j : key+(h-g->heads)*64+j;
            float a=p[0], b=p[32];
            p[0]=a*co-b*sn;
            p[32]=a*sn+b*co;
        }
    }
}
static int db_attention(const DenseShape *g,float *cache,float *query,
                        float *out,float *scores,U pos) {
    U k=64*g->groups;
    db_rotate(g,query,cache+2*k*pos,pos);
    for (U h=0;h<g->heads;h++,out+=64,query+=64) {
        U group=h/(g->heads/g->groups);
        float peak=0;
        for (U p=0;p<=pos;p++) {
            const float *key=cache+p*2*k+group*64;
            float dot=0;
            for (U j=0;j<64;j++) dot+=query[j]*key[j];
            float score=dot*(1.0f/8);
            if (!sane(score)) return 0;
            scores[p]=score;
            if (p==0 || score>peak) peak=score;
        }
        float sum=0;
        for (U p=0;p<=pos;p++) {
            scores[p]=down_exp(scores[p]-peak);
            sum+=scores[p];
        }
        if (!sane(sum) || sum<=0) return 0;
        for (U j=0;j<64;j++) out[j]=0;
        for (U p=0;p<=pos;p++) {
            const float *val=cache+p*2*k+k+group*64;
            float prob=scores[p]/sum;
            for (U j=0;j<64;j++) out[j]+=prob*val[j];
        }
    }
    return 1;
}
static void db_mlp(DenseState *s,const DenseShape *g,Ptr const *t,U batch,
                   const float *input,int residual) {
    U d=g->width, h=g->hidden;
    db_linear(h,d,t[DB_GATE],NULL,input,s->gate,h,batch,0);
    db_linear(h,d,t[DB_UP],NULL,input,s->up,h,batch,0);
    for (U j=0;j<h*batch;j++) {
        float a=s->gate[j];
        float b=down_exp(a>=0?-a:a);
        s->gate[j]=(a>=0?a:a*b)/(1+b)*s->up[j];
    }
    db_linear(d,h,t[DB_DOWN],NULL,s->gate,s->x,d,batch,residual);
}
static int db_exchange(DenseState *s,U l,U batch,U n,const float *input,
                       OssDenseCall call,int residual) {
    if (!call || !vector_ok(input,n)) return OSS_E_REMOTE;
    /* Require the peer to write every output, also on the last chunk. */
    for (U j=0;j<n;j++) s->att[j]=nan_value();
    if (call(s->pos,l,batch,n,input,s->att) || !vector_ok(s->att,n)) return OSS_E_REMOTE;
    for (U j=0;j<n;j++) s->x[j]=residual?s->x[j]+s->att[j]:s->att[j];
    return 0;
}
static int db_layers(DenseState *s,const DenseShape *g,U batch,OssDenseCall call) {
    U d=g->width, k=g->groups*64;
    U end=s->first+s->layers, limit=s->worker?end:g->layers;
    U local=0;
    for (U l=s->worker?s->first:0;l<limit;l++) {
        int remote=!s->worker && l>=s->first && l<end;
        if (remote && s->mode==OSS_DENSE_BLOCK) {
            int rc=db_exchange(s,l,batch,d*batch,s->x,call,0);
            if (rc) return rc;
            l=end-1;
            continue;
        }
        Ptr const *t=s->weights+2+l*g->fields;
        int bias=g->fields==12;
        float *cache=s->kv+(Z)local++*s->cap*2*k;
        float *kv=cache+2*k*s->pos;
        if (!db_norm(g,batch,s->x,t[DB_NA],s->norm)) return OSS_E_NUMERIC;
        db_linear(d,d,t[DB_Q],bias?t[DB_BQ]:NULL,s->norm,s->q,d,batch,0);
        db_linear(k,d,t[DB_K],bias?t[DB_BK]:NULL,s->norm,kv,2*k,batch,0);
        db_linear(k,d,t[DB_V],bias?t[DB_BV]:NULL,s->norm,kv+k,2*k,batch,0);
        for (U i=0;i<batch;i++)
            if (!db_attention(g,cache,s->q+i*d,s->att+i*d,s->scores,s->pos+i))
                return OSS_E_NUMERIC;
        db_linear(d,d,t[DB_O],NULL,s->att,s->x,d,batch,1);
        if (!db_norm(g,batch,s->x,t[DB_NM],s->norm)) return OSS_E_NUMERIC;
        if (remote) {
            int rc=db_exchange(s,l,batch,d*batch,s->norm,call,1);
            if (rc) return rc;
        } else db_mlp(s,g,t,batch,s->norm,1);
    }
    return 0;
}
int oss_dense_slice_run(void *space,U pos,U layer,U batch,U n,
                        const float *input,float *output) {
    DenseState *s=space;
    if (!db_alive(s) || !s->worker || !input || !output ||
        (uintptr_t)input%_Alignof(float) || (uintptr_t)output%_Alignof(float)) return OSS_E_ARG;
    const DenseShape *g=db_shape(s->profile);
    if (!batch || batch>s->prompt_batch || n!=batch*g->width || batch>s->cap-s->pos)
        return OSS_E_LENGTH;
    Z bytes=n*sizeof(float);
    if (overlaps(space,s->bytes,input,bytes) || overlaps(space,s->bytes,output,bytes) ||
        overlaps(input,bytes,output,bytes)) return OSS_E_ARG;
    s->ok=0;
    if (pos!=s->pos || layer!=s->next || (s->batch && batch!=s->batch))
        return OSS_E_REMOTE;
    if (!vector_ok(input,n)) return OSS_E_NUMERIC;
    if (s->mode==OSS_DENSE_BLOCK) {
        for (U j=0;j<n;j++) s->x[j]=input[j];
        int rc=db_layers(s,g,batch,NULL);
        if (rc) return rc;
        s->pos+=batch;
    } else {
        db_mlp(s,g,s->weights+2+layer*g->fields,batch,input,0);
        s->batch=batch;
        if (++s->next==s->first+s->layers) {
            s->next=s->first;
            s->batch=0;
            s->pos+=batch;
        }
    }
    if (!vector_ok(s->x,n)) return OSS_E_NUMERIC;
    for (U j=0;j<n;j++) output[j]=s->x[j];
    s->ok=DB_MAGIC;
    return 0;
}
static int db_block(DenseState *s,const DenseShape *g,const U *ids,U batch,OssDenseCall call) {
    U d=g->width;
    for (U i=0;i<batch;i++) {
        Ptr row=s->weights[0]+(Z)ids[i]*2*d;
        for (U j=0;j<d;j++) s->x[i*d+j]=as_bfloat(row+2*j);
        if (s->penalty!=1.0f) s->seen[ids[i]]=1;
    }
    int rc=db_layers(s,g,batch,call);
    if (rc) return rc;
    s->pos+=batch;
    return 0;
}
int oss_dense_eval(void *space,const U *ids,U count) {
    return oss_dense_slice_eval(space,ids,count,NULL);
}
int oss_dense_slice_eval(void *space,const U *ids,U count,OssDenseCall call) {
    DenseState *s=space;
    if (!db_alive(s) || !ids || !count || (uintptr_t)ids%_Alignof(U)) return OSS_E_ARG;
    if (s->worker || ((s->mode!=0)!=(call!=NULL))) return OSS_E_ARG;
    if (count>s->cap-s->pos) return OSS_E_CONTEXT;
    if (overlaps(space,s->bytes,ids,count*sizeof *ids)) return OSS_E_ARG;
    const DenseShape *g=db_shape(s->profile);
    for (U j=0;j<count;j++) if (ids[j]>=g->vocab) return OSS_E_ARG;
    /* A numerical error may leave a partially updated cache. Invalidate it. */
    s->ok=0;
    U last=0;
    for (U j=0;j<count;j+=last) {
        last=minimum(s->prompt_batch,count-j);
        int rc=db_block(s,g,ids+j,last,call);
        if (rc) return rc;
    }
    if (!db_norm(g,1,s->x+(last-1)*g->width,s->weights[1],s->norm))
        return OSS_E_NUMERIC;
    db_linear(g->vocab,g->width,s->weights[0],NULL,s->norm,s->logits,g->vocab,1,0);
    U best=0;
    float peak=0;
    for (U j=0;j<g->vocab;j++) {
        float v=s->logits[j];
        if (s->penalty!=1.0f && s->seen[j])
            v=v<0?v*s->penalty:v/s->penalty;
        if (!sane(v)) return OSS_E_NUMERIC;
        if (!j || v>peak) { best=j; peak=v; }
    }
    s->ok=DB_MAGIC;
    return (int)best;
}
#endif
