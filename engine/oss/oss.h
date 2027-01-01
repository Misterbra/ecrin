#ifndef ECRIN_OSS_H
#define ECRIN_OSS_H
#include <stddef.h>
#include <stdint.h>
/* Entrées empruntées, valides et immuables pendant toute la session.
   Arène indépendante alignée sur 8. Une session traite une suite de tokens.
   Une ouverture refusée laisse l'arène inchangée. Si une session y était
   active, ses entrées demeurent empruntées, jusqu'à la fin de son utilisation
   ou jusqu'à une réouverture réussie. Tables et données hors de l'arène. */
enum { OSS_MINI=1, OSS_120B=2 };
enum { OSS_E_ARG=-1, OSS_E_LENGTH=-2, OSS_E_NUMERIC=-3, OSS_E_CONTEXT=-4,
       OSS_E_REMOTE=-5 };
typedef struct { const unsigned char *data; uint64_t size; } OssBlob;
uint32_t oss_count(uint32_t profile);
uint64_t oss_size(uint32_t profile, uint32_t slot);
uint64_t oss_weights(uint32_t profile);
uint64_t oss_kv(uint32_t profile, uint32_t context);
uint64_t oss_memory(uint32_t profile, uint32_t context);
int oss_open(void *space, uint64_t bytes, uint32_t profile, uint32_t context,
             const OssBlob *parts, uint32_t count);
/* Placement fixe par couche. Les six champs de projections distantes sont
   obligatoirement {NULL,0} dans la table hôte. Couche 0 = bit de poids faible.
   Toutes les adresses de la requête restent valides jusqu'au retour du rappel.
   L'entrée représente le vecteur normalisé et la sortie la somme pondérée,
   AVANT ajout du résidu. Le rappel ne doit pas réentrer dans cette session.
   Zéro annonce la réussite complète. Tout autre code invalide la session. */
typedef struct {
    uint32_t profile, layer, position, width, experts, selected;
    uint32_t ids[4];
    float probability[4];
} OssRequest;
typedef int (*OssCall)(void *user,const OssRequest*,const float *input,float *output);
typedef struct { uint64_t layers; void *user; OssCall execute; } OssLink;
int oss_open_split(void *space, uint64_t bytes, uint32_t profile, uint32_t cap,
                   const OssBlob *parts, uint32_t count, uint64_t layers);
int oss_step_split(void *space, uint32_t token, const OssLink *link);
/* Couche isolée, juste après le résidu d'attention. Les trois champs sont
   l'échelle RMSNorm (F32), la matrice et les biais du routeur (BF16).
   input et normalized ont chacun width flottants, en mémoire distincte.
   Les deux sorties ne recouvrent ni les entrées ni la table. Sur succès,
   fournir job et normalized à oss_experts. Ignorer les sorties sur erreur. */
int oss_route(uint32_t profile, uint32_t layer, uint32_t position,
              const OssBlob *parts, uint32_t count, const float *input,
              uint32_t width, float *normalized, OssRequest *job);
/* Tampons d’échange de laboratoire pour une seule position, profil 120B.
   Trois tenseurs consécutifs little-endian en entrée du graphe, aucun en-tête.
   FP16 [1,1,2880], INT32 [1,4], FP16 [1,128]. La sortie attendue du graphe
   est FP16 [1,1,2880]. Ces tailles excluent le format physique du pilote.
   Aucun appel au matériel. Les buffers sont distincts et les données FP32
   sont alignées. Un refus ne modifie aucun octet du tampon de destination. */
enum { OSS_CRAFT_IDS=5760, OSS_CRAFT_PROBS=5776,
       OSS_CRAFT_INPUT_BYTES=6032, OSS_CRAFT_OUTPUT_BYTES=5760 };
int oss_craft_pack(const OssRequest *job,const float *hidden,uint32_t width,
                   unsigned char *dst,uint64_t bytes);
int oss_craft_unpack(const unsigned char *src,uint64_t bytes,float *dst,uint32_t width);
/* Côté calculateur, 6 champs empruntés dans l'ordre W1 S1 B1 W2 S2 B2.
   Entrée, sortie et espace de travail sont distincts et alignés pour float.
   La table, la requête et les poids ne recouvrent aucun tampon modifiable.
   Une sortie après erreur doit être ignorée en totalité. */
uint64_t oss_expert_memory(uint32_t profile);
int oss_experts(const OssRequest*, const OssBlob *parts, uint32_t count,
                const float *input, float *output, void *memory, uint64_t bytes);
int oss_reset(void *space);
int oss_step(void *space, uint32_t token);
const float *oss_logits(const void *space);
const uint32_t *oss_routes(const void *space);
uint32_t oss_position(const void *space);
float oss_decode4(uint32_t code, uint32_t scale);

#ifdef ECR_DENSE_BF16
/* The BF16 host path shares the numerical primitives above. A session borrows
   immutable weights until closed. Use a separate, eight-byte aligned arena.
   Profiles 1 and 2 are the supported checkpoints, 3 and 4 are test fixtures.
   eval consumes every input ID and returns the greedy continuation ID. It
   exposes raw, unpenalized scores until reset or the next successful eval.
   After OSS_E_NUMERIC the arena requires a fresh open. */
uint64_t oss_dense_memory(uint32_t profile, uint32_t cap);
int oss_dense_open(void *space, uint64_t bytes, uint32_t profile, uint32_t cap,
                   const OssBlob *parts, uint32_t count, float penalty);
int oss_dense_reset(void *space);
int oss_dense_eval(void *space, const uint32_t *ids, uint32_t count);
const float *oss_dense_logits(const void *space);
uint32_t oss_dense_position(const void *space);

/* Partition one contiguous interval. Mode 1 delegates feed-forward projections
   only. Mode 2 delegates complete layers and their keys and values. The rest
   stays on the host. A missing tensor must be represented by {NULL, 0}.
   Each direction carries 'elements' FP32 values (batch x width). The callback
   completes synchronously. A failed transfer invalidates the host session. */
enum { OSS_DENSE_FFN=1, OSS_DENSE_BLOCK=2 };
typedef int (*OssDenseCall)(uint32_t pos, uint32_t layer, uint32_t batch,
                            uint32_t elements, const float *in, float *out);
uint64_t oss_dense_slice_memory(uint32_t profile, uint32_t cap, uint32_t mode,
                                uint32_t first, uint32_t layers, uint32_t worker);
int oss_dense_slice_open(void *space, uint64_t bytes, uint32_t profile, uint32_t cap,
                         const OssBlob *parts, uint32_t count, float penalty,
                         uint32_t mode, uint32_t first, uint32_t layers, uint32_t worker);
/* The original entry points use four positions. For a wider prompt transfer
   use the same limit (4, 8 or 16) for memory, open and both peers. The last
   chunk may be shorter. Autoregressive steps still use a single position. */
uint64_t oss_dense_slice_memory_batched(uint32_t profile, uint32_t cap, uint32_t mode,
                                        uint32_t first, uint32_t layers, uint32_t worker,
                                        uint32_t prompt_batch);
int oss_dense_slice_open_batched(void *space, uint64_t bytes, uint32_t profile, uint32_t cap,
                                 const OssBlob *parts, uint32_t count, float penalty,
                                 uint32_t mode, uint32_t first, uint32_t layers,
                                 uint32_t worker, uint32_t prompt_batch);
int oss_dense_slice_eval(void *space, const uint32_t *ids, uint32_t count, OssDenseCall call);
int oss_dense_slice_run(void *space, uint32_t pos, uint32_t layer, uint32_t batch,
                        uint32_t elements, const float *in, float *out);

#endif
#endif
