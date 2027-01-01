#ifndef ECRIN_BPE_H
#define ECRIN_BPE_H
#include <stdint.h>

/* Tous les tampons sont distincts et les zones de travail alignées sur 8.
   Taille en octets, zéro en cas de dimension invalide. */
uint32_t bpe_memory(uint32_t count);
uint32_t bpe_scratch(uint32_t length);

/* Les octets et les count+1 offsets sont empruntés, immuables pendant toute
   l'utilisation de l'index. Le rang i désigne data[offset[i]:offset[i+1]].
   Zéro si succès. Après échec, ne pas utiliser l'index. */
int bpe_open(void *index, uint32_t bytes, const uint8_t *data, uint32_t size,
             const uint32_t *offset, uint32_t count);

/* Un morceau non vide, déjà séparé par le pré-découpage o200k.
   Résultat = nombre d'identifiants ou code négatif, sortie à ignorer. */
int bpe_piece(const void *index, const uint8_t *data, uint32_t length,
              void *scratch, uint32_t bytes, uint32_t *out, uint32_t capacity);

/* Résultat = nombre d'octets ou code négatif. (NULL, 0) mesure la sortie.
   Pas de caractère nul ajouté, pas de sortie partielle en cas d'erreur. */
int bpe_decode(const void *index, const uint32_t *ids, uint32_t count,
               uint8_t *out, uint32_t capacity);
#endif
