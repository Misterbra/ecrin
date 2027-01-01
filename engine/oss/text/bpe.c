#include "bpe.h"

typedef struct {
    const uint8_t *data;
    const uint32_t *offset;
    uint32_t count, mask, longest;
    uint32_t slot[];
} Table;

uint32_t bpe_memory(uint32_t count) {
    if (count < 256 || count > 199998) return 0;
    uint32_t n = 512;
    while (n < 2 * count) n *= 2;
    return sizeof(Table) + n * sizeof(uint32_t);
}

/* Recherche ouverte avec au moins la moitié des cases libres. */
static uint32_t locate(const Table *t, const uint8_t *p, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
    for (h &= t->mask; t->slot[h] != UINT32_MAX; h = (h + 1) & t->mask) {
        uint32_t id = t->slot[h], start = t->offset[id];
        if (t->offset[id + 1] - start != n) continue;
        uint32_t i = 0;
        while (i < n && t->data[start + i] == p[i]) ++i;
        if (i == n) break;
    }
    return h;
}

static uint32_t rank_of(const Table *t, const uint8_t *p, uint32_t n) {
    return n > t->longest ? UINT32_MAX : t->slot[locate(t, p, n)];
}

int bpe_open(void *index, uint32_t bytes, const uint8_t *data, uint32_t size,
             const uint32_t *offset, uint32_t count) {
    Table *t = index;
    uint32_t need = bpe_memory(count);
    if (!need || bytes < need || !index || ((uintptr_t)index & 7) ||
        !data || !offset || ((uintptr_t)offset & 3) || offset[0] || offset[count] != size)
        return -1;
    t->data = data;
    t->offset = offset;
    t->count = 0;
    t->longest = 0;
    t->mask = (need - sizeof(Table)) / sizeof(uint32_t) - 1;
    for (uint32_t i = 0; i <= t->mask; ++i) t->slot[i] = UINT32_MAX;
    uint32_t singles = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (offset[i] >= offset[i + 1] || offset[i + 1] > size) return -1;
        uint32_t n = offset[i + 1] - offset[i];
        uint32_t pos = locate(t, data + offset[i], n);
        if (t->slot[pos] != UINT32_MAX) return -1;
        t->slot[pos] = i;
        if (n == 1) ++singles;
        if (n > t->longest) t->longest = n;
    }
    if (singles != 256) return -1;
    t->count = count;
    return 0;
}

/* Les positions encore actives forment une liste doublement chaînée.
   Chaque feuille de l'arbre contient (rang de la paire, position gauche).
   Un minimum entier tranche donc les égalités par la position la plus basse. */
typedef struct { uint32_t prev, next; } Link;

uint32_t bpe_scratch(uint32_t length) {
    return length <= 2097152 ? length * (sizeof(Link) + 2 * sizeof(uint64_t)) : 0;
}

static uint64_t pair(const Table *t, const uint8_t *data, uint32_t n, Link *list, uint32_t i) {
    uint32_t j = list[i].next;
    if (j == n) return UINT64_MAX;
    uint32_t rank = rank_of(t, data + i, list[j].next - i);
    return rank == UINT32_MAX ? UINT64_MAX : ((uint64_t)rank << 32) | i;
}

static uint64_t minimum(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

static void replace(uint64_t *tree, uint32_t pos, uint64_t value) {
    tree[pos] = value;
    while ((pos /= 2) != 0)
        tree[pos] = minimum(tree[pos * 2], tree[pos * 2 + 1]);
}

int bpe_piece(const void *index, const uint8_t *data, uint32_t length,
              void *scratch, uint32_t bytes, uint32_t *out, uint32_t capacity) {
    const Table *t = index;
    uint32_t need = bpe_scratch(length);
    if (!t || ((uintptr_t)t & 7) || !t->count || !data || !need ||
        !scratch || ((uintptr_t)scratch & 7) || bytes < need || !out ||
        ((uintptr_t)out & 3) || !capacity) return -1;
    uint32_t whole = rank_of(t, data, length);
    if (whole != UINT32_MAX) {
        out[0] = whole;
        return 1;
    }
    Link *list = scratch;
    uint64_t *tree = (uint64_t *)(list + length);
    for (uint32_t i = 0; i < length; ++i) {
        list[i].prev = i - 1;
        list[i].next = i + 1;
    }
    for (uint32_t i = 0; i < length; ++i)
        tree[length + i] = pair(t, data, length, list, i);
    for (uint32_t i = length - 1; i; --i)
        tree[i] = minimum(tree[i * 2], tree[i * 2 + 1]);

    uint32_t count = length;
    while (tree[1] != UINT64_MAX) {
        uint32_t i = (uint32_t)tree[1], j = list[i].next;
        uint32_t prev = list[i].prev, next = list[j].next;
        list[i].next = next;
        if (next < length) list[next].prev = i;
        replace(tree, length + j, UINT64_MAX);
        replace(tree, length + i, pair(t, data, length, list, i));
        if (i) replace(tree, length + prev, pair(t, data, length, list, prev));
        --count;
    }
    if (capacity < count) return -2;
    for (uint32_t i = 0; i < length; i = list[i].next)
        *out++ = rank_of(t, data + i, list[i].next - i);
    return (int)count;
}

int bpe_decode(const void *index, const uint32_t *ids, uint32_t count,
               uint8_t *out, uint32_t capacity) {
    const Table *t = index;
    if (!t || ((uintptr_t)t & 7) || !t->count || (count && !ids) ||
        ((uintptr_t)ids & 3) || (!out && capacity)) return -1;
    uint32_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t id = ids[i];
        if (id >= t->count) return -1;
        uint32_t n = t->offset[id + 1] - t->offset[id];
        if (n > INT32_MAX - total) return -2;
        total += n;
    }
    if (!out) return (int)total;
    if (total > capacity) return -2;
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t j = t->offset[ids[i]]; j < t->offset[ids[i] + 1]; ++j)
            *out++ = t->data[j];
    return (int)total;
}
