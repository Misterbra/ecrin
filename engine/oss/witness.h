#ifndef ECRIN_WITNESS_H
#define ECRIN_WITNESS_H
int witness_open(void);
int witness_next(unsigned id);
unsigned witness_count(void);
int witness_check(void);
#endif
