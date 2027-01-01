/* Programme utilisateur Linux AArch64. Un processus, sortie standard uniquement.
 * L'ABI Linux place le numéro de l'appel dans x8 et le résultat dans x0.
 * Aucune initialisation de périphérique et aucune écriture de fichier. */
.section .rodata
ok: .ascii "Ecrin MINI | Linux ARM64 | NEON | 14/14 OK\n"
.equ n_ok, . - ok
bad: .ascii "Ecrin MINI | Linux ARM64 | NEON | ECHEC\n"
.equ n_bad, . - bad
.text
.global _start
.type _start, %function
_start:
    bl witness_check
    cmp w0, #1
    b.ne .Lfail
    bl witness_count
    cmp w0, #14
    b.ne .Lfail
    mov x19, #0
    adr x1, ok
    mov x2, #n_ok
    b .Lwrite
.Lfail:
    mov x19, #1
    adr x1, bad
    mov x2, #n_bad
.Lwrite:
    mov x0, #1
    mov x8, #64
    svc #0
    cmn x0, #4
    b.eq .Lwrite
    cmp x0, #0
    b.le .Lio
    add x1, x1, x0
    subs x2, x2, x0
    b.ne .Lwrite
    mov x0, x19
    b .Lexit
.Lio:
    mov x0, #2
.Lexit:
    mov x8, #93
    svc #0
    brk #0
.size _start, . - _start
.section .note.GNU-stack,"",%progbits
