"""Génération déterministe des fréquences YaRN avant compilation, sans libm cible."""

from math import tau, log
from pathlib import Path


def emit():
    out = ["/* Fréquences de rotation par paire et facteur de concentration. */"]
    out.append(f"static const double focus = {(1 + 0.1 * log(32)).hex()};")
    for half in [8, 32]:
        low = half * log(4096 / (32 * tau)) / log(150000)
        high = half * log(4096 / tau) / log(150000)
        out.append(f"static const double omega{2 * half}[] = {{")
        for i in range(half):
            ramp = max(0.0, min(1.0, (i - low) / (high - low)))
            freq = (1 - ramp + ramp / 32) * 150000 ** (-i / half)
            out.append(f"    {freq.hex()},")
        out.append("};")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("frequencies.h").write_text(emit(), encoding="utf-8", newline="\n")
