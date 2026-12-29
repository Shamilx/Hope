#!/usr/bin/env bash
set -euo pipefail
gcc --version
make clean
make all CFLAGS="-std=c11 -O3 -fopenmp -Wall -Wextra -Wshadow -Werror -Iinclude"
./bin/gate1_rtrl
./bin/gate2_pkm
./bin/gate4_semantic
./bin/gate_v06a
echo "=== HOPE CI VERIFICATION: ALL PASS ==="
