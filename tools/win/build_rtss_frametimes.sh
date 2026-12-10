#!/bin/bash
# Builds tools/win/rtss_frametimes.cpp into build-win/ with MSYS2's clang,
# against the header RivaTuner Statistics Server's installer puts in its SDK
# (RTSS_SDK: its Include folder, by default the standard install's).
set -eu
cd "$(dirname "$0")/../.."
sdk=${RTSS_SDK:-"/c/Program Files (x86)/RivaTuner Statistics Server/SDK/Include"}
[ -f "$sdk/RTSSSharedMemory.h" ] || { echo "no RTSSSharedMemory.h in $sdk (RTSS_SDK)"; exit 1; }
mkdir -p build-win
clang++ -O2 -std=c++20 -Wno-multichar -I"$sdk" tools/win/rtss_frametimes.cpp -o build-win/rtss_frametimes.exe -lwinmm -static
echo "build-win/rtss_frametimes.exe"
