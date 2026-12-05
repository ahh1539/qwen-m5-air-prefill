#!/bin/sh
set -eu
export LC_ALL=C
system_profiler SPHardwareDataType SPDisplaysDataType | awk '/^[[:space:]]*(Model Name|Model Identifier|Chip|Memory|Chipset Model|Total Number of Cores|Metal Support):/ {print}'
sw_vers
sysctl hw.model hw.memsize
uname -m
