#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl NUMBA_DISABLE_JIT=1
export PYTHONPATH="$PWD"
sim="${UR5E_SIM_PYTHON:-$HOME/miniconda3/envs/liespline-dp-cu128/bin/python}"
# The local Conda Tk build lacks Xft. Use the desktop Tk for CJK fonts in this process only.
loader=()
lib=/usr/lib/x86_64-linux-gnu
if [[ -z ${UR5E_SIM_PYTHON:-} && -x /lib64/ld-linux-x86-64.so.2 && -f $lib/libtk8.6.so && -f $lib/libtcl8.6.so ]]; then
    loader=(/lib64/ld-linux-x86-64.so.2 --preload "$lib/libtcl8.6.so:$lib/libtk8.6.so")
fi
exec "${loader[@]}" "$sim" -m examples.real_robot.ur5e_replay.viewer "$@"
