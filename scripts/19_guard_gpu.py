#!/usr/bin/env python3
"""Run one training or generation command with fail-closed NVIDIA thermal guard.

Requires nvidia-smi. Interrupts child process group on thermal alarm; does
NOT guarantee saving unsaved steps (trainer persists checkpoints periodically).
"""
from __future__ import annotations
import argparse
import os
import signal
import subprocess
import sys
import time


def temperature(gpu):
    result=subprocess.run(['nvidia-smi','-i',str(gpu),
       '--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],
       capture_output=True,text=True,check=True,timeout=12)
    return int(result.stdout.strip().splitlines()[0].strip())


def run(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--max-temp',type=int,default=80)
    p.add_argument('--interval',type=int,default=20)
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args(argv)
    if a.gpu<0 or not 40<=a.max_temp<=90 or not 2<=a.interval<=300:
        p.error('Invalid gpu/max-temp/interval')
    command=a.command[1:] if a.command and a.command[0]=='--' else a.command
    if not command:p.error('Missing command after --')
    start=temperature(a.gpu)
    if start>=a.max_temp:
        print(f'THERMAL_GUARD: cannot start: GPU {a.gpu} at {start}C >= {a.max_temp}C',flush=True)
        return 75
    print(f'THERMAL_GUARD: gpu={a.gpu} initial={start}C limit={a.max_temp}C',flush=True)
    proc=subprocess.Popen(command,start_new_session=True)
    interrupted=False
    def interrupt(sig, frame):
        nonlocal interrupted
        interrupted=True
        if proc.poll() is None:os.killpg(proc.pid,signal.SIGINT)
    old_int=signal.signal(signal.SIGINT,interrupt)
    old_term=signal.signal(signal.SIGTERM,interrupt)
    try:
        while proc.poll() is None:
            time.sleep(a.interval)
            if proc.poll() is not None:break
            try:
                temp=temperature(a.gpu)
            except (subprocess.SubprocessError,OSError,ValueError,IndexError) as e:
                print(f'THERMAL_GUARD: sensor unavailable: {e}; stopping job',flush=True)
                interrupted=True
                break
            if temp>=a.max_temp:
                print(f'THERMAL_GUARD: {temp}C >= {a.max_temp}C; interrupting child',flush=True)
                interrupted=True
                break
        if interrupted and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
        return 75 if interrupted else proc.returncode
    finally:
        signal.signal(signal.SIGINT,old_int)
        signal.signal(signal.SIGTERM,old_term)

if __name__=='__main__':raise SystemExit(run())
