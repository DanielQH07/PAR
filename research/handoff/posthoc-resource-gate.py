import os
from pathlib import Path
import signal
import subprocess
import time

def cpu_counters():
    with open('/proc/stat') as stat:
        counters = list(map(int, stat.readline().split()[1:9]))
    return sum(counters), counters[3] + counters[4]

configs = sorted({path.name.split('_')[1] for path in Path('runs/lodo').glob('G1_*')})
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
command = ['taskset', '-c', str(min(os.sched_getaffinity(0))), '.venv/bin/python',
           'analysis/threshold_audit.py', '--seeds', '605', '606', '607',
           '--configs', *configs, '--out', 'analysis/posthoc_all.csv']
before = cpu_counters()
worker = None
stable = 0
while True:
    time.sleep(5)
    after = cpu_counters()
    total, idle = (end - start for start, end in zip(before, after))
    before = after
    load = 100 * (1 - idle / total)
    if worker is not None and worker.poll() is not None:
        raise SystemExit(worker.returncode)
    if worker is not None and load >= 30:
        os.killpg(worker.pid, signal.SIGSTOP)
        print(f'Paused audit: host CPU {load:.1f}%', flush=True)
    if load < 23:
        stable += 1
        if stable == 3:
            if worker is None:
                print(f'Starting audit: host CPU {load:.1f}%', flush=True)
                worker = subprocess.Popen(command, env=env, start_new_session=True)
            else:
                os.killpg(worker.pid, signal.SIGCONT)
    else:
        if worker is None and stable == 0:
            print(f'Waiting: host CPU {load:.1f}%', flush=True)
        stable = 0
