import psutil,os,signal,subprocess,time,sys
p=psutil.Process(int(sys.argv[1]))
paused=False
while p.is_running():
 cpu=psutil.cpu_percent(3)
 try:
  ids={c.pid for c in p.children(recursive=True)}
 except psutil.NoSuchProcess:
  break
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
 mem=sum(int(m) for i,m in (r.split(',') for r in apps.splitlines()) if int(i) in ids)
 size=int(subprocess.check_output(['du','-sb',sys.argv[2]]).split()[0])
 if mem>19000 or size>28_500_000_000:
  print('resource limit',mem,size,flush=True)
  os.killpg(p.pid,signal.SIGTERM)
  os.killpg(p.pid,signal.SIGCONT)
  break
 if cpu>=29 and not paused:
  os.killpg(p.pid,signal.SIGSTOP)
  paused=True
 elif paused and cpu<24:
  os.killpg(p.pid,signal.SIGCONT)
  paused=False
 print(time.strftime('%T'),cpu,mem,size,paused,flush=True)
