"""pod_files.py 'cmd' | pod_files.py put LOCAL... REMOTE_DIR | pod_files.py get REMOTE LOCAL_DIR"""
import sys,subprocess; sys.path.insert(0,'control/ape_movement/shared'); import pod
p=pod.pod(); C=['scp','-q','-r','-i',str(pod.KEY),'-P',str(p['port']),'-o',f'UserKnownHostsFile={pod.STATE.parent}/known_hosts']; H=f"root@{p['ip']}:"
a=sys.argv[1:]
if a[0]=='put': subprocess.run([*C,*a[1:-1],H+a[-1]],check=True)
elif a[0]=='get': subprocess.run([*C,H+a[1],a[2]],check=True)
elif a[0]=='bg':
    try: pod.ssh(f"cd /root; setsid nohup bash -c '{a[1]}' > {a[2]} 2>&1 < /dev/null &",stdin=subprocess.DEVNULL,timeout=15)
    except subprocess.TimeoutExpired: pass
else: sys.exit(pod.ssh(a[0]).returncode)
