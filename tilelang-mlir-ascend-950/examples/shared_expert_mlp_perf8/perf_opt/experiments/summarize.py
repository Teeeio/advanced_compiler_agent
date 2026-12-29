#!/usr/bin/env python3
import json, glob, os, sys
base = {'kimi-k2-t1':(1,7168,18432),'kimi-k2-t512':(512,7168,18432),'ds-v3-t32-bf16':(32,7168,2048),
        'ds-v3-t32-fp16':(32,7168,2048),'ds-v3-t4096':(4096,7168,2048),'glm45-t32':(32,5120,1536)}
def metrics(w,t):
    T,H,S=base[w]; fl=6*T*S*H+6*T*S; by=2*(2*T*H+3*S*H)
    return fl/(t*1e-6)/378e12*100, by/(t*1e-6)/1.6e12*100
tags = sys.argv[1:] or sorted(set(p.split('/')[1] for p in glob.glob('profiles/*/*/summary.json')))
for tag in tags:
    rows=[]
    for w in base:
        p=f'profiles/{tag}/{w}/summary.json'
        if not os.path.exists(p): continue
        d=json.load(open(p)); t=d.get('t_op_us')
        if t is None: continue
        mfu,mbu=metrics(w,t); rows.append((w,t,mfu,mbu))
    if not rows: continue
    print(f"== {tag}")
    for w,t,mfu,mbu in rows:
        print(f"   {w:16s} T_op={t:9.2f} us MFU={mfu:6.2f}% MBU={mbu:6.2f}%")
    comp=[r for r in rows if r[0] in ('kimi-k2-t512','ds-v3-t4096')]
    if comp:
        print("   compute-avg MFU = %.2f%%"%(sum(r[2] for r in comp)/len(comp)))
    print("   all-arith MFU = %.2f%%, MBU = %.2f%%"%(sum(r[2] for r in rows)/len(rows), sum(r[3] for r in rows)/len(rows)))
