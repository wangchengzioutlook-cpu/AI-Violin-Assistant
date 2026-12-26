import wave, numpy as np, json, math
w=wave.open('workspace/goals/ai-violin-assistant/hidden_files/2026-12-24-明天会更好.wav')
sr=w.getframerate(); n=w.getnframes(); x=np.frombuffer(w.readframes(n),dtype=np.int16).astype(float)/32768
print('sr',sr,'dur',n/sr,'rms',float(np.sqrt((x**2).mean())),'peak',float(abs(x).max()))
# per-second RMS
for s in range(int(n/sr)):
    seg=x[s*sr:(s+1)*sr]; print(s, round(float(np.sqrt((seg**2).mean())),4))
def pitch(frame):
    frame=frame-frame.mean()
    if np.sqrt((frame**2).mean())<0.01: return None,0
    corr=np.correlate(frame,frame,'full')[len(frame)-1:]
    if corr[0]<=0: return None,0
    corr=corr/corr[0]
    lo,hi=int(sr/1200),int(sr/150)
    seg=corr[lo:hi]; k=int(np.argmax(seg))+lo; conf=float(corr[k])
    # parabolic interp
    if 0<k<len(corr)-1:
        a,b,c=corr[k-1],corr[k],corr[k+1]; d=0.5*(a-c)/(a-2*b+c) if a-2*b+c!=0 else 0
    else: d=0
    return sr/(k+d),conf
hop=int(sr*0.05); win=int(sr*0.09); rows=[]
for i in range(0,len(x)-win,hop):
    f,c=pitch(x[i:i+win]); rows.append((round(i/sr,2),round(f,1) if f else None,round(c,3)))
json.dump(rows,open('workspace/goals/ai-violin-assistant/hidden_files/pitch.json','w'))
names=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
def note(f):
    m=69+12*math.log2(f/440); r=round(m); return f"{names[r%12]}{r//12-1}",round((m-r)*100)
# segment stable notes: group consecutive frames same rounded midi, conf>0.85
segs=[]; cur=None
for t,f,c in rows:
    if f and c>0.85:
        m=round(69+12*math.log2(f/440))
        if cur and cur['m']==m and t-cur['end']<0.16:
            cur['end']=t; cur['fs'].append(f); cur['cs'].append(c)
        else:
            if cur: segs.append(cur)
            cur={'m':m,'start':t,'end':t,'fs':[f],'cs':[c]}
    else:
        if cur and t-cur['end']>0.16: segs.append(cur); cur=None
if cur: segs.append(cur)
for s in segs:
    if s['end']-s['start']>=0.15:
        f=float(np.median(s['fs'])); nm,cents=note(f)
        print(f"{s['start']:.2f}-{s['end']+0.05:.2f}s {nm} {f:.1f}Hz cents{cents:+d} conf{np.mean(s['cs']):.2f} dur{s['end']-s['start']+0.05:.2f}")
