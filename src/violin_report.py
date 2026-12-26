#!/usr/bin/env python3
"""Reusable violin intonation analysis. Usage: violin_report.py <audio.wav> [piece_name]
Outputs markdown report to stdout. Pitch only, tolerance +-25 cents."""
import wave, sys, math, json
import numpy as np

NAMES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
TOL=30
A4_REF=442.0  # configurable tuning reference
OPEN={n:A4_REF*2**((m-69)/12) for n,m in [('G3',55),('D4',62),('A4',69),('E5',76)]}

def load(path):
    w=wave.open(path); sr=w.getframerate(); n=w.getnframes(); ch=w.getnchannels(); sw=w.getsampwidth()
    raw=w.readframes(n)
    dt={1:np.uint8,2:np.int16,4:np.int32}[sw]
    x=np.frombuffer(raw,dtype=dt).astype(float)
    if sw==1: x=(x-128)/128
    else: x=x/(2**(8*sw-1))
    if ch>1: x=x.reshape(-1,ch).mean(axis=1)
    return sr,x

def pitch(frame,sr):
    frame=frame-frame.mean()
    if np.sqrt((frame**2).mean())<0.01: return None,0
    corr=np.correlate(frame,frame,'full')[len(frame)-1:]
    if corr[0]<=0: return None,0
    corr=corr/corr[0]
    lo,hi=int(sr/1200),int(sr/150)
    seg=corr[lo:hi]; k=int(np.argmax(seg))+lo; conf=float(corr[k])
    if 0<k<len(corr)-1:
        a,b,c=corr[k-1],corr[k],corr[k+1]; d=0.5*(a-c)/(a-2*b+c) if a-2*b+c!=0 else 0
    else: d=0
    return sr/(k+d),conf

def note(f):
    m=69+12*math.log2(f/A4_REF); r=round(m)
    return f"{NAMES[r%12]}{r//12-1}",round((m-r)*100),r

def analyze(path):
    sr,x=load(path)
    hop=int(sr*0.05); win=int(sr*0.09); rows=[]
    for i in range(0,len(x)-win,hop):
        f,c=pitch(x[i:i+win],sr); rows.append((round(i/sr,2),f,c))
    segs=[]; cur=None
    for t,f,c in rows:
        if f and c>0.85:
            m=round(69+12*math.log2(f/A4_REF))
            if cur and cur['m']==m and t-cur['end']<0.16:
                cur['end']=t; cur['fs'].append(f); cur['cs'].append(c)
            else:
                if cur: segs.append(cur)
                cur={'m':m,'start':t,'end':t,'fs':[f],'cs':[c]}
        else:
            if cur and t-cur['end']>0.16: segs.append(cur); cur=None
    if cur: segs.append(cur)
    out=[]
    for s in segs:
        dur=s['end']-s['start']+0.05
        if dur>=0.15:
            f=float(np.median(s['fs'])); nm,cents,_=note(f)
            out.append(dict(start=s['start'],end=round(s['end']+0.05,2),note=nm,freq=round(f,1),
                            cents=cents,conf=round(float(np.mean(s['cs'])),2),dur=round(dur,2)))
    return out, round(len(x)/sr,1)

def report(path,piece='未命名'):
    segs,dur=analyze(path)
    lines=[f"# 音准报告《{piece}》",f"录音时长 {dur} 秒，容差 ±{TOL} 音分，调音基准 A4={A4_REF:.0f}Hz，只判音高不评技巧。",""]
    # open strings: first 15s segments matching open notes, longest each
    calib={}
    for s in segs:
        if s['start']<15 and s['note'] in OPEN and s['dur']>=0.5:
            if s['note'] not in calib or s['dur']>calib[s['note']]['dur']: calib[s['note']]=s
    if calib:
        lines.append("## 空弦校准（先调琴，再谈手指）")
        for n in ['G3','D4','A4','E5']:
            if n in calib:
                s=calib[n]; lines.append(f"- {n} 弦：{s['cents']:+d} 音分（{s['freq']}Hz，置信度 {s['conf']}）")
        lines.append("")
    play=[s for s in segs if s['start']>=15] or segs
    long_notes=[s for s in play if s['dur']>=0.4]
    bad=[s for s in long_notes if abs(s['cents'])>TOL]
    ok=[s for s in long_notes if abs(s['cents'])<=TOL]
    lines.append("## 演奏段长音")
    lines.append(f"长音 {len(long_notes)} 个，容差内 {len(ok)} 个，超出 {len(bad)} 个。")
    if bad:
        lines.append("\n### 值得单独练")
        for s in sorted(bad,key=lambda s:-abs(s['cents'])):
            lines.append(f"- {s['start']:.1f}–{s['end']:.1f} 秒 {s['note']}：{s['cents']:+d} 音分（置信度 {s['conf']}）")
    lines.append("\n## 无法判断 / 待老师复核")
    lines.append("- 快速短音、换弓换把瞬间不逐个判定。")
    lines.append("- 未逐音对照乐谱，不能确认是否有拉错音符，请老师复核。")
    lines.append("- 揉弦、滑音、装饰音不判错。")
    return "\n".join(lines), segs

if __name__=='__main__':
    piece=sys.argv[2] if len(sys.argv)>2 else '未命名'
    md,_=report(sys.argv[1],piece)
    print(md)
