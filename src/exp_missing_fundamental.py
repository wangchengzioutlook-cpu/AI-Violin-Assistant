#!/usr/bin/env python3
"""Experiment A: missing-fundamental check. Autocorr candidate + FFT evidence.
Reject when candidate f0 energy is tiny vs harmonics. Original algorithm control."""
import math, numpy as np, sys
sys.path.insert(0,'/home/hatch/workspace/goals/ai-violin-assistant/hidden_files')
from violin_report import pitch, note, A4_REF
SR=22050
def freq(m,c=0): return A4_REF*2**((m-69)/12)*2**(c/1200)
def synth(f,dur=1.0,amp=0.5,harm_decay=1.0):
    t=np.arange(int(SR*dur))/SR
    x=sum(((1/k)**harm_decay)*np.sin(2*np.pi*f*k*t) for k in range(1,8)); x/=np.max(np.abs(x))
    env=np.minimum(1,np.minimum(t/0.05,(dur-t)/0.05))
    return x*amp*env
def judge_orig(x):
    hop=int(SR*0.05); win=int(SR*0.09); fs=[];cs=[]
    for i in range(0,len(x)-win,hop):
        f,c=pitch(x[i:i+win],SR)
        if f and f>0 and c>0.85: fs.append(f);cs.append(c)
    if len(fs)<3: return None
    f=float(np.median(fs)); nm,cents,midi=note(f)
    return dict(note=nm,cents=cents,midi=midi,conf=round(float(np.mean(cs)),3),freq=f)
def f0_energy_ratio(x,f0):
    X=np.abs(np.fft.rfft(x*np.hanning(len(x)))); fr=np.fft.rfftfreq(len(x),1/SR)
    def peak(f):
        m=(fr>f*0.97)&(fr<f*1.03); return X[m].max() if m.any() else 0
    e0=peak(f0); harms=[peak(f0*k) for k in range(2,7)]
    return e0/(max(harms)+1e-9), e0, harms
def judge_new(x,thr=0.15):
    r=judge_orig(x)
    if r is None: return None,'无法判断'
    ratio,_,_=f0_energy_ratio(x,r['freq'])
    r['f0_ratio']=round(float(ratio),3)
    if ratio<thr: return r,'疑似缺基频/多音，待复核'
    return r,'正常'

cases=[("单音A4",synth(freq(69)),69),("单音G3",synth(freq(55)),55),
 ("单音E5",synth(freq(76)),76),("单音A4弱基频(衰减0.3)",synth(freq(69),harm_decay=0.3),69),
 ("双音A4+E5",synth(freq(69))+synth(freq(76)),None),
 ("双音D4+A4",synth(freq(62))+synth(freq(69)),None),
 ("双音G3+D4",synth(freq(55))+synth(freq(62)),None),
 ("双音A4+C#5",synth(freq(69))+synth(freq(73)),None),
 ("双音A4+A5八度",synth(freq(69))+synth(freq(81)),None)]
print("实验A 缺基频检测 (阈值 f0/最强谐波 < 0.15 拒绝)")
for label,x,expect in cases:
    ro=judge_orig(x); rn,verdict=judge_new(x)
    print(f"- {label}: 原算法 {ro['note']+' conf='+str(ro['conf']) if ro else '无法判断'} | f0比={rn['f0_ratio'] if rn else '-'} | 新判定 {verdict}")
