#!/usr/bin/env python3
"""Baseline: double-stop single-source check + slide stability check.
Independent test set, original algorithm as control."""
import math, numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from violin_report import pitch, note, A4_REF
SR=22050
def freq(m,c=0): return A4_REF*2**((m-69)/12)*2**(c/1200)
def synth(f,dur=1.0,amp=0.5):
    t=np.arange(int(SR*dur))/SR
    x=sum((1/k)*np.sin(2*np.pi*f*k*t) for k in range(1,8)); x/=np.max(np.abs(x))
    env=np.minimum(1,np.minimum(t/0.05,(dur-t)/0.05))
    return x*amp*env
def slide(m1,m2,dur=1.0):
    t=np.arange(int(SR*dur))/SR
    cents=np.linspace(0,(m2-m1)*100,len(t))
    f=freq(m1)*2**(cents/1200)
    phase=2*np.pi*np.cumsum(f)/SR
    x=np.sin(phase)+0.5*np.sin(2*phase)+0.33*np.sin(3*phase); x/=np.max(np.abs(x))
    env=np.minimum(1,np.minimum(t/0.05,(dur-t)/0.05))
    return x*0.5*env
def frames(x):
    hop=int(SR*0.05); win=int(SR*0.09); out=[]
    for i in range(0,len(x)-win,hop):
        f,c=pitch(x[i:i+win],SR)
        if f and f>0: out.append((i/SR,f,c))
    return out
def single_source(x):
    """Spectral peak check: energy at non-harmonic peaks => not single source."""
    X=np.abs(np.fft.rfft(x*np.hanning(len(x)))); fr=np.fft.rfftfreq(len(x),1/SR)
    band=(fr>150)&(fr<4000); Xb,frb=X[band],fr[band]
    peaks=[]
    for i in range(2,len(Xb)-2):
        if Xb[i]==max(Xb[i-2:i+3]) and Xb[i]>0.08*Xb.max(): peaks.append((frb[i],Xb[i]))
    if not peaks: return None,peaks
    f0=peaks[0][0]
    # find strongest peak not harmonic of f0 (within 2%)
    nonharm=[p for p in peaks if min(abs(p[0]/(f0*k)-1) for k in range(1,9))>0.02]
    ratio=max([p[1] for p in nonharm],default=0)/Xb.max()
    return ratio,peaks
def stability(x):
    """Cents trajectory: std, range, monotonic drift."""
    fs=[f for _,f,c in frames(x) if c>0.85]
    if len(fs)<3: return None
    cents=np.array([1200*math.log2(f/A4_REF) for f in fs])
    return dict(std=round(float(cents.std()),1),range=round(float(cents.max()-cents.min()),1),
                drift=round(float(np.median(cents[-3:])-np.median(cents[:3])),1),n=len(fs))

print("== 双音: 单一音源判断 (非谐波峰能量比, 阈值0.25判非单一) ==")
cases=[("单音A4",synth(freq(69)),True),("单音G3",synth(freq(55)),True),
 ("双音A4+E5(五度)",synth(freq(69))+synth(freq(76)),False),
 ("双音D4+A4(五度)",synth(freq(62))+synth(freq(69)),False),
 ("双音A4+C#5(三度)",synth(freq(69))+synth(freq(73)),False),
 ("双音A4+A5(八度)",synth(freq(69))+synth(freq(81)),False),
 ("双音G3+D4(空弦五度)",synth(freq(55))+synth(freq(62)),False)]
ok=0
for label,x,is_single in cases:
    ratio,_=single_source(x); judged_single=ratio<0.25
    good=judged_single==is_single; ok+=good
    print(f"- {label}: 非谐波比={ratio:.2f} 判{'单一' if judged_single else '非单一'} 真值{'单一' if is_single else '双音'} {'✓' if good else '✗'}")
print(f"单一音源判断正确 {ok}/{len(cases)}")

print("\n== 滑音: 音高稳定性 (漂移>100音分判过渡段) ==")
cases=[("稳定A4 1s",synth(freq(69)),False),("稳定A4 0.3s",synth(freq(69),0.3),False),
 ("揉弦±50",None,False),
 ("滑音A4→B4 1s",slide(69,71),True),("滑音A4→E5 1s",slide(69,76),True),
 ("滑音E5→A4 1s",slide(76,69),True),("滑音A4→A#4 0.5s",slide(69,70,0.5),True),
 ("滑音A4→B4 0.3s",slide(69,71,0.3),True)]
# vibrato case
t=np.arange(SR)/SR; dev=50*np.sin(2*np.pi*5*t)
phase=2*np.pi*freq(69)*np.cumsum(2**(dev/1200))/SR
vib=np.sin(phase)+0.5*np.sin(2*phase); vib=vib/np.max(np.abs(vib))*0.5
cases[2]=("揉弦±50",vib,False)
ok=0
for label,x,is_slide in cases:
    s=stability(x); judged=abs(s['drift'])>100 if s else None
    good=judged==is_slide; ok+=good
    print(f"- {label}: std={s['std']} range={s['range']} drift={s['drift']} 判{'滑音过渡' if judged else '稳定'} 真值{'滑音' if is_slide else '稳定'} {'✓' if good else '✗'}")
print(f"滑音稳定性判断正确 {ok}/{len(cases)}")
