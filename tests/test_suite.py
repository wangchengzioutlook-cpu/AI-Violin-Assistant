#!/usr/bin/env python3
"""Violin intonation tester. Synthetic ground truth, 4 dimensions + 5 metrics.
Metrics: correct / wrong / missed / cannot-judge / false-confidence rates."""
import math, numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from violin_report import pitch, note

SR=22050
NAMES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
def freq(midi, cents=0): return 440*2**((midi-69)/12)*2**(cents/1200)
def name(midi): return f"{NAMES[midi%12]}{midi//12-1}"

def synth(f, dur=1.0, kind='violin', vibrato_cents=0, snr_db=None, noise='white', rng=None, amp=0.5):
    t=np.arange(int(SR*dur))/SR
    if kind=='sine': x=np.sin(2*np.pi*f*t)
    elif kind=='violin':  # harmonics, decaying
        x=sum((1/k)*np.sin(2*np.pi*f*k*t) for k in range(1,8)); x/=np.max(np.abs(x))
    elif kind=='strong2':  # 2nd harmonic stronger than fundamental (octave trap)
        x=0.3*np.sin(2*np.pi*f*t)+1.0*np.sin(2*np.pi*2*f*t)+0.4*np.sin(2*np.pi*3*f*t); x/=np.max(np.abs(x))
    if vibrato_cents:
        dev=vibrato_cents*np.sin(2*np.pi*5*t)
        phase=2*np.pi*f*np.cumsum(2**(dev/1200))/SR
        x=np.sin(phase)+0.5*np.sin(2*phase)+0.33*np.sin(3*phase); x/=np.max(np.abs(x))
    x=x*amp
    # envelope
    env=np.minimum(1,np.minimum(t/0.05,(dur-t)/0.05)); x=x*env
    if snr_db is not None:
        rng=rng or np.random.default_rng(0)
        if noise=='white': n=rng.standard_normal(len(x))
        elif noise=='pink':
            n=np.cumsum(rng.standard_normal(len(x))); n-=np.linspace(n[0],n[-1],len(n))
        elif noise=='hum': n=np.sin(2*np.pi*50*t)+0.5*np.sin(2*np.pi*100*t)
        elif noise=='speech':  # formant-ish bursts
            n=sum(np.sin(2*np.pi*ff*t)*(0.5+0.5*np.sin(2*np.pi*3*t)) for ff in (120,500,1500))
        n=n/np.sqrt(np.mean(n**2))*np.sqrt(np.mean(x**2))*10**(-snr_db/20)
        x=x+n
    return x

def judge(x):
    """Run frames like report; return median note/cents/conf or None."""
    hop=int(SR*0.05); win=int(SR*0.09); fs=[]; cs=[]
    for i in range(0,len(x)-win,hop):
        f,c=pitch(x[i:i+win],SR)
        if f and f>0 and c>0.85: fs.append(f); cs.append(c)
    if len(fs)<3: return None
    f=float(np.median(fs)); nm,cents,midi=note(f)
    return dict(note=nm,cents=cents,midi=midi,conf=round(float(np.mean(cs)),3),frames=len(fs))

def run(cases, label):
    stats=dict(total=len(cases),correct=0,wrong=0,missed=0,cannot=0,false_conf=0)
    rows=[]
    for c in cases:
        r=judge(c['x'])
        expect=c.get('expect')  # midi or None for reject cases
        if expect is None:  # should reject
            if r is None: verdict='correct_reject'; stats['correct']+=1
            else:
                verdict='false_accept'; stats['wrong']+=1
                if r['conf']>=0.90: stats['false_conf']+=1
        else:
            if r is None: verdict='missed/cannot'; stats['missed']+=1; stats['cannot']+=1
            elif r['midi']==expect and abs(r['cents']-c.get('cents',0))<=15:
                verdict='correct'; stats['correct']+=1
            else:
                verdict='wrong'; stats['wrong']+=1
                if r['conf']>=0.90: stats['false_conf']+=1
        rows.append((c['label'], name(expect) if expect else '应拒绝',
                     f"{r['note']} {r['cents']:+d}c conf={r['conf']}" if r else '无法判断', verdict))
    t=stats['total']
    print(f"\n## {label}（{t} 例）")
    for row in rows: print(f"- {row[0]} | 真值 {row[1]} | 程序 {row[2]} | {row[3]}")
    print(f"正确识别率 {stats['correct']/t:.1%} | 错误识别率 {stats['wrong']/t:.1%} | "
          f"漏检率 {stats['missed']/t:.1%} | 无法判断比例 {stats['cannot']/t:.1%} | "
          f"错误自信率 {stats['false_conf']/t:.1%}（错且置信度≥0.90）")
    return stats

rng=np.random.default_rng(42)
# 1 repeatability: same note, many takes w/ slight noise/amp variation
cases=[]
for midi in (55,62,69,76):  # G3 D4 A4 E5
    for i in range(10):
        cases.append(dict(label=f"{name(midi)} 第{i+1}次", expect=midi, cents=0,
            x=synth(freq(midi), snr_db=30, rng=np.random.default_rng(i), amp=0.3+0.05*i)))
s1=run(cases,'1. 重复性测试（空弦四音×10次）')

# cents repeatability spread
print("\n重复性音分读数散布（A4, 20次）:")
reads=[]
for i in range(20):
    r=judge(synth(freq(69), snr_db=25, rng=np.random.default_rng(100+i)))
    reads.append(r['cents'] if r else None)
print(reads)

# 2 boundary: cents sweep, vibrato, duration, pitch range, quiet
cases=[]
for cents in (-60,-50,-40,-30,-25,-15,0,15,25,30,40,50,60):
    cases.append(dict(label=f"A4 {cents:+d}音分", expect=69 if abs(cents)<50 else (68 if cents<0 else 70),
        cents=cents if abs(cents)<50 else cents-(100 if cents>0 else -100),
        x=synth(freq(69,cents))))
for vib in (10,25,50,80):
    cases.append(dict(label=f"A4 揉弦±{vib}音分", expect=69, cents=0, x=synth(freq(69),vibrato_cents=vib)))
for dur in (0.1,0.2,0.3,0.5):
    cases.append(dict(label=f"A4 时长{dur}s", expect=69, cents=0, x=synth(freq(69),dur=dur)))
for midi in (55,59,64,69,74,79,84,88):  # G3..E6
    cases.append(dict(label=f"音高{name(midi)}", expect=midi, cents=0, x=synth(freq(midi))))
for amp in (0.5,0.1,0.03,0.01):
    cases.append(dict(label=f"A4 音量{amp}", expect=69, cents=0, x=synth(freq(69),amp=amp)))
cases.append(dict(label="A4 二次谐波强于基频", expect=69, cents=0, x=synth(freq(69),kind='strong2')))
cases.append(dict(label="G3 二次谐波强于基频", expect=55, cents=0, x=synth(freq(55),kind='strong2')))
s2=run(cases,'2. 边界测试')

# 3 environment interference
cases=[]
for snr in (20,10,5,0,-5):
    cases.append(dict(label=f"A4+白噪声 SNR{snr}dB", expect=69, cents=0, x=synth(freq(69),snr_db=snr,rng=np.random.default_rng(1))))
for snr in (10,0):
    cases.append(dict(label=f"A4+粉噪声 SNR{snr}dB", expect=69, cents=0, x=synth(freq(69),snr_db=snr,noise='pink',rng=np.random.default_rng(2))))
    cases.append(dict(label=f"A4+50Hz嗡鸣 SNR{snr}dB", expect=69, cents=0, x=synth(freq(69),snr_db=snr,noise='hum')))
    cases.append(dict(label=f"A4+人声样干扰 SNR{snr}dB", expect=69, cents=0, x=synth(freq(69),snr_db=snr,noise='speech')))
# accompaniment: piano-ish chord under violin A4
t=np.arange(SR)/SR
acc=sum(0.3*np.sin(2*np.pi*freq(m)*t)*np.exp(-t*1.5) for m in (57,61,64))
cases.append(dict(label="A4+伴奏和弦(A大调)", expect=69, cents=0, x=synth(freq(69))+acc))
acc2=sum(0.3*np.sin(2*np.pi*freq(m)*t)*np.exp(-t*1.5) for m in (62,66,69))
cases.append(dict(label="D5+伴奏和弦(D大调,含A)", expect=74, cents=0, x=synth(freq(74))+acc2))
# double stop
cases.append(dict(label="双音 A4+E5", expect=69, cents=0, x=synth(freq(69))+synth(freq(76))))
s3=run(cases,'3. 环境干扰音测试')

# 4 error rejection: should say cannot judge
cases=[]
cases.append(dict(label="纯白噪声", expect=None, x=np.random.default_rng(3).standard_normal(SR)*0.3))
cases.append(dict(label="静音", expect=None, x=np.zeros(SR)))
cases.append(dict(label="50Hz嗡鸣 alone", expect=None, x=0.3*np.sin(2*np.pi*50*t)))
cases.append(dict(label="拍手样脉冲", expect=None, x=np.array([0.8 if i%4000<50 else 0 for i in range(SR)],dtype=float)))
cases.append(dict(label="扫频滑音 300→600Hz", expect=None,
    x=np.sin(2*np.pi*np.cumsum(np.linspace(300,600,SR))/SR)*0.5))
cases.append(dict(label="人声样 alone", expect=None,
    x=synth(0,snr_db=0,noise='speech') if False else sum(0.2*np.sin(2*np.pi*ff*t)*(0.5+0.5*np.sin(2*np.pi*3*t)) for ff in (120,500,1500))))
cases.append(dict(label="极低音 80Hz(低于小提琴)", expect=None, x=synth(80)))
cases.append(dict(label="极高音 2000Hz", expect=None, x=synth(2000)))
s4=run(cases,'4. 错误拒绝测试（应输出无法判断）')

tot={k:sum(s[k] for s in (s1,s2,s3,s4)) for k in s1}
t=tot['total']
print(f"\n## 总计（{t} 例）")
print(f"正确识别率 {tot['correct']/t:.1%} | 错误识别率 {tot['wrong']/t:.1%} | "
      f"漏检率 {tot['missed']/t:.1%} | 无法判断比例 {tot['cannot']/t:.1%} | "
      f"错误自信率 {tot['false_conf']/t:.1%}")
