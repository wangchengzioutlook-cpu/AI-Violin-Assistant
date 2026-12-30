"""逆向验证 v2：音准识别 -> 双轨重构 -> 独立复测对照。

原则见 docs/逆向验证原则.md。v2 按 Gemini+GPT 评审（2026-12-29/30）修改：
- 双轨：A轨按「识别音名+音分偏差」重构原演奏理论音高，B轨标准音高；
  再用独立音高检测（FFT峰值，不同于正向自相关）复测两轨，音分差与报告对照。
- 输入强制 ref_hz（440/442 防混用）；偏差口径统一 >=30 音分。
- 修复包络淡出失效；输入校验（负时间/end<=start/空/异常音分）。
输入 JSON：{"ref_hz":442,"segments":[{"start":0,"end":0.6,"note":"B4","cents":-35}]}
用法：python reverse_verify.py segments.json [--wav-prefix out]
输出 out_A_original.wav（原演奏理论音高）与 out_B_corrected.wav（纠正版）。
说明：A轨源于报告参数，非原始录音；原始录音独立复测为第三方对照，另行进行。
"""
import argparse, json, math, wave
import numpy as np

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FLAT = {'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#'}

def note_freq(note, ref):
    name = note.rstrip('0123456789'); octave = int(note[len(name):])
    name = FLAT.get(name, name)
    if name not in NAMES: raise ValueError(f'无法解析音名: {note}')
    midi = NAMES.index(name) + (octave + 1) * 12
    return ref * 2 ** ((midi - 69) / 12)

def validate(data):
    if 'ref_hz' not in data: raise ValueError('缺 ref_hz：必须注明基准（440 或 442），防口径混用')
    segs = data['segments']
    if not segs: raise ValueError('空输入')
    for i, s in enumerate(segs):
        if s['start'] < 0 or s['end'] <= s['start']:
            raise ValueError(f'第{i+1}段 时间非法: {s["start"]}..{s["end"]}')
        if abs(s.get('cents', 0)) > 100:
            raise ValueError(f'第{i+1}段 音分异常: {s["cents"]}（超过半音应标无法确认）')
        note_freq(s['note'], data['ref_hz'])
    return data['ref_hz'], segs

def synthesize(segments, path, ref, use_cents, sr=44100):
    dur = max(s['end'] for s in segments) + 0.3
    x = np.zeros(int(dur * sr))
    for s in segments:
        f = note_freq(s['note'], ref) * (2 ** (s.get('cents', 0) / 1200) if use_cents else 1)
        i0, i1 = int(s['start'] * sr), int(s['end'] * sr)
        t = np.arange(i1 - i0) / sr
        env = np.minimum(1.0, np.minimum(t / 0.03, np.maximum(0.0, (t[-1] - t) / 0.05))) if len(t) else t
        x[i0:i1] += (np.sin(2*math.pi*f*t) + 0.4*np.sin(4*math.pi*f*t)
                     + 0.15*np.sin(6*math.pi*f*t)) * env * 0.3
    peak = np.max(np.abs(x)) or 1
    if peak > 0.95: x *= 0.95 / peak
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return x, sr

def measure_cents(x, sr, seg, ref):
    """独立复测：FFT 峰值（与正向自相关不同原理），测相对标准音的音分。"""
    i0, i1 = int((seg['start'] + 0.05) * sr), int((seg['end'] - 0.05) * sr)
    if i1 - i0 < 2048: return None
    chunk = x[i0:i1] * np.hanning(i1 - i0)
    spec = np.abs(np.fft.rfft(chunk, 1 << 17))
    freqs = np.fft.rfftfreq(1 << 17, 1 / sr)
    f0 = note_freq(seg['note'], ref)
    band = (freqs > f0 * 0.9) & (freqs < f0 * 1.1)
    peak = freqs[band][np.argmax(spec[band])]
    return 1200 * math.log2(peak / f0)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('--wav-prefix', default='reverse')
    args = ap.parse_args()
    ref, segs = validate(json.load(open(args.input, encoding='utf-8')))
    xa, sr = synthesize(segs, f'{args.wav_prefix}_A_original.wav', ref, use_cents=True)
    xb, _ = synthesize(segs, f'{args.wav_prefix}_B_corrected.wav', ref, use_cents=False)
    print(f'双轨已合成（基准 A4={ref}Hz，{len(segs)} 个音）: A原演奏理论音高 / B纠正版')
    bad = 0
    for s in segs:
        ma, mb = measure_cents(xa, sr, s, ref), measure_cents(xb, sr, s, ref)
        flag = '容差外' if abs(s.get('cents', 0)) >= 30 else '容差内'
        if ma is None:
            print(f" - {s['start']:.2f}s {s['note']} 报告{s.get('cents',0):+.0f}音分 [{flag}] 复测: 音段太短，无法判断"); continue
        ok = abs(ma - s.get('cents', 0)) <= 5 and abs(mb) <= 5
        bad += 0 if ok else 1
        print(f" - {s['start']:.2f}s {s['note']} 报告{s.get('cents',0):+.0f}音分 [{flag}] "
              f"A轨复测{ma:+.0f} B轨复测{mb:+.0f} {'一致' if ok else '不一致，待复核'}")
    print('结论:', '双轨复测与报告一致（仅证明重构层；原录音独立复测为第三方对照）' if not bad
          else f'{bad} 处不一致，验证不通过，查合成/参数')
