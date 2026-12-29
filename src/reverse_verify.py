"""逆向验证：音准识别 -> 纠正错音重新合成 -> 与原谱对照。

原则见 docs/逆向验证原则.md：先盲重构、再对照；逆向时不偷看原谱改音高。
输入音段格式（JSON 列表）：[{"start":0.0,"end":0.5,"note":"B4","cents":-35}, ...]
cents 为相对最近标准音的偏差（442Hz 基准口径由调用方保证并注明）。
输出：纠正版合成音频（正弦+谐波，仅供 A/B 听目标音高，非演奏音色）
     与原演奏的音分差清单（应与报告偏差一致，复核用）。
用法：python reverse_verify.py segments.json [--wav corrected.wav] [--ref 442]
"""
import json, sys, math, wave
import numpy as np

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def note_freq(note, ref=442.0):
    name = note.rstrip('0123456789'); octave = int(note[len(name):])
    midi = NAMES.index(name) + (octave + 1) * 12
    return ref * 2 ** ((midi - 69) / 12)

def synthesize(segments, path, ref=442.0, sr=44100):
    """按纠正后标准音高合成。盲重构：只用识别出的音名与时间，不看原谱。"""
    dur = max((s['end'] for s in segments), default=0) + 0.3
    x = np.zeros(int(dur * sr))
    for s in segments:
        f = note_freq(s['note'], ref)
        i0, i1 = int(s['start'] * sr), int(s['end'] * sr)
        t = np.arange(i1 - i0) / sr
        env = np.minimum(1, np.minimum(t / 0.03, (t[-1] - t) / 0.05 + 1)) if len(t) else t
        tone = (np.sin(2 * math.pi * f * t) + 0.4 * np.sin(4 * math.pi * f * t)
                + 0.15 * np.sin(6 * math.pi * f * t)) * env * 0.3
        x[i0:i1] += tone
    x = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())

if __name__ == '__main__':
    segs = json.load(open(sys.argv[1], encoding='utf-8'))
    ref = float(sys.argv[sys.argv.index('--ref') + 1]) if '--ref' in sys.argv else 442.0
    wav_path = sys.argv[sys.argv.index('--wav') + 1] if '--wav' in sys.argv else 'corrected.wav'
    synthesize(segs, wav_path, ref)
    print(f"纠正版已合成: {wav_path}（基准 A4={ref}Hz，{len(segs)} 个音）")
    out = [s for s in segs if abs(s.get('cents', 0)) > 30]
    print(f"容差外 {len(out)} 处（纠正量即报告偏差，复核一致性）:")
    for s in out:
        print(f" - {s['start']:.2f}s {s['note']} {s['cents']:+.0f} 音分 -> 纠正到标准音高")
    print('说明: 纠正版只证明音高层；同音异弦/揉弦/弓法信息已丢失，不作技巧结论。')
