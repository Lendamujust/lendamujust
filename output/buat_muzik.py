"""Jana muzik latar asli (tanpa hak cipta) untuk video sarang burung walit.

Gaya: lembut, ceria & "premium" - pad hangat, arpeggio pluck, bell,
dram ringan masuk bila senarai kebaikan bermula (3.2s), chime pada CTA.
Tempo 150 BPM (1 beat = 0.4s, 1 bar = 1.6s) supaya hook (0-3.2s) = 2 bar tepat.
"""
import sys
import wave

import numpy as np

SR = 48000
DUR = 11.6
BEAT = 0.4
BAR = BEAT * 4
N = int(SR * DUR)
t_all = np.arange(N) / SR


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def env_adsr(n, a, d, s, r):
    a, d, r = int(a * SR), int(d * SR), int(r * SR)
    sus = max(n - a - d - r, 0)
    e = np.concatenate([
        np.linspace(0, 1, a, endpoint=False),
        np.linspace(1, s, d, endpoint=False),
        np.full(sus, s),
        np.linspace(s, 0, r),
    ])
    return e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))


def add(buf, start, sig):
    i = int(start * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]


# Progresi: Cmaj9 - Gadd - Am7 - Fmaj7 (I - V - vi - IV)
chords = [
    [48, 55, 60, 64, 67, 74],   # Cmaj9-ish
    [43, 55, 59, 62, 67, 69],   # G
    [45, 57, 60, 64, 67, 71],   # Am7
    [41, 53, 57, 60, 64, 69],   # Fmaj7
]

pad = np.zeros(N)
pluck = np.zeros(N)
bass = np.zeros(N)
bell = np.zeros(N)
drums = np.zeros(N)

n_bars = int(np.ceil(DUR / BAR))
rng = np.random.default_rng(7)

for b in range(n_bars):
    start = b * BAR
    ch = chords[b % 4]
    # Pad hangat (saw lembut melalui penapis ringkas = harmonik terhad)
    n = int((BAR + 0.4) * SR)
    t = np.arange(n) / SR
    e = env_adsr(n, 0.35, 0.3, 0.8, 0.6)
    s = np.zeros(n)
    for m in ch[1:]:
        f = hz(m)
        for k, amp in ((1, 1.0), (2, 0.35), (3, 0.15)):
            det = 1 + 0.002 * rng.standard_normal()
            s += amp * np.sin(2 * np.pi * f * k * det * t)
    add(pad, start, s * e * 0.045)

    # Bass
    n = int(BAR * SR)
    t = np.arange(n) / SR
    f = hz(ch[0] - 12 if ch[0] > 45 else ch[0])
    e = env_adsr(n, 0.01, 0.4, 0.6, 0.3)
    add(bass, start, (np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)) * e * 0.22)

    # Arpeggio pluck (1/8 note)
    pattern = [2, 3, 4, 5, 4, 3, 2, 4]
    for i, idx in enumerate(pattern):
        ts = start + i * BEAT / 2
        m = ch[idx] + 12
        n = int(0.6 * SR)
        t = np.arange(n) / SR
        f = hz(m)
        e = np.exp(-t * 7)
        s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) * np.exp(-t * 15)
        vel = 0.6 if i % 2 else 0.85
        add(pluck, ts, s * e * 0.09 * vel)

# Bell sparkle pada permulaan setiap 2 bar
for b in range(0, n_bars, 2):
    ch = chords[b % 4]
    n = int(1.8 * SR)
    t = np.arange(n) / SR
    f = hz(ch[-1] + 12)
    s = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6)
    add(bell, b * BAR, s * np.exp(-t * 2.5) * 0.06)

# Riser kecil sebelum "drop" pada 3.2s
n = int(0.8 * SR)
t = np.arange(n) / SR
noise = rng.standard_normal(n)
noise = np.convolve(noise, np.ones(6) / 6, mode="same")
add(drums, 3.2 - 0.8, noise * (t / t[-1]) ** 2 * 0.08)

# Dram ringan masuk pada 3.2s
DROP = 3.2
beat_t = DROP
k = 0
while beat_t < DUR - 0.2:
    if k % 4 in (0, 2) or k % 8 == 7:  # kick
        n = int(0.35 * SR)
        t = np.arange(n) / SR
        f = 45 + 90 * np.exp(-t * 30)
        ph = 2 * np.pi * np.cumsum(f) / SR
        add(drums, beat_t, np.sin(ph) * np.exp(-t * 9) * 0.5)
    if k % 4 in (1, 3):  # clap/snare lembut
        n = int(0.25 * SR)
        t = np.arange(n) / SR
        nz = rng.standard_normal(n)
        nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
        add(drums, beat_t, nz * np.exp(-t * 18) * 0.14)
    for h in (0, BEAT / 2):  # shaker / hi-hat
        n = int(0.08 * SR)
        t = np.arange(n) / SR
        nz = rng.standard_normal(n)
        nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
        add(drums, beat_t + h, nz * np.exp(-t * 60) * (0.05 if h else 0.035))
    beat_t += BEAT
    k += 1

# Chime CTA pada 10.2s
for i, m in enumerate([84, 88, 91, 96]):
    n = int(1.4 * SR)
    t = np.arange(n) / SR
    f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 3.0 * t) * np.exp(-t * 8)
    add(bell, 10.2 + i * 0.07, s * np.exp(-t * 3) * 0.07)

# Hook (0-3.2s) lebih sunyi: pluck & pad sahaja, bass masuk pada drop
bass[: int(DROP * SR)] *= 0.25

mix = pad + pluck + bass + bell + drums

# Reverb ringkas (beberapa gema) untuk rasa luas
wet = np.zeros_like(mix)
for d, g in ((0.031, 0.35), (0.047, 0.3), (0.073, 0.25), (0.113, 0.2), (0.167, 0.15), (0.241, 0.1)):
    s = int(d * SR)
    wet[s:] += mix[:-s] * g
mix = mix + wet * 0.6

# Stereo: sedikit lebar dengan delay kecil kanan
L = mix
R = np.concatenate([np.zeros(int(0.012 * SR)), mix[: -int(0.012 * SR)]]) * 0.9 + mix * 0.1

# Fade in/out & normalise
fi, fo = int(0.05 * SR), int(0.9 * SR)
fade = np.ones(N)
fade[:fi] = np.linspace(0, 1, fi)
fade[-fo:] = np.linspace(1, 0, fo)
st = np.stack([L * fade, R * fade], axis=1)
st = np.tanh(st / np.max(np.abs(st)) * 1.2) * 0.89

out = sys.argv[1] if len(sys.argv) > 1 else "muzik_latar.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((st * 32767).astype(np.int16).tobytes())
print("wrote", out)
