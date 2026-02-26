import sys
import numpy as np
import soundfile as sf
from scipy.signal import firwin, lfilter, decimate

# Config

PRINT_DEBUG  = False             # be verbose, do binary output
SAVE_DEBUG   = False             # write intermediate .wav files
CARRIERS     = []                # Hz - leave empty to auto-detect carriers
BAUD_RATE    = 2400             # baud - set to None to auto-detect from preamble
MIN_CARRIER_FREQ = 0            # Hz, ignore carriers below

# do not change these values unless absolutely necessary
DECIM_FACTOR = 24               # 2.4 MHz -> 100 kHz
DECIM_EARLY  = 6                # 2.4 MHz ->100 kHz (coarse, built-in anti-alias)
DECIM_LATE   = 4                # 400 kHz ->100 kHz (after precision LPF)
LPF_CUTOFF   = 10000            # Hz, low-pass after mix-down
LPF_TAPS     = 171              # sufficient at 400 kHz
GATE_THRESH  = 0.1               # envelope threshold for carrier-on detection
MIN_RUN_LEN  = 50               # minimum run length to seed symbol-length estimate
PREAMBLE     = [1] * 9 + [0]    # 1111111110
FRAME_WIDTH  = 10               # bits per frame (8 data + 2 stop)

# Carrier detection config
DETECT_WINDOW_MS   = 2.0        # sliding window length in ms for carrier detection
DETECT_STEP_FACTOR = 0.25       # step = window * this factor (overlap)
DETECT_VAR_THRESH  = 0.02       # max inst-freq variance to consider "pure carrier"
DETECT_POWER_THRESH = 0.01      # min relative power to avoid noise floors
DETECT_CLUSTER_BW  = 2000       # Hz - merge carrier estimates within this bandwidth
DETECT_MIN_HITS    = 3          # minimum number of window hits to accept a carrier

# I/O helpers

# Load a stereo I/Q .wav file; returns complex IQ array and sample rate.
def load_iq(path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path)
    return audio[:, 0] + 1j * audio[:, 1], sr


def save_debug(name: str, data: np.ndarray, sr: int) -> None:
    if not SAVE_DEBUG:
        return
    safe = np.where(np.isnan(data), 0.0, data).astype(np.float32)
    sf.write(f"{name}.wav", safe, sr)
    print(f"  [debug] saved {name}.wav")


# Carrier frequency detection

# Instantaneous frequency in radians/sample from unwrapped phase.
def inst_freq_raw(iq: np.ndarray) -> np.ndarray:
    phase = np.unwrap(np.angle(iq))
    return np.diff(phase)


# Slide a window over raw IQ and find regions of low instantaneous-frequency
# variance (pure carrier / unmodulated FM).  Return a sorted list of detected
# carrier frequencies (Hz, relative to centre).
def detect_carriers(iq: np.ndarray, sr: int) -> list[float]:
    win_samples = int(DETECT_WINDOW_MS * 1e-3 * sr)
    step        = max(1, int(win_samples * DETECT_STEP_FACTOR))

    # Pre-compute power envelope for a quick gate
    power = np.abs(iq) ** 2
    max_power = np.max(power) if np.max(power) > 0 else 1.0

    freq_hits: list[float] = []          # carrier offset estimates in Hz
    pos = 0
    n = len(iq)

    while pos + win_samples < n:
        window = iq[pos : pos + win_samples]

        # Skip quiet regions
        win_power = np.mean(np.abs(window) ** 2) / max_power
        if win_power < DETECT_POWER_THRESH:
            pos += step
            continue

        f = inst_freq_raw(window)        # radians / sample
        variance = np.var(f)

        if variance < DETECT_VAR_THRESH:
            # Pure carrier detected - estimate its frequency
            freq_hz = np.mean(f) * sr / (2 * np.pi)
            freq_hits.append(freq_hz)

        pos += step

    if not freq_hits:
        return []

    # Cluster nearby frequency estimates
    freq_hits.sort()
    clusters: list[list[float]] = [[freq_hits[0]]]
    for fh in freq_hits[1:]:
        if fh - clusters[-1][-1] < DETECT_CLUSTER_BW:
            clusters[-1].append(fh)
        else:
            clusters.append([fh])

    # Keep clusters with enough hits and return median of each
    carriers: list[float] = []
    for cl in clusters:
        if len(cl) >= DETECT_MIN_HITS:
            median_freq = float(np.median(cl))
            carriers.append(median_freq)

    return sorted(carriers, key=abs)


# Pretty-print the auto-detected carrier list.
def print_detected_carriers(carriers: list[float], sr: int) -> None:
    print(f"\n--- Auto-detected {len(carriers)} carrier(s) ---")
    for i, f in enumerate(carriers):
        sign = "+" if f >= 0 else ""
        print(f"  [{i+1}] {sign}{f:,.1f} Hz  ({sign}{f/1e3:.3f} kHz)")
    print()


# DSP pipeline

def mix_to_baseband(iq: np.ndarray, sr: int, f0: float) -> np.ndarray:
    t = np.arange(len(iq)) / sr
    return iq * np.exp(-1j * 2 * np.pi * f0 * t)


def lowpass_filter(iq: np.ndarray, cutoff: float, sr: int, numtaps: int) -> np.ndarray:
    taps = firwin(numtaps, cutoff, fs=sr)
    return lfilter(taps, 1.0, iq)


def decimate_iq(iq: np.ndarray, factor: int) -> np.ndarray:
    return decimate(iq, factor, ftype='fir', axis=0)

# Return normalised envelope and boolean gate.
def carrier_gate(iq: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    envelope = np.abs(iq)
    envelope /= np.max(envelope) if np.max(envelope) > 0 else 1.0
    gate = (envelope > threshold).astype(np.float32)
    return envelope, gate

# Instantaneous frequency, NaN where gate is off.
def fm_demodulate(iq: np.ndarray, sr: int, gate: np.ndarray) -> np.ndarray:
    phase = np.unwrap(np.angle(iq))
    inst_freq = np.diff(phase) * sr / (2 * np.pi)
    inst_freq = np.append(inst_freq, inst_freq[-1])
    inst_freq[gate < 0.5] = np.nan
    inst_freq[np.abs(inst_freq) < 1e-3] = 0.0
    return inst_freq


# Burst segmentation (split on carrier gate gaps)

MIN_BURST_SAMPLES = 20  # ignore tiny gate glitches

# Split inst_freq into separate bursts wherever the gate drops to zero.
# Returns a list of 1-D arrays, one per burst (only gated-on samples).
def segment_bursts(inst_freq: np.ndarray, gate: np.ndarray) -> list[np.ndarray]:
    bursts: list[np.ndarray] = []
    in_burst = False
    start = 0

    for i in range(len(gate)):
        if gate[i] >= 0.5:
            if not in_burst:
                start = i
                in_burst = True
        else:
            if in_burst:
                if i - start >= MIN_BURST_SAMPLES:
                    bursts.append(inst_freq[start:i].copy())
                in_burst = False
    # handle burst that runs to the end
    if in_burst and len(gate) - start >= MIN_BURST_SAMPLES:
        bursts.append(inst_freq[start:].copy())

    return bursts


# Symbol / bit decoding

# RLE encode the FM bit stream for a single burst (no NaN expected).
def freq_to_runs(inst_freq: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    current, count = None, 0
    for val in inst_freq:
        if np.isnan(val):
            if current is not None:
                runs.append((current, count))
                current, count = None, 0
            continue
        bit = 1 if val > 0 else 0
        if current is None:
            current, count = bit, 1
        elif bit == current:
            count += 1
        else:
            runs.append((current, count))
            current, count = bit, 1
    if current is not None:
        runs.append((current, count))
    return runs

# Find the first long run of 1s and use it to infer the symbol period.
def estimate_symbol_length(runs: list[tuple[int, int]], min_run: int) -> float | None:
    for bit, length in runs:
        if bit == 1 and length > min_run:
            return length / 10
    return None


def runs_to_bits(runs: list[tuple[int, int]], symbol_length: float) -> np.ndarray:
    bits: list[int] = []
    for bit, length in runs:
        n = int(round(length / symbol_length))
        bits.extend([bit] * n)
    return np.array(bits, dtype=int)


def strip_preamble(bits: np.ndarray, preamble: list[int]) -> np.ndarray:
    plen = len(preamble)
    pat = np.array(preamble, dtype=int)
    for idx in range(len(bits) - plen):
        if np.array_equal(bits[idx:idx + plen], pat):
            return bits[idx + plen:]
    return bits  # preamble not found; return as-is


# Detect and strip the postamble by walking frame-by-frame.

# Each frame is 8 data bits + 2 separator bits.
# Normal byte separator: 10
# Last byte separator:   11  (followed by trailing 1-bits until carrier end)

# We consume 10-bit frames, checking bits [8:10] of each frame.
# When the separator is '11', that's the last data byte - we keep
# everything up to and including that byte and discard the rest.
def strip_postamble(bits: np.ndarray) -> np.ndarray:
    if len(bits) < FRAME_WIDTH:
        return bits

    i = 0
    while i + FRAME_WIDTH <= len(bits):
        sep = bits[i + 8 : i + 10]
        if len(sep) == 2 and sep[0] == 1 and sep[1] == 1:
            # Found the postamble separator - keep data up to end of this frame
            trim_point = i + FRAME_WIDTH
            trailing = len(bits) - trim_point
            print(f"    [postamble] found '11' separator at frame bit {i}, "
                  f"discarding {trailing} trailing bits")
            return bits[:trim_point]
        i += FRAME_WIDTH

    return bits  # no postamble separator found; return as-is


# Decode 10-bit frames (8 data bits + 2 stop bits) into a hex string.
def decode_hex(bits: np.ndarray, frame_width: int = 10) -> str:
    hex_bytes: list[int] = []
    i = 0
    while i + frame_width <= len(bits):
        byte_val = int("".join(str(b) for b in bits[i:i + 8]), 2)
        hex_bytes.append(byte_val)
        i += frame_width
    # Handle a possible final byte with "11" separator (only 2 stop bits
    # remain, but the second was already trimmed by strip_postamble).
    # Check for remaining 8-9 bits that could be a final byte.
    remaining = len(bits) - i
    if remaining >= 8:
        byte_val = int("".join(str(b) for b in bits[i:i + 8]), 2)
        hex_bytes.append(byte_val)
    return "".join(f"{b:02X}" for b in hex_bytes)


# Per-carrier processing
def process_carrier(iq: np.ndarray, sr: int, f0: float) -> list[str]:
    hex_list: list[str] = []

    if (f0 < MIN_CARRIER_FREQ):
        return hex_list

    print(f"\n=== Carrier {f0 / 1e3:.1f} kHz ===")
    tag = f"carrier_{int(f0 // 1000)}kHz"

    iq_bb      = mix_to_baseband(iq, sr, f0)
    iq_dec1    = decimate_iq(iq_bb, DECIM_EARLY)       # 2.4 MHz → 400 kHz
    sr_dec1    = sr // DECIM_EARLY
    iq_filt    = lowpass_filter(iq_dec1, LPF_CUTOFF, sr_dec1, LPF_TAPS)
    iq_dec     = decimate_iq(iq_filt, DECIM_LATE)       # 400 kHz → 100 kHz
    sr_dec     = sr_dec1 // DECIM_LATE

    envelope, gate = carrier_gate(iq_dec, GATE_THRESH)
    inst_freq      = fm_demodulate(iq_dec, sr_dec, gate)

    save_debug(f"out/{tag}_envelope", envelope, sr_dec)
    save_debug(f"out/{tag}_gate",     gate,     sr_dec)
    save_debug(f"out/{tag}_fm_demod", inst_freq, sr_dec)

    # Segment into individual messages by carrier gate
    bursts = segment_bursts(inst_freq, gate)
    print(f"  Found {len(bursts)} burst(s)")

    for bi, burst_freq in enumerate(bursts):
        print(f"\n  --- Message {bi + 1} ({len(burst_freq)} samples) ---")

        runs = freq_to_runs(burst_freq)

        if BAUD_RATE is not None:
            sym_len = sr_dec / BAUD_RATE
            print(f"    Symbol length: {sym_len:.2f} samples @ {sr_dec} Hz  ({BAUD_RATE} baud)")
        else:
            sym_len = estimate_symbol_length(runs, MIN_RUN_LEN)
            if sym_len is None:
                print("    Could not estimate symbol length - no long runs found.")
                continue
            print(f"    Symbol length estimate: {sym_len:.2f} samples @ {sr_dec} Hz")

        bits = runs_to_bits(runs, sym_len)
        if (PRINT_DEBUG):
            print(f"    Raw bits ({len(bits)}): {''.join(str(b) for b in bits)}")

        bits = strip_preamble(bits, PREAMBLE)
        bits = strip_postamble(bits)

        hex_str = decode_hex(bits, FRAME_WIDTH)
        print(f"    Decoded hex: {hex_str}")
        if (PRINT_DEBUG):
            print(f"    Data bits ({len(bits)}): {''.join(str(b) for b in bits)}")

        if hex_str:
            hex_list.append(hex_str)

    return hex_list


# Entry point
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # take WAV path from first argument
        INPUT_FILE = sys.argv[1]
    else:
        print(f"No input file specified")
        sys.exit(1)

    iq, sr = load_iq(INPUT_FILE)
    print(f"Loaded {INPUT_FILE}: {len(iq)} samples @ {sr} Hz")

    if CARRIERS:
        freqs = CARRIERS
        print(f"Using manually specified carriers: {freqs}")
    else:
        print("Auto-detecting carrier frequencies ...")
        freqs = detect_carriers(iq, sr)
        if not freqs:
            print("  No carriers detected - try adjusting DETECT_VAR_THRESH "
                  "or DETECT_POWER_THRESH.")
        else:
            print_detected_carriers(freqs, sr)

    all_hex: list[str] = []
    for f0 in freqs:
        all_hex.extend(process_carrier(iq, sr, f0))

    # write decoded strings to out.txt, one per line
    if all_hex:
        with open("out/out.txt", "w") as f:
            for h in all_hex:
                f.write(h + "\n")
