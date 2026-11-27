"""Song lock for MiniMax H3 on the obvpm timeline: the pure logic.

H3 samples picture and sound as one nested latent. Locking a song means
writing the song's own audio latent into the take and holding it with a
zero audio denoise mask, so the sampler draws only the picture, around
the music.

The hard part is WHERE in the song a take starts. Everything here works
on one global grid: the whole song is encoded once, and song tick g is
song time g / 40 s. A take's tick 0 sits at some integer tick of that
grid, found in one of two ways:

1. Match. When the take continues a clip that was itself song-locked,
   the overlap audio Apply Pins held from that clip IS a slice of the
   song latent, value for value. Searching the song for that slice gives
   the take's position exactly, on the very ticks the upscale will lay
   it on (obvpm places a child at its parent's first step plus the step
   its held sound came from, which is what the slice is).
2. Timeline position. Otherwise (the first take of a chain, or a clip
   generated before the lock) the take is placed where the timeline
   plays it: timeline frame 0 is `song_start_seconds` into the song.

The held ticks the pins wrote are never overwritten: the song only goes
into the free part of the take, so a join stays exactly as obvpm made it.
"""

import hashlib
import logging

import torch

_LOG = logging.getLogger("h3.songlock")

TICKS_PER_SECOND = 40
FPS = 24

# A held run shorter than this (1 s of audio = 40 ticks) is too short to
# place a take by: a feathered edge, not a pinned window.
MIN_MATCH_TICKS = 16

# Relative squared error of a match that counts as "the same latent".
# An exact copy that went through the sampler and a sidecar round trip
# measures ~1e-4; a wrong offset of the same song is ~0.5 or more.
MATCH_TOLERANCE = 0.02


# ---------------------------------------------------------------------------
# the song, encoded once
# ---------------------------------------------------------------------------

_CACHE = {}
_CACHE_MAX = 2


def song_key(audio, vae):
    """A cache key for (this waveform, this audio VAE)."""
    wave = audio["waveform"]
    h = hashlib.sha1()
    h.update(str(tuple(wave.shape)).encode())
    h.update(str(int(audio["sample_rate"])).encode())
    h.update(wave.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return (h.hexdigest(), id(vae))


# The H3 audio VAE's memory grows with length (measured, no grad: 10 s
# peaks ~1.6 GB, 20 s ~2.5 GB, so a 4 minute song in one pass would want
# ~23 GB), so a song is encoded in windows: CORE seconds kept per window,
# with CONTEXT seconds of the song on each side that are encoded and
# thrown away. The encoder is nearly local -- 0.5 s of context puts the
# kept ticks within 5e-5 (relative) of a longer single encode -- so the
# stitched latent has no audible seams. And it ALWAYS stitches the same
# way for the same song, which is what keeps a match exact.
CORE_TICKS = 800    # 20 s kept per window
CONTEXT_TICKS = 20  # 0.5 s each side


def encode_windows(wave, vae, samples_per_tick, core=CORE_TICKS,
                   context=CONTEXT_TICKS):
    """`wave` [1, C, L] at the VAE's rate -> [1, 32, 2, ceil(L / spt)].

    Every window has the same length (zero padding at the song's ends),
    so tick k always comes from the same place in its window.
    """
    spt = int(samples_per_tick)
    L = int(wave.shape[-1])
    total = -(-L // spt)
    pad_lo = context * spt
    pad_hi = pad_lo + (-(-total // core) * core * spt - L)
    padded = torch.nn.functional.pad(wave, (pad_lo, pad_hi))
    win = (core + 2 * context) * spt
    parts = []
    for k in range(0, total, core):
        chunk = padded[..., k * spt:k * spt + win]
        with torch.inference_mode():
            z = vae.encode(chunk.movedim(1, -1))
        if z.ndim == 3:
            z = z.unsqueeze(0)
        z = z.detach().to("cpu", torch.float32)
        if int(z.shape[-1]) != core + 2 * context:
            raise RuntimeError(
                "H3 Song Lock: the audio VAE returned %d ticks for a %d tick "
                "window; it is not the H3 audio VAE (40 ticks per second)."
                % (int(z.shape[-1]), core + 2 * context))
        parts.append(z[..., context:context + core])
    return torch.cat(parts, dim=-1)[..., :total].contiguous()


def encode_song(audio, vae):
    """The whole song as one audio latent [1, 32, 2, G], on the CPU.

    Cached per waveform and VAE, so every take of a session slices the
    very same latent: that is what makes a match exact.
    """
    key = song_key(audio, vae)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    wave = audio["waveform"]
    if wave.dim() == 2:
        wave = wave.unsqueeze(0)
    wave = wave[:1].to(torch.float32)
    sr_in = int(audio["sample_rate"])
    sr_out = int(getattr(vae, "audio_sample_rate", 32000) or 32000)
    if sr_in != sr_out:
        import torchaudio
        wave = torchaudio.functional.resample(wave, sr_in, sr_out)
    if sr_out % TICKS_PER_SECOND:
        raise ValueError("H3 Song Lock: the audio VAE runs at %d Hz, which "
                         "is not a whole number of samples per tick" % sr_out)
    lat = encode_windows(wave, vae, sr_out // TICKS_PER_SECOND)
    seconds = wave.shape[-1] / float(sr_out)
    _LOG.info("h3.songlock: encoded the song: %.2f s -> %d ticks",
              seconds, int(lat.shape[-1]))
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = lat
    return lat


# ---------------------------------------------------------------------------
# where the take sits on the song
# ---------------------------------------------------------------------------

def held_runs(audio_mask, min_len=MIN_MATCH_TICKS):
    """Contiguous tick runs the mask holds exactly (0 on every channel).

    `audio_mask` is [..., T]; returns [(lo, hi)] with hi exclusive.
    """
    held = (audio_mask.reshape(-1, audio_mask.shape[-1]) == 0).all(dim=0)
    runs, lo = [], None
    for t, h in enumerate(held.tolist() + [False]):
        if h and lo is None:
            lo = t
        elif not h and lo is not None:
            if t - lo >= min_len:
                runs.append((lo, t))
            lo = None
    return runs


def find_offset(song, template):
    """Where in `song` [1,C,2,G] the slice `template` [1,C,2,n] sits.

    Returns (offset, relative error): the tick g with song[..., g:g+n]
    closest to the template, and that distance over the template's own
    energy. Squared distances for every offset at once, by convolution.
    """
    s = song.reshape(1, -1, song.shape[-1]).to(torch.float32)
    t = template.reshape(1, -1, template.shape[-1]).to(torch.float32)
    n = int(t.shape[-1])
    if s.shape[1] != t.shape[1]:
        raise ValueError("song latent has %d channels, the held audio %d"
                         % (s.shape[1], t.shape[1]))
    if s.shape[-1] < n:
        return None, float("inf")
    corr = torch.nn.functional.conv1d(s, t)[0, 0]
    s_energy = torch.nn.functional.conv1d(s * s, torch.ones_like(t))[0, 0]
    t_energy = float((t * t).sum())
    dist = (s_energy - 2.0 * corr + t_energy).clamp_min(0.0)
    g = int(torch.argmin(dist))
    return g, float(dist[g]) / max(t_energy, 1e-12)


def match_tick0(song, audio, audio_mask):
    """The take's tick 0 on the song by its held overlap, or None.

    Returns (tick0, error, (lo, hi)) for the best held run, or None when
    no held run is the song (the held clip was not locked to it).
    Several held runs (a bridge) must agree; disagreement is reported in
    the second value of `conflicts`.
    """
    best, conflicts = None, []
    for lo, hi in held_runs(audio_mask):
        g, err = find_offset(song, audio[..., lo:hi])
        if g is None or err > MATCH_TOLERANCE:
            continue
        cand = (g - lo, err, (lo, hi))
        if best is None:
            best = cand
        elif cand[0] != best[0]:
            conflicts.append(cand)
    return best, conflicts


def seconds_to_tick(seconds):
    return int(round(float(seconds) * TICKS_PER_SECOND))


def frames_to_tick(frames):
    """obvpm's fr.audio_total: cumulative audio steps at a frame count."""
    return int(round(frames / float(FPS) * TICKS_PER_SECOND))


# ---------------------------------------------------------------------------
# the lock itself
# ---------------------------------------------------------------------------

def lock(audio, audio_mask, song, tick0):
    """Write the song into the take from `tick0` and hold it.

    `audio` [1,32,2,T] and `audio_mask` [1,1,2,T] (or broadcastable) are
    the take's audio and its mask as Apply Pins left them. Ticks the mask
    already holds keep their audio (the pinned join); free ticks get the
    song. Every tick the song covers is then held (mask 0). Ticks before
    the song starts or after it ends stay as they were -- free, so the
    model makes sound there.

    Returns (audio, mask, (lo, hi)): the locked span in take ticks.
    """
    T = int(audio.shape[-1])
    G = int(song.shape[-1])
    lo = max(0, -int(tick0))
    hi = min(T, G - int(tick0))
    out_audio = audio.clone()
    out_mask = audio_mask.clone()
    if hi <= lo:
        return out_audio, out_mask, (0, 0)
    seg = song[..., tick0 + lo:tick0 + hi].to(audio.device, audio.dtype)
    held = (audio_mask[..., lo:hi] == 0).to(audio.device)
    out_audio[..., lo:hi] = torch.where(held, audio[..., lo:hi], seg)
    out_mask[..., lo:hi] = 0.0
    return out_audio, out_mask, (lo, hi)


def fmt_time(seconds):
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    return "%s%d:%05.2f" % (sign, int(seconds // 60), seconds % 60)
