"""H3 Song Lock (beta): generate every timeline take to one song."""

import logging

import torch

from . import songlock as sl
from . import timeline as tl

_LOG = logging.getLogger("h3.songlock")

UNPINNED_MODES = ("end of the timeline", "at song seconds")


def _nested(t):
    return getattr(t, "is_nested", False)


class H3SongLock:
    CATEGORY = "obvpm/h3/music (beta)"
    FUNCTION = "lock"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    OUTPUT_TOOLTIPS = (
        "The take's latent with the song written in and held. Wire to the "
        "sampler's latent input.",
        "Where this take sits on the song and how it was placed.",
    )
    DESCRIPTION = (
        "Locks a song to the timeline: every take gets the slice of the "
        "song it plays over, held so the sampler makes only the picture. "
        "An extend from a song-locked clip finds its place by matching "
        "the held overlap to the song, so the music runs on seamlessly; "
        "a first take is placed where the timeline will play it. Wire it "
        "between H3 MCtx Apply Pins and the sampler."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {
                    "tooltip": "Apply Pins' latent output."}),
                "song": ("AUDIO", {
                    "tooltip": "The whole song, from Load Audio."}),
                "audio_vae": ("VAE", {
                    "tooltip": "The H3 audio VAE (the same one Apply Pins "
                               "uses)."}),
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off = the latent passes through untouched "
                               "and the model makes its own sound."}),
                "song_start_seconds": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01,
                    "tooltip": "Where in the song the timeline starts. "
                               "Takes that continue a song-locked clip "
                               "ignore it: they follow their clip."}),
                "unpinned_take_starts": (list(UNPINNED_MODES), {
                    "default": UNPINNED_MODES[0],
                    "tooltip": "A take that continues nothing (no pin): "
                               "start it where the timeline ends, so it "
                               "goes on the end as a new shot, or at a "
                               "set point in the song."}),
                "unpinned_at_seconds": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01,
                    "tooltip": "Song time for an unpinned take when the "
                               "mode above is 'at song seconds'."}),
            },
            "optional": {
                "pins": ("OBVPM_H3_PINS", {
                    "tooltip": "Apply Pins' pins output."}),
                "sequence": ("STRING", {
                    "forceInput": True,
                    "tooltip": "The Timeline's sequence output: places a "
                               "first take, or a take from a clip that "
                               "was not song-locked, where the cut plays "
                               "it."}),
            },
        }

    def lock(self, latent, song, audio_vae, enabled=True,
             song_start_seconds=0.0, unpinned_take_starts=UNPINNED_MODES[0],
             unpinned_at_seconds=0.0, pins=None, sequence=None):
        if not enabled:
            return (latent, "Song lock is off: the model makes its own sound.")

        import comfy.nested_tensor
        samples = latent["samples"]
        if not _nested(samples) or len(samples.tensors) != 2:
            raise ValueError("H3 Song Lock needs a MiniMax H3 AV latent "
                             "(video + audio).")
        video, audio = samples.tensors[0], samples.tensors[1]
        T = int(audio.shape[-1])

        mask = latent.get("noise_mask")
        if mask is None:
            v_mask = torch.ones((1, 1) + tuple(video.shape[2:]),
                                device=video.device, dtype=torch.float32)
            a_mask = torch.ones((1, 1) + tuple(audio.shape[2:]),
                                device=audio.device, dtype=torch.float32)
        elif _nested(mask) and len(mask.tensors) == 2:
            v_mask, a_mask = mask.tensors[0], mask.tensors[1]
        else:
            raise ValueError("H3 Song Lock: the latent's noise mask is not "
                             "a video + audio pair; wire Apply Pins' latent "
                             "straight in.")

        song_lat = sl.encode_song(song, audio_vae)
        G = int(song_lat.shape[-1])
        base = sl.seconds_to_tick(song_start_seconds)
        pins = list(pins or [])

        tick0, how, notes = None, "", []
        matched, conflicts = sl.match_tick0(song_lat, audio, a_mask)
        if matched is not None:
            tick0, err, (lo, hi) = matched
            how = ("matched the %.2f s it holds from the clip it continues "
                   "(error %.5f)" % ((hi - lo) / 40.0, err))
            for c in conflicts:
                notes.append(
                    "WARNING: the other held end of this take sits %+.3f s "
                    "off the song. Its join will jump; check the bridge's "
                    "length." % ((c[0] - tick0) / 40.0))
        elif pins:
            tick0, how = self._by_timeline(pins, sequence, base, T)
        else:
            if unpinned_take_starts == "at song seconds":
                tick0 = sl.seconds_to_tick(unpinned_at_seconds)
                how = "unpinned take, set to start at %s" % sl.fmt_time(
                    unpinned_at_seconds)
            else:
                end = 0
                if sequence and str(sequence).strip():
                    end = tl.layout(sequence)["end_frames"]
                tick0 = base + sl.frames_to_tick(end)
                how = ("unpinned take, placed at the end of the timeline "
                       "(%s into the cut)" % sl.fmt_time(end / 24.0))

        new_audio, new_mask, (lo, hi) = sl.lock(audio, a_mask, song_lat, tick0)
        locked = hi - lo
        if locked == 0:
            notes.append("WARNING: this take is outside the song (%s to %s; "
                         "the song is %s long). Nothing was locked."
                         % (sl.fmt_time(tick0 / 40.0),
                            sl.fmt_time((tick0 + T) / 40.0),
                            sl.fmt_time(G / 40.0)))
        elif locked < T:
            notes.append("Note: the song covers %d of this take's %d ticks; "
                         "the model makes the sound for the rest."
                         % (locked, T))

        out = dict(latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((video, new_audio))
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((v_mask, new_mask))

        report = "\n".join(
            ["Song lock: this take plays the song from %s to %s."
             % (sl.fmt_time(tick0 / 40.0), sl.fmt_time((tick0 + T) / 40.0)),
             "Placed by: " + how + "."] + notes)
        _LOG.info("h3.songlock: %s", report.replace("\n", " | "))
        return (out, report)

    @staticmethod
    def _by_timeline(pins, sequence, base, T):
        """tick0 from where the pinned clip plays on the timeline."""
        pin = next((p for p in pins if p.get("place") == "before"), pins[0])
        spec = pin.get("spec") or {}
        src = spec.get("source_path")
        if not sequence or not str(sequence).strip() or not src:
            raise ValueError(
                "H3 Song Lock: this take continues a clip that was not made "
                "with this song, so it has to be placed by the timeline -- "
                "wire the Timeline's sequence output into the Song Lock.")
        lay = tl.layout(sequence)
        j = tl.find_line(lay, src, spec.get("tl_part"))
        if j is None:
            raise ValueError(
                "H3 Song Lock: %s is not on the timeline, and it was not "
                "made with this song, so there is no telling where this "
                "take goes in the song. Put the clip on the timeline first."
                % src)
        s0 = int(spec.get("audio_start_step", 0) or 0)
        span = int(pin.get("audio_steps", 0) or 0)
        # where Apply Pins wrote the held sound in this take (nodes_masked)
        a_lo = T - span if pin.get("place") == "after" else 0
        tick0 = base + int(lay["ticks"][j]) + s0 - a_lo
        return tick0, ("the timeline: %s plays from %s of the song"
                       % (src.split("/")[-1],
                          sl.fmt_time((base + lay["ticks"][j]) / 40.0)))


NODE_CLASS_MAPPINGS = {"H3SongLock": H3SongLock}
NODE_DISPLAY_NAME_MAPPINGS = {"H3SongLock": "H3 Song Lock (beta)"}
