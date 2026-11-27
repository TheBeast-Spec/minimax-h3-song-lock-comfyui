"""H3 Song Lock tests.

Run from the pack folder with the Python that runs ComfyUI:
  python -s -m unittest discover -s tests -v
"""
import importlib
import os
import sys
import types
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUSTOM = os.path.dirname(ROOT)
COMFY = os.path.dirname(CUSTOM)
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)


def _package(name, path):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod
    return sys.modules[name]


_package("h3_songlock_test", ROOT)
sl = importlib.import_module("h3_songlock_test.songlock")
tl = importlib.import_module("h3_songlock_test.timeline")
nodes = importlib.import_module("h3_songlock_test.nodes")

OBVPM = os.path.join(CUSTOM, "comfyui-obvpm-timeline")
HAVE_OBVPM = os.path.isdir(OBVPM)
if HAVE_OBVPM:
    _package("comfyui-obvpm-timeline", OBVPM)
    nj = importlib.import_module("comfyui-obvpm-timeline.nodes_joint")


def song_latent(ticks=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((1, 32, 2, ticks), generator=g)


def obvpm_like_pin(parent_audio, start_idx, span, take_ticks, feather=8):
    """What Apply Pins leaves for an extend: the parent's held audio at
    the head of the take, mask 0 there with a half-cosine release."""
    audio = torch.zeros((1, 32, 2, take_ticks))
    mask = torch.ones((1, 1, 2, take_ticks))
    audio[..., :span] = parent_audio[..., start_idx:start_idx + span]
    mask[..., :span] = 0.0
    for k in range(feather):  # release over the last ticks of the hold
        mask[..., span - feather + k] = 0.5 * (1 - torch.cos(
            torch.tensor((k + 1) / (feather + 1) * 3.14159)))
    return audio, mask


class FindOffset(unittest.TestCase):
    def test_exact_slice_is_found(self):
        song = song_latent()
        g, err = sl.find_offset(song, song[..., 777:842])
        self.assertEqual(g, 777)
        self.assertLess(err, 1e-6)

    def test_other_audio_does_not_match(self):
        g, err = sl.find_offset(song_latent(), song_latent(65, seed=3))
        self.assertGreater(err, sl.MATCH_TOLERANCE)

    def test_fp16_round_trip_still_matches(self):
        song = song_latent()
        held = song[..., 400:465].half().float()
        g, err = sl.find_offset(song, held)
        self.assertEqual(g, 400)
        self.assertLess(err, sl.MATCH_TOLERANCE)


class HeldRuns(unittest.TestCase):
    def test_only_exact_zero_counts(self):
        mask = torch.ones((1, 1, 2, 200))
        mask[..., :65] = 0.0
        mask[..., 57:65] = 0.3  # feather
        mask[..., 190:195] = 0.0  # too short to place by
        self.assertEqual(sl.held_runs(mask), [(0, 57)])


class Lock(unittest.TestCase):
    def test_free_ticks_get_song_held_ticks_kept(self):
        song = song_latent()
        audio = torch.full((1, 32, 2, 100), 7.0)
        mask = torch.ones((1, 1, 2, 100))
        mask[..., :20] = 0.0
        out, m, span = sl.lock(audio, mask, song, 500)
        self.assertEqual(span, (0, 100))
        self.assertTrue(torch.all(out[..., :20] == 7.0))
        self.assertTrue(torch.equal(out[..., 20:], song[..., 520:600]))
        self.assertTrue(torch.all(m == 0))

    def test_past_the_song_end_stays_free(self):
        song = song_latent(1000)
        audio = torch.zeros((1, 32, 2, 100))
        mask = torch.ones((1, 1, 2, 100))
        out, m, span = sl.lock(audio, mask, song, 950)
        self.assertEqual(span, (0, 50))
        self.assertTrue(torch.all(m[..., :50] == 0))
        self.assertTrue(torch.all(m[..., 50:] == 1))

    def test_before_the_song_start_stays_free(self):
        out, m, span = sl.lock(torch.zeros((1, 32, 2, 100)),
                               torch.ones((1, 1, 2, 100)), song_latent(), -30)
        self.assertEqual(span, (30, 100))
        self.assertTrue(torch.all(m[..., :30] == 1))


class Chain(unittest.TestCase):
    """Root take locked at tick 100, then two extends: the music must run
    on value for value, on the ticks obvpm's lineage lays them on."""

    def test_extends_continue_the_song_exactly(self):
        song = song_latent(3000)
        T = 207  # 124 frames
        # root take: nothing held, placed at tick 100
        a, m, _ = sl.lock(torch.zeros((1, 32, 2, T)),
                          torch.ones((1, 1, 2, T)), song, 100)
        parent, parent_tick0 = a, 100
        for _ in range(2):
            # an extend holds 39 frames = 65 ticks from the parent's end
            start_idx = T - 65
            audio, mask = obvpm_like_pin(parent, start_idx, 65, T)
            (tick0, err, _), conflicts = sl.match_tick0(song, audio, mask)
            self.assertEqual(tick0, parent_tick0 + start_idx)  # = lineage
            self.assertEqual(conflicts, [])
            child, cm, _ = sl.lock(audio, mask, song, tick0)
            self.assertTrue(torch.equal(child, song[..., tick0:tick0 + T]))
            parent, parent_tick0 = child, tick0


class Node(unittest.TestCase):
    """The node end to end with a stand-in audio VAE."""

    class FakeVAE:
        audio_sample_rate = 800  # 20 samples per tick

        def encode(self, wave):  # [1, L, C] -> [1, 32, 2, L/20]
            x = wave.movedim(-1, 1).mean(dim=1, keepdim=True)  # [1,1,L]
            x = torch.nn.functional.avg_pool1d(x, 20)
            ramp = torch.arange(64, dtype=torch.float32).view(1, 64, 1)
            return (x * (1 + ramp) + ramp).view(1, 32, 2, -1)

    def setUp(self):
        import comfy.nested_tensor as nt
        self.nt = nt
        g = torch.Generator().manual_seed(1)
        self.song = {"waveform": torch.randn((1, 2, 800 * 30), generator=g),
                     "sample_rate": 800}  # 30 s
        self.vae = self.FakeVAE()

    def latent(self, ticks=207):
        video = torch.zeros((1, 24, 32, 4, 4))
        audio = torch.zeros((1, 32, 2, ticks))
        return {"samples": self.nt.NestedTensor((video, audio))}

    def test_first_take_starts_at_song_start(self):
        out, report = nodes.H3SongLock().lock(
            self.latent(), self.song, self.vae, song_start_seconds=2.5)
        song_lat = sl.encode_song(self.song, self.vae)
        audio = out["samples"].tensors[1]
        self.assertTrue(torch.equal(audio, song_lat[..., 100:307]))
        self.assertTrue(torch.all(out["noise_mask"].tensors[1] == 0))
        self.assertTrue(torch.all(out["noise_mask"].tensors[0] == 1))
        self.assertIn("0:02.50", report)

    def test_unpinned_at_seconds(self):
        out, report = nodes.H3SongLock().lock(
            self.latent(), self.song, self.vae,
            unpinned_take_starts="at song seconds", unpinned_at_seconds=10)
        song_lat = sl.encode_song(self.song, self.vae)
        self.assertTrue(torch.equal(out["samples"].tensors[1],
                                    song_lat[..., 400:607]))

    def test_windowed_encode_matches_one_pass(self):
        # a local encoder gives the same ticks windowed or in one pass,
        # for a length that is no multiple of the window or the tick
        wave = torch.randn((1, 2, 800 * 7 + 13))
        whole = self.vae.encode(torch.nn.functional.pad(
            wave, (0, 7)).movedim(1, -1))
        stitched = sl.encode_windows(wave, self.vae, 20)
        self.assertEqual(stitched.shape[-1], whole.shape[-1])
        self.assertTrue(torch.allclose(stitched, whole, atol=1e-5))

    def test_disabled_passes_through(self):
        lat = self.latent()
        out, _ = nodes.H3SongLock().lock(lat, self.song, self.vae,
                                         enabled=False)
        self.assertIs(out, lat)

    def test_extend_from_unlocked_clip_without_sequence_says_why(self):
        lat = self.latent()
        audio, mask = obvpm_like_pin(torch.randn((1, 32, 2, 207)), 142, 65, 207)
        video = lat["samples"].tensors[0]
        lat = {"samples": self.nt.NestedTensor((video, audio)),
               "noise_mask": self.nt.NestedTensor(
                   (torch.ones((1, 1, 32, 4, 4)), mask))}
        pins = [{"place": "before", "audio_steps": 65,
                 "spec": {"source_path": "p/clip_00001.mp4",
                          "audio_start_step": 142}}]
        with self.assertRaisesRegex(ValueError, "sequence"):
            nodes.H3SongLock().lock(lat, self.song, self.vae, pins=pins)


@unittest.skipUnless(HAVE_OBVPM, "comfyui-obvpm-timeline not installed")
class Timeline(unittest.TestCase):
    def setUp(self):
        self._orig = nj.clip_headers
        heads = {"p/a.mp4": {"self_id": "A", "delivered_frames": 124,
                             "raw_frames": 124, "pinned_head_frames": 0},
                 "p/b.mp4": {"self_id": "B", "delivered_frames": 90,
                             "raw_frames": 90, "pinned_head_frames": 0}}
        nj.clip_headers = lambda clips: [dict(heads[c]) for c in clips]

    def tearDown(self):
        nj.clip_headers = self._orig

    def test_clips_and_gaps_on_the_song(self):
        lay = tl.layout("p/a.mp4\n~ 48\np/b.mp4", nj)
        self.assertEqual(lay["ticks"], [0, sl.frames_to_tick(172)])
        self.assertEqual(lay["end_frames"], 124 + 48 + 90)

    def test_a_cut_marker_shortens_the_clip(self):
        lay = tl.layout("p/a.mp4 @ ..100\np/b.mp4", nj)
        self.assertEqual(lay["ticks"][1], sl.frames_to_tick(100))
        self.assertEqual(lay["end_frames"], 190)

    def test_find_line_prefers_the_part(self):
        lay = {"lines": ["p/a.mp4 [id=aa11]", "p/a.mp4 [id=bb22]"]}
        self.assertEqual(tl.find_line(lay, "p/a.mp4", "bb22", nj), 1)
        self.assertEqual(tl.find_line(lay, "p/a.mp4", None, nj), 0)
        self.assertIsNone(tl.find_line(lay, "p/zz.mp4", None, nj))

    def test_obvpm_is_found_by_the_runtime_lookup(self):
        self.assertIs(tl.obvpm("nodes_joint"), nj)


if __name__ == "__main__":
    unittest.main()
