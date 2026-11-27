# H3 Song Lock (beta)

Make long MiniMax H3 music videos with perfect lip sync on ChanonDevs' [OBVPM timeline](https://github.com/chanon/comfyui-obvpm-timeline). Load one song, and every take plays the part of the song it sits over. Extends carry the music on by themselves, with no slicing by hand.

H3 makes picture and sound together. Without a lock, it treats your song as a reference and **regenerates** it, so the music drifts from take to take. The Song Lock writes your song into each take and holds it there, so the model only draws the picture, around your music.

**Contents**

- The **H3 Song Lock (beta)** node (this folder).
- [`example_workflows/MiniMax_H3_Music_Video_Song_Lock_beta.json`](example_workflows/MiniMax_H3_Music_Video_Song_Lock_beta.json): the music-video workflow, wired and ready.

## Install

1. Install the [dependencies](#dependencies) and make sure the OBVPM timeline pack sits in `custom_nodes/comfyui-obvpm-timeline` (its default folder name). The Song Lock reads the timeline through that pack.
2. Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI:

   ```
   cd ComfyUI/custom_nodes
   git clone https://github.com/TheBeast-Spec/minimax-h3-song-lock-comfyui comfyui-h3-songlock
   ```

3. Open the workflow: drag the JSON onto the canvas, or find it under **Templates** for this pack.

No extra Python packages are needed beyond what ComfyUI already ships (`torch`, `torchaudio`).

## Make a music video

1. Make your song (ElevenLabs, Suno or your own track) and load the **whole song** in **🎵 Song**.
2. Leave `song_start_seconds` at `0` so the timeline starts at the beginning of the song.
3. Pick your characters in **1 · Characters**. Make new ones in group **0 · New character**.
4. In **2 · Prompt & Seed**, write the first scene's prompt and name your project folder. Start at **0.7 megapixels** while you generate.
5. **Run.** Read the **Song lock report**: it says which part of the song the take plays.
6. Happy with the take? **Add to timeline**, then pin it and choose **Extend new**. Write the next scene's prompt and Run again. Repeat until the song is covered.
7. Join the clips, switch on **Upscale** and Run. Settings that worked well: window **2.0 s**, overlap **0.8 s**, refine amount **0.2**.

A tip that matters for lip sync: write each scene's lyrics and actions to match the part of the song it covers. Put kisses and other mouth-covering actions in instrumental gaps, never under a sung line.

## How a take finds its place in the song

| Take | How it's placed |
|---|---|
| Extend from a song-locked clip | Matches the overlap it holds from that clip against the song. Exact, on the same audio ticks the upscale uses. |
| First take of a chain (nothing pinned) | At the end of the timeline (default), or at a set song time. |
| Extend from a clip made before the lock | Where the timeline plays that clip. |

The song is encoded once per session in 20 s windows (about 2.5 GB of VRAM; a 4-minute song takes a few seconds) and cached.

## Wiring (for your own workflows)

`H3 MCtx Apply Pins` → **H3 Song Lock** → sampler `latent_image`

- `latent` ← Apply Pins `latent`
- `pins` ← Apply Pins `pins`
- `song` ← Load Audio (the whole song)
- `audio_vae` ← the H3 audio VAE (the same one Apply Pins uses)
- `sequence` ← Timeline `sequence`
- `report` → a Preview Any node

## Check it works

1. **First take:** the report says `plays the song from 0:00.00 to …`, and the take plays your song.
2. **Extend:** the report says `Placed by: matched … (error 0.0000x)`. In the Result Preview, the music runs straight through the join.
3. **Upscale:** listen at every join in the upscaled file.

## Known limits (beta)

- **Prepends and bridges** are placed from the clip they leave. If a bridge's two ends disagree with the song, the report says so; fix the bridge length.
- **Reordering** clips after you generate them breaks their sync. A take is locked to where it was made.
- **Song edges:** before the song starts or after it ends, the model makes its own sound (the report notes it). Set the last take's duration so it ends with the song.
- **Audio quality:** takes play the song after a pass through H3's audio VAE, so it's slightly softer than the original file. For the final cut you can lay the original song back over the upscaled video; the timing lines up.

Found a problem? Open an issue with the Song lock report text.

## Dependencies

Install missing nodes through ComfyUI Manager:

- [comfyui-obvpm-timeline](https://github.com/chanon/comfyui-obvpm-timeline), **0.1.4+** (required by the node).
- [comfyui-obvpm](https://github.com/chanon/comfyui-obvpm), **0.2.16+**.
- [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod), **0.2.7+** (RefMod characters and voices).
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), **1.5.0+**.
- [rgthree-comfy](https://github.com/rgthree/rgthree-comfy), **1.0.0+**.
- [ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo), **1.2.2+**.
- [ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3), **0.2.9+**.
- [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler).

Use a ComfyUI version that supports MiniMax H3 and nested subgraphs. Some packs belong to optional speed branches (turbo, Spectrum), but their nodes must be installed for the graph to open.

### Models

| Purpose | Filename |
|---|---|
| Diffusion model | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| Text/vision encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| Generation video VAE | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Upscale video VAE | `minimax_h3_video_vae_fp16.safetensors` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` |
| Live preview | `taeh3.safetensors` |
| Latent upscaler | `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` |
| Turbo LoRA (default `lightx2v` preset) | `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` |

Models: [Comfy-Org / MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). If a filename differs on your machine, pick your installed file in that node.

### Speed preset

Generation starts on the **`lightx2v`** preset (8 steps, sampler `res_multistep`) in **4 · Model & speed settings**. It needs the [lightx2v turbo LoRA](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors), placed directly in `models/loras` (not a subfolder). Leave the steps at 8. Without the LoRA, pick the `vanilla` preset instead: 20 steps, slower, no LoRA needed.

The **MiniMax-H3 Turbo LoRA (First)** node is only used by the `larryvrh` preset. If ComfyUI flags its file as missing, pick any LoRA you have there, or get [Larryvrh's turbo LoRA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora).

## Tests

```
python -s -m unittest discover -s tests -v
```

Run them from this folder with the Python that runs ComfyUI. The timeline tests are skipped if `comfyui-obvpm-timeline` isn't installed next to this pack.

## Credits and license

- OBVPM timeline and nodes: ChanonDevs, [chanon/comfyui-obvpm-timeline](https://github.com/chanon/comfyui-obvpm-timeline) and [chanon/comfyui-obvpm](https://github.com/chanon/comfyui-obvpm). The example workflow is adapted from it.
- RefMods: [Luisacaotica / ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod).
- Song Lock node and music-video workflow: Noncoder.

Licensed under GPL-3.0 (see [LICENSE](LICENSE)), the same license as ComfyUI and the OBVPM timeline it builds on. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [PRIVACY.md](PRIVACY.md). No model weights, media or personal project data are included.
