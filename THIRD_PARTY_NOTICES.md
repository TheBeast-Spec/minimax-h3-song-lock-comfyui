# Third-party notices

## OBVPM timeline (ChanonDevs)

- Project: https://github.com/chanon/comfyui-obvpm-timeline
- Supporting nodes: https://github.com/chanon/comfyui-obvpm
- License: GNU General Public License, version 3.

The H3 Song Lock node does not bundle OBVPM code. At run time it calls the installed `comfyui-obvpm-timeline` pack's own timeline readers (sequence parsing, cut derivation, lineage placement) so a take lands on the same audio ticks the upscale gives it.

`example_workflows/MiniMax_H3_Music_Video_Song_Lock_beta.json` is adapted from ChanonDevs' OBVPM timeline workflow. Noncoder's changes: RefMod character loading, the character and voice makers, the H3 Song Lock node and its report, and the public-release cleanup (private prompts, clips, paths, preview and session state removed; generic starting values; portable model filenames; subgraph identifiers regenerated consistently). It is distributed under GPL-3.0.

## Other packs

RefMod nodes are provided by Luisacaotica's [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod). The workflow also uses nodes from ComfyUI-KJNodes, rgthree-comfy, ComfyUI-MiniMax-H3-Turbo, ComfyUI-Spectrum-MiniMax-H3 and Comfyui_Minimax_h3_latent_Upscaler. None of their code or any model weights are bundled here; their own licenses apply.
