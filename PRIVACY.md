# Public release privacy

This repository holds the node's source code, its tests, one cleaned workflow, documentation and the license. No media, model weights or generated results are included.

## Removed from the workflow

- Scene prompts, project and folder names.
- Timeline clip paths, pin state and the pending upscale switch.
- Selected RefMod characters (all eight slots start at `(none)`).
- Picture, voice-clip and song filenames (all loaders start empty).
- Character and voice maker names (now `my_character_v1` and `my_voice_v1`, saving off).
- A hidden duplicate copy of every widget value that ComfyUI stores alongside the visible one.
- Workflow and tool-session identifiers, preview settings and other session metadata.
- Local model subfolder prefixes (model fields hold plain public filenames).

Kept: the graph and its wiring, all generation and upscale settings, the layout, three generic how-to notes and public model download links. Subgraph identifiers are regenerated consistently, because the nested graph needs them.

## Checks before publishing

- Every string in the workflow, including JSON stored inside strings, is scanned for local paths, user and project names, media filenames, email addresses and credential patterns.
- Node ids, types, links, positions and every widget are compared with the source; only the planned edits above differ.
- The source files are scanned for the same patterns.

The workflow has been checked structurally. It has not been run as a fresh generation after cleaning; you supply your own song, pictures and installed models.
