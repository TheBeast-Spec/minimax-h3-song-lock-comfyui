"""Where clips play on the obvpm timeline, in song ticks.

Reuses comfyui-obvpm-timeline's own readers (sequence parsing, the cut
derivation, lineage placement) so a clip lands on the ticks the upscale
gives it, not on a second opinion of where that is.
"""

import sys

PACK = "comfyui-obvpm-timeline"


def obvpm(sub):
    """A submodule of the loaded obvpm timeline pack, e.g. 'nodes_joint'.

    ComfyUI registers a pack under its folder path, so the module is
    found by the tail of its name rather than imported by a fixed one.
    """
    want = (PACK + "." + sub).lower()
    for name, mod in list(sys.modules.items()):
        flat = name.replace("\\", "/").lower()
        if flat.endswith("/" + want) or flat == want:
            return mod
    raise RuntimeError(
        "H3 Song Lock needs comfyui-obvpm-timeline (its %s module was not "
        "found among the loaded packs)." % sub)


def _norm(path):
    return str(path or "").replace("\\", "/").strip().lstrip("./")


def layout(sequence, nj=None):
    """The cut as the upscale lays it, in timeline frames and ticks.

    Returns {"lines", "headers", "ticks", "end_frames"}: per clip line,
    its sidecar header and the timeline tick its RAW frame 0 sits on
    (lineage-placed, as the upscale places it), plus the frame where the
    cut ends (empty space included).
    """
    nj = nj or obvpm("nodes_joint")
    fr = nj.fr
    items = nj.sequence_items(sequence)
    lines, derive, after_gap = [], [], False
    for kind, value in items:
        if kind == "gap":
            after_gap = True
            continue
        derive.append(bool(lines) and not after_gap)
        lines.append(value)
        after_gap = False
    if not lines:
        end = sum(v for k, v in items if k == "gap")
        return {"lines": [], "headers": [], "ticks": [], "end_frames": end}

    headers = nj.clip_headers([nj.clip_of_line(l) for l in lines])
    cuts = nj.shown_cuts(lines, headers, derive)

    # each clip's raw frame 0 by the cut, empty space included
    starts, t, i = [], 0, 0
    for kind, value in items:
        if kind == "gap":
            t += int(value)
            continue
        enter, exit_ = cuts[i]
        enter = int(enter or 0)
        h = headers[i]
        delivered = int(h.get("delivered_frames", 0) or 0)
        head = int(h.get("pinned_head_frames", 0) or 0)
        starts.append(t - enter - head)
        end = int(exit_) if exit_ is not None else delivered
        t += max(0, end - enter)
        i += 1

    # a pinned clip sits where its pin says (nodes_joint.raw_starts)
    ids = {h.get("self_id"): k for k, h in enumerate(headers)
           if h.get("self_id")}
    rel = [nj.timeline_pin(h, ids) for h in headers]
    for _ in range(len(headers)):
        moved = False
        for k, r in enumerate(rel):
            if r is None or r[0] == k:
                continue
            want = starts[r[0]] + r[1]
            if starts[k] != want:
                starts[k] = want
                moved = True
        if not moved:
            break

    ticks = nj.lineage_ticks(headers, [fr.audio_total(s) for s in starts])
    return {"lines": lines, "headers": headers, "ticks": list(ticks),
            "end_frames": t}


def find_line(lay, source_path, part=None, nj=None):
    """The index of the clip line a pin's source is, or None."""
    nj = nj or obvpm("nodes_joint")
    want = _norm(source_path)
    hits = [k for k, line in enumerate(lay["lines"])
            if _norm(nj.clip_of_line(line)) == want]
    if part:
        tagged = [k for k in hits if ("id=%s" % part) in lay["lines"][k]]
        if tagged:
            return tagged[0]
    return hits[0] if hits else None
