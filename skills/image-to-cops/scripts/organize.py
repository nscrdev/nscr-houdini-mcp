"""Lay out a Copernicus material network so a person can read it.

cops_lib tags every node it creates with the layer that made it (userData
`cops_section`), what made it (`cops_kind`), what the recipe used it for
(`cops_roles`: height, colour, tone, rough, spec, add) and which CONTROLS it
reads (`cops_ctls`). `organize(net)` turns those tags into this layout:

    CONTROLS box (top left)
    left column      one box per layer that changes height, in build order
    spine            HEIGHT STACK: the add_ nodes that sum each layer into the
                     height, each level with its layer, then height -> normal, AO
    middle column    one box per layer that only changes colour, roughness or specular
    right            BASE COLOR, ROUGHNESS, SPECULAR builders, then OUTPUTS
                     (OUT_ nulls, any ROP_ beside its OUT_, the preview)

It also names the OpenCL nodes after their layer and job (pores_mask,
add_pores, crazing_warp2) so no node reads as opencl37, colours nodes by
meaning and leaves a readme sticky. It moves, renames and boxes nodes only:
wiring and values are untouched, so the maps do not change.

Run it again any time: it clears its own boxes and stickies first.
    import organize; organize.organize(hou.node("/obj/.../Concrete_07"))
"""

# Box titles and node names are built from strings, as in cops_lib, so long
# lines and percent formatting are left as they are.
# ruff: noqa: E501, UP031

import json
import re

import hou

CHANNELS = ("_basecolor", "_roughness", "_specular")
SPECIAL = {
    "_controls": "CONTROLS",
    "_height": "HEIGHT STACK",
    "_basecolor": "BASE COLOR",
    "_roughness": "ROUGHNESS",
    "_specular": "SPECULAR",
    "_outputs": "OUTPUTS",
}
CH_NOTE = {
    "_basecolor": "base tone, colour layers, tone multipliers, then grade",
    "_roughness": "base value plus every mask's delta, then grade",
    "_specular": "base weight plus every mask's delta, then grade",
}
COL_HEIGHT = (0.42, 0.36, 0.30)
COL_SURFACE = (0.30, 0.36, 0.44)
COL_CHANNEL = (0.30, 0.40, 0.32)
COL_OUT = (0.25, 0.42, 0.25)
COL_CTL = (0.48, 0.44, 0.24)
COL_SPINE = (0.45, 0.30, 0.25)


def _ud(nd, key, default=None):
    v = nd.userData(key)
    return default if v is None else v


def _roles(nd):
    r = _ud(nd, "cops_roles", "")
    return [x for x in r.split(",") if x]


def _ctls(nd):
    c = _ud(nd, "cops_ctls", "")
    return [x for x in c.split(",") if x]


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "layer"


def _assign_untagged(net, nodes):
    """nodes made outside cops_lib inherit the section of what they feed."""
    sec = {n: _ud(n, "cops_section") for n in nodes}
    for _ in range(4):
        for n in nodes:
            if sec[n]:
                continue
            outs = [sec[o] for o in n.outputs() if o in sec and sec[o]]
            if outs:
                sec[n] = outs[0]
    for n in nodes:
        nm = n.name()
        if nm == "CONTROLS" or nm == "size_ref":
            sec[n] = "_controls"
        elif nm.startswith("OUT_") or nm.startswith("ROP_"):
            sec[n] = "_outputs"
        elif not sec[n]:
            sec[n] = "misc"
    return sec


def _split_inline(nodes, sec):
    """nodes a recipe made inline (not in a layer function) are grouped by wiring
    and named after the first control they read."""
    inline = [n for n in nodes if sec[n] == "_inline"]
    adds = [n for n in inline if "add" in _roles(n)]
    body = [n for n in inline if n not in adds]
    parent = {n: n for n in body}

    def find(a):
        while parent[a] is not a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for n in body:
        for i in n.inputs():
            if i in parent:
                parent[find(i)] = find(n)
    groups = {}
    for n in body:
        groups.setdefault(find(n), []).append(n)

    def mask_of(a):
        ins = [i for i in a.inputs() if i is not None and "height" in _roles(i)]
        return ins[0] if ins else None

    meta = {}
    taken = set(sec.values())
    unnamed = 0
    for grp in sorted(groups.values(), key=lambda g: min(int(_ud(x, "cops_i", 0)) for x in g)):
        mine = [a for a in adds if mask_of(a) in grp]
        ctls = [c for x in grp + mine for c in _ctls(x)]
        if not ctls:
            unnamed += 1
        key = ctls[0] if ctls else "detail_%d" % unnamed
        while key in taken or key in meta:
            key += "_b"
        for x in grp + mine:
            sec[x] = key
        meta[key] = {"title": key.replace("_", " "), "doc": "added directly in the recipe"}
    for a in adds:
        if sec[a] == "_inline":
            sec[a] = "misc"
    return meta


def organize(net, readme=True):
    nodes = list(net.children())
    if not any(_ud(n, "cops_section") for n in nodes):
        net.layoutChildren()
        return False
    meta = json.loads(net.userData("cops_sections") or "{}")
    sec = _assign_untagged(net, nodes)
    meta.update(_split_inline(nodes, sec))
    order = {n: int(_ud(n, "cops_i", 0)) for n in nodes}
    nodes.sort(key=lambda n: order[n])

    for b in list(net.networkBoxes()):
        net.deleteNetworkBox(b)
    for s in list(net.stickyNotes()):
        net.deleteStickyNote(s)

    # ---------------------------------------------------------------- names
    used = {n.name() for n in nodes}

    def rename(n, want):
        want = _slug(want)
        if n.name() == want:
            return
        cand, k = want, 2
        while cand in used:
            cand = "%s%d" % (want, k)
            k += 1
        used.discard(n.name())
        n.setName(cand)
        used.add(cand)

    for n in nodes:
        if n.type().name() != "opencl" or not re.match(r"opencl\d*$", n.name()):
            continue
        s = sec[n].lstrip("_")
        roles = _roles(n)
        if "add" in roles:
            rename(n, "add_" + s)
        elif len(set(roles)) > 1:
            rename(n, s + "_mask")
        elif roles:
            rename(n, s + "_" + roles[0])
        else:
            kind = _ud(n, "cops_kind", "op")
            rename(n, s + "_" + ("step" if kind in ("op", "x", "cl", "rgb") else kind))

    # --------------------------------------------------------------- groups
    by_sec = {}
    for n in nodes:
        if "add" in _roles(n):
            continue  # add nodes live on the spine
        by_sec.setdefault(sec[n], []).append(n)
    adds = [n for n in nodes if "add" in _roles(n)]
    layers = [
        k for k in dict.fromkeys(sec[n] for n in nodes) if not k.startswith("_") and k in by_sec
    ]
    height_layers = [
        k for k in layers if any("height" in _roles(n) for n in by_sec[k]) or k == layers[0]
    ]
    surface_layers = [k for k in layers if k not in height_layers]

    w, h = net.node("CONTROLS").size() if net.node("CONTROLS") else (1.8, 2.3)
    for n in nodes:
        if n.type().name() == "opencl":
            w, h = n.size()
            break
    DX, DY, GAP = (w + 1.6) * 1.6, h + 0.9, 2.2
    MAXROWS = 6

    def depth_cols(group):
        inset = set(group)
        depth = {}

        def d(n):
            if n not in depth:
                depth[n] = 0
                ins = [i for i in n.inputs() if i in inset]
                depth[n] = 1 + max(d(i) for i in ins) if ins else 0
            return depth[n]

        cols = {}
        for n in group:
            cols.setdefault(d(n), []).append(n)
        out = []
        for k in sorted(cols):  # wrap tall columns so a box stays roughly square
            c = cols[k]
            out += [c[i : i + MAXROWS] for i in range(0, len(c), MAXROWS)]
        return out

    def place(cols, ox, oy):
        bottom = oy
        for i, col in enumerate(cols):
            for j, n in enumerate(col):
                yy = oy - j * DY
                n.setPosition(hou.Vector2(ox + i * DX, yy))
                bottom = min(bottom, yy)
        return bottom

    def ctl_list(group):
        out = []
        for n in group:
            for c in _ctls(n):
                if c not in out:
                    out.append(c)
        return out

    def box(key, title, group, rgb):
        b = net.createNetworkBox("box_" + _slug(key))
        b.setComment(title)
        for n in group:
            b.addNode(n)
        b.fitAroundContents()
        b.setColor(hou.Color(rgb))
        return b

    def title(k, idx):
        m = meta.get(k, {})
        t = "%02d %s" % (idx, m.get("title", k.replace("_", " ")).upper())
        doc = m.get("doc", "")
        c = ctl_list(by_sec[k] + [a for a in adds if sec[a] == k])
        tail = (" (" + ", ".join(c) + ")") if c else ""
        return t + ("  |  " + doc if doc else "") + tail

    # ------------------------------------------------------------- controls
    y = 0.0
    ctl_nodes = by_sec.get("_controls", [])
    place([[n] for n in ctl_nodes], 0.0, y)
    if ctl_nodes:
        box(
            "controls",
            "CONTROLS  |  every control a person should touch lives on the CONTROLS null",
            ctl_nodes,
            COL_CTL,
        )
    top = y - DY - GAP * 1.5

    # --------------------------------------------- left: layers with height
    SPINE = 7 * DX
    idx = 1
    y = top
    for k in height_layers:
        bottom = place(depth_cols(by_sec[k]), 0.0, y)
        right = max(n.position()[0] for n in by_sec[k])
        SPINE = max(SPINE, right + DX * 1.5)
        box(k, title(k, idx), by_sec[k], COL_HEIGHT)
        idx += 1
        y = bottom - DY - GAP

    # ---------------------------------------------------------------- spine
    sy = None
    for a in adds:
        masks = [i for i in a.inputs() if i is not None and "height" in _roles(i)]
        want = masks[0].position()[1] if masks and masks[0].position()[1] <= top else top
        if sy is not None:
            want = min(want, sy - DY)
        a.setPosition(hou.Vector2(SPINE, want))
        sy = want
    hs = by_sec.get("_height", [])
    hy = (sy if sy is not None else y) - DY * 1.5
    # one column, so the stack never grows into the middle column
    hbottom = place([hs], SPINE, hy) if hs else hy
    if adds or hs:
        box(
            "height_stack",
            "HEIGHT STACK  |  each layer's height is added in, top to bottom, then turned into normal and AO",
            adds + hs,
            COL_SPINE,
        )

    # ------------------------------------------- middle: surface-only layers
    MX = SPINE + DX * 2.5
    my = top
    mid_right = MX + DX
    for k in surface_layers:
        bottom = place(depth_cols(by_sec[k]), MX, my)
        mid_right = max(mid_right, max(n.position()[0] for n in by_sec[k]))
        box(k, title(k, idx), by_sec[k], COL_SURFACE)
        idx += 1
        my = bottom - DY - GAP

    # ------------------------------------------------- right: channels, outs
    RX = mid_right + DX * 1.8
    ry = top
    for k in CHANNELS:
        grp = by_sec.get(k, [])
        if not grp:
            continue
        chain = [n for col in depth_cols(grp) for n in col]
        for j, n in enumerate(chain):
            n.setPosition(hou.Vector2(RX, ry - j * DY))
        c = ctl_list(grp)
        box(
            k,
            "%s  |  %s%s" % (SPECIAL[k], CH_NOTE[k], (" (" + ", ".join(c) + ")") if c else ""),
            grp,
            COL_CHANNEL,
        )
        ry = ry - (len(chain) - 1) * DY - DY - GAP
    OX = RX + DX * 1.3
    outs = by_sec.get("_outputs", [])
    placed = []
    low = min(hbottom, ry)
    for n in outs:
        nm = n.name()
        if not nm.startswith("OUT_") or nm == "OUT_preview":
            continue
        src = n.inputs()[0] if n.inputs() else None
        yy = src.position()[1] if src is not None else low
        while any(abs(yy - p) < DY * 0.9 for p in placed):
            yy -= DY
        placed.append(yy)
        n.setPosition(hou.Vector2(OX, yy))
        rop = net.node("ROP_" + nm[4:])
        if rop is not None:
            rop.setPosition(hou.Vector2(OX + DX, yy))
    low = min([low] + placed)
    pv = net.node("OUT_preview")
    if pv is not None:
        src = pv.inputs()[0] if pv.inputs() else None
        if src is not None and src in outs:
            src.setPosition(hou.Vector2(OX, low - 1.5 * DY))
        pv.setPosition(hou.Vector2(OX, low - 2.5 * DY))
    if outs:
        box(
            "outputs",
            "OUTPUTS  |  read from the OUT_ nulls; anything behind them is free to change",
            outs,
            COL_OUT,
        )

    # --------------------------------------------------------------- colour
    for n in nodes:
        nm = n.name()
        if nm.startswith("OUT_"):
            n.setColor(hou.Color(0.3, 0.75, 0.3))
        elif nm == "CONTROLS":
            n.setColor(hou.Color(1.0, 0.85, 0.2))
        elif nm == "size_ref":
            n.setColor(hou.Color(0.35, 0.55, 0.9))
        elif "add" in _roles(n) or nm == "height_mm":
            n.setColor(hou.Color(0.85, 0.55, 0.35))
        elif _roles(n):
            n.setColor(hou.Color(0.75, 0.75, 0.75))

    if readme:
        st = net.createStickyNote("readme")
        st.setText(
            "HOW THIS READS\n"
            "Left: layers that change height, in build order; each ends in a mask.\n"
            "Spine (orange add_ nodes): each mask is summed into the height, then normal and AO.\n"
            "Middle: layers that change only colour, roughness or specular.\n"
            "Right: BASE COLOR / ROUGHNESS / SPECULAR builders, then OUT_ nulls.\n"
            "Controls: the CONTROLS null, top left. Box titles name the controls each layer reads."
        )
        st.setPosition(hou.Vector2(MX, 3.2))
        st.setSize(hou.Vector2(16, 3.8))
    return True
