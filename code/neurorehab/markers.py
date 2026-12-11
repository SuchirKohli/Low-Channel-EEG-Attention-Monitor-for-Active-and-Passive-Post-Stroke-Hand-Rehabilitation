"""Single source of truth for the event-marker scheme shared by the stimulus
program (acquisition/paradigm.py) and the analysis loaders.

Two parallel encodings are emitted for every event:
  * an LSL string marker   e.g.  "go/AF/b03/t2"
  * an 8-bit TTL code      e.g.  22   (condition base 20 + event offset 2)
so the data can be analysed whether the lab records via LabRecorder (XDF) or
via the amplifier vendor's software with hardware triggers (e.g. BrainVision).
"""

COND_BASE = {"REST": 10, "AF": 20, "AD": 30, "PA": 40, "PD": 50}
EVENT_OFFSET = {
    "block_start": 0,
    "fixation": 1,
    "go": 2,        # visual pacing ring starts / movement should start
    "stop": 3,      # end of the 3 s movement window
    "iti": 4,       # post-movement rest (PMBR window)
    "block_end": 9,
}
SESSION_CODES = {
    "session_start": 1, "baseline_start": 2, "baseline_end": 3,
    "mvc_start": 4, "mvc_end": 5, "report": 6, "pause": 7, "session_end": 8,
    "practice_start": 100, "practice_end": 101,
}


def make_marker(event, cond=None, block=None, trial=None, extra=None):
    parts = [event]
    if cond is not None:
        parts.append(cond)
    if block is not None:
        parts.append(f"b{block:02d}")
    if trial is not None:
        parts.append(f"t{trial}")
    if extra is not None:
        parts.append(str(extra))
    return "/".join(parts)


def ttl_code(event, cond=None):
    if cond is None:
        return SESSION_CODES[event]
    return COND_BASE[cond] + EVENT_OFFSET[event]


def parse_marker(s):
    """'go/AF/b03/t2' -> dict(event='go', cond='AF', block=3, trial=2)."""
    p = s.split("/")
    d = {"event": p[0], "cond": None, "block": None, "trial": None,
         "extra": None}
    for x in p[1:]:
        if x in COND_BASE:
            d["cond"] = x
        elif x.startswith("b") and x[1:].isdigit():
            d["block"] = int(x[1:])
        elif x.startswith("t") and x[1:].isdigit():
            d["trial"] = int(x[1:])
        else:
            d["extra"] = x
    return d


def decode_ttl(code):
    """Inverse of ttl_code for hardware-trigger recordings."""
    for ev, c in SESSION_CODES.items():
        if c == code:
            return {"event": ev, "cond": None}
    base = (code // 10) * 10
    off = code - base
    cond = {v: k for k, v in COND_BASE.items()}.get(base)
    ev = {v: k for k, v in EVENT_OFFSET.items()}.get(off)
    if cond and ev:
        return {"event": ev, "cond": cond}
    return {"event": f"unknown_{code}", "cond": None}
