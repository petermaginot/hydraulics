"""Child-process worker for compressible_flow._trace_envelope_isolated.

Traces one CoolProp phase envelope in a separate process, so the parent can
kill it if CoolProp never returns.  On CoolProp 8.0.0 and 8.1.0 the HEOS tracer runs
indefinitely for some ordinary pipeline gases (improvements.md item 40), and
a call stuck inside CoolProp's C++ code cannot be interrupted from Python in
the same process.

Protocol (one job per process):
  1. Import CoolProp, then print "ready".  The parent starts its timeout only
     after this line, so the ~2 s import is not counted against the trace.
  2. Read one JSON job from stdin: {"backend": "HEOS" | "PR",
     "names": "Methane&Ethane&...", "x": [mole fractions]}.
  3. Print one JSON line: {"ok": true, "T": [...], "p": [...]} or
     {"ok": false, "error": "..."}.

Run as a script by path, not through multiprocessing: on Windows,
multiprocessing's spawn start method re-imports the caller's __main__ module,
which would re-run any user script that lacks an `if __name__ == "__main__":`
guard.  This file imports only json, sys and CoolProp.
"""
import json
import sys

from CoolProp.CoolProp import AbstractState

print("ready", flush=True)
job = json.loads(sys.stdin.read())
try:
    AS = AbstractState(job["backend"], job["names"])
    AS.set_mole_fractions(job["x"])
    AS.build_phase_envelope("")
    PE = AS.get_phase_envelope_data()
    result = {"ok": True, "T": [float(t) for t in PE.T], "p": [float(p) for p in PE.p]}
except Exception as exc:   # CoolProp raises ValueError; report anything
    result = {"ok": False, "error": str(exc)[:300]}
print(json.dumps(result), flush=True)
