#!/usr/bin/env python
"""Lattice-estimator runs for every LWE instance of zkProbes (modulus q = p = 2^64 - 2^32 + 1).

Needs SageMath and a checkout of https://github.com/malb/lattice-estimator (neither is
available on the development machine; on the GPU pod they were installed with
micromamba, see bench/params_128.md).  Run it with Sage's Python:

    SAGE="micromamba run -n sage python"
    $SAGE scripts/estimate_lwe.py batch --estimator /path/to/lattice-estimator \
          --groups a,b,c,d,demo --skip bkw --workers 8 --out scan.json
    $SAGE scripts/estimate_lwe.py batch --estimator ... --groups sets --workers 3 --out sets.json
    $SAGE scripts/estimate_lwe.py one --estimator ... --spec '{"n": 1024, "secret": "binary",
          "error": {"kind": "gauss", "log2_sigma": 41}, "m": null}'
    python3 scripts/estimate_lwe.py table scan.json                  # no Sage needed

(`batch` resumes: instances already in the output file are skipped.  bench/params_128.json
is the merge of these runs; the scans a to d and demo were run with `--skip bkw`, the group
`sets` with every attack.  One instance takes 1 to 20 minutes on one core.)

What is run for each instance.  The attacks are exactly the ones `LWE.estimate` runs at
the estimator commit used (arora-gb, bkw, usvp, bdd, bdd_hybrid, bdd_mitm_hybrid, dual,
dual_hybrid = the MATZOV dual attack), with the estimator's default cost model
(RC.MATZOV) and shape model (GSA), plus two attacks `LWE.estimate` no longer runs by
default: the Espitau-Joux-Kharchenko dual hybrid without and with meet-in-the-middle
("dual_hybrid_ejk", "dual_mitm_hybrid").  They are called one by one (not through
`LWE.estimate`) only so that each can be timed and given a time limit; the functions and
their arguments are copied from `estimator/lwe.py`.  `LWE.estimate.rough` (core-SVP,
0.292 beta) is recorded next to them for comparison with the literature.

Instances (see `specs_for_group`):
  a     probe ciphertexts (zkprobe/lwe.py): ternary secret (uniform on {-1,0,1}),
        rounded Gaussian error, unlimited samples.
  b     small key of the sign bootstrap (zkprobe/threshold/tfhe.py): binary secret
        (uniform on {0,1}), Gaussian error; this is the key-switching key instance.
  c     ring key of the bootstrapping key, treated as plain LWE of dimension N: binary
        secret, Gaussian error.
  d     dimension n, binary (resp. ternary) secret AND error, m = n samples: the
        instance behind re-randomising with a small combination of public encryptions
        of zero.
  demo  the three demo instances of the repository, for the record.
  sets  the instances of the named 128-bit presets (sec128 = sec128_fast, sec128_lean),
        with the number of samples the keys really contain as well as unlimited samples.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

Q = (1 << 64) - (1 << 32) + 1
ARORA_GB_LIMIT = 240          # seconds, see run_one


# --------------------------------------------------------------------------- instances

def _gauss(n, secret, log2_sigma, group, m=None, note=""):
    return {"group": group, "n": n, "secret": secret,
            "error": {"kind": "gauss", "log2_sigma": log2_sigma}, "m": m, "note": note}


def specs_for_group(group):
    out = []
    if group == "a":
        base = [math.log2(3.2), 10, 13, 14, 17, 20]
        extra = {1024: [32, 36, 38, 40, 42], 1536: [24, 26, 28, 30], 2048: [12, 15, 16]}
        for n in (2560, 2048, 3072, 1536, 1024):      # most relevant first (run order only)
            for s in base + extra.get(n, []):
                out.append(_gauss(n, "ternary", s, "a"))
    elif group == "b":
        for n in (1024, 742, 800, 850, 900, 700, 630):  # most relevant first (run order only)
            c = int(round(66 - 0.0262 * n))
            for s in range(c - 2, c + 6):
                out.append(_gauss(n, "binary", s, "b"))
    elif group == "c":
        for n, lo, hi in ((1024, 38, 45), (2048, 11, 19)):
            for s in range(lo, hi + 1):
                out.append(_gauss(n, "binary", s, "c"))
    elif group == "d":
        for n in (1024, 2048, 2560, 3072, 4096):
            for kind in ("binary", "ternary"):
                out.append({"group": "d", "n": n, "secret": kind, "error": {"kind": kind},
                            "m": n, "note": "m = n samples"})
    elif group == "demo":
        out.append(_gauss(1024, "ternary", math.log2(3.2), "demo", note="demo probe LWE"))
        out.append(_gauss(512, "binary", 36, "demo", note="demo small key / KSK"))
        out.append(_gauss(1024, "binary", 38, "demo", note="demo ring key / BSK"))
    elif group == "sets":
        # filled from the presets appended to zkprobe/threshold/params.py; kept here as
        # explicit numbers so that this script has no dependency on the package.
        for tag, n, ls, n_s, lks, N, lbsk, ksl, bl in SETS:
            out.append(_gauss(n, "ternary", ls, "sets", note=tag + ": probe LWE, unlimited samples"))
            out.append(_gauss(n, "ternary", ls, "sets", m=4096,
                              note=tag + ": probe LWE, m = 4096 (one probe of dimension d = 4096)"))
            out.append(_gauss(n_s, "binary", lks, "sets", note=tag + ": small key, unlimited samples"))
            out.append(_gauss(n_s, "binary", lks, "sets", m=n * ksl,
                              note=tag + ": small key, m = n * ks_levels (the key-switching key)"))
            out.append(_gauss(N, "binary", lbsk, "sets", note=tag + ": ring key, unlimited samples"))
            out.append(_gauss(N, "binary", lbsk, "sets", m=n_s * 2 * bl * N,
                              note=tag + ": ring key, m = n_s * 2 * bsk_levels * N (the bootstrapping key)"))
    else:
        raise SystemExit("unknown group %r" % group)
    seen = {}
    for s in out:
        s["id"] = spec_id(s)
        if s["id"] in seen:                       # same instance in two sets: merge the notes
            seen[s["id"]]["note"] += " | " + s["note"]
        else:
            seen[s["id"]] = s
    return list(seen.values())


# (tag, n, log2 sigma, n_s, log2 sigma_ks, N, log2 sigma_bsk, ks_levels, bsk_levels): the
# presets of zkprobe/threshold/params.py ("sec128_fast" has the instances of "sec128").
SETS = [("sec128", 2560, math.log2(3.2), 1024, 42, 2048, 22, 16, 8),
        ("sec128_lean", 2560, math.log2(3.2), 1024, 42, 1024, 41, 16, 11)]


def spec_id(s):
    e = s["error"]
    es = ("g%.3f" % e["log2_sigma"]) if e["kind"] == "gauss" else e["kind"]
    m = "inf" if s.get("m") is None else str(s["m"])
    return "%s:n%d:%s:%s:m%s" % (s["group"], s["n"], s["secret"], es, m)


# --------------------------------------------------------------------------- one instance

def _num(v):
    """Sage number -> JSON value (log2 for big numbers is done by the caller)."""
    from sage.all import oo
    if v is oo or v == oo:
        return "inf"
    if isinstance(v, bool):
        return v
    try:
        f = float(v)
    except Exception:
        return str(v)
    if math.isinf(f) or math.isnan(f):
        return "inf"
    if f == int(f) and abs(f) < 2 ** 53:
        return int(f)
    return f


def _cost_to_json(cost):
    from sage.all import oo, log
    out = {"repr": repr(cost)}
    for k, v in dict(cost).items():
        if k == "problem":
            continue
        key = {"β": "beta", "δ": "delta", "η": "eta", "ζ": "zeta", "↻": "repetitions",
               "β'": "beta_prime", "ℓ": "ell"}.get(k, k)
        if k in ("rop", "red", "svp", "mem", "guess", "m") or (k == "repetitions"):
            if v == oo:
                out["log2_" + key] = "inf"
            else:
                try:
                    lv = float(log(v, 2)) if v > 0 else None
                    out["log2_" + key] = "inf" if (lv is not None and math.isinf(lv)) else lv
                except Exception:
                    out["log2_" + key] = None
            if k == "m":
                out["m"] = _num(v)
        else:
            out[key] = _num(v)
    return out


def run_one(spec, estimator_path, timeout, skip=()):
    sys.path.insert(0, estimator_path)
    from functools import partial
    from sage.all import oo, alarm, cancel_alarm
    from cysignals.alarm import AlarmInterrupt
    from estimator import LWE, ND
    from estimator.lwe_dual import dual_hybrid as dual_hybrid_ejk
    from estimator.conf import red_cost_model, red_shape_model

    def dist(kind):
        if kind == "binary":
            return ND.Uniform(0, 1)
        if kind == "ternary":
            return ND.Uniform(-1, 1)
        raise ValueError(kind)

    Xs = dist(spec["secret"])
    e = spec["error"]
    if e["kind"] == "gauss":
        # the code rounds a continuous Gaussian of standard deviation sigma
        Xe = ND.DiscreteGaussian(math.sqrt(4.0 ** e["log2_sigma"] + 1.0 / 12))
    else:
        Xe = dist(e["kind"])
    m = oo if spec.get("m") is None else int(spec["m"])
    params = LWE.Parameters(n=int(spec["n"]), q=Q, Xs=Xs, Xe=Xe, m=m)
    norm = params.normalize()

    # copy of the table in estimator/lwe.py (Estimate.__call__), plus two extra attacks
    algos = [
        ("arora-gb", LWE.guess_composition(LWE.arora_gb)),
        ("bkw", LWE.coded_bkw),
        ("usvp", partial(LWE.primal_usvp, red_cost_model=red_cost_model, red_shape_model=red_shape_model)),
        ("bdd", partial(LWE.primal_bdd, red_cost_model=red_cost_model, red_shape_model=red_shape_model)),
        ("bdd_hybrid", partial(LWE.primal_hybrid, mitm=False, babai=False,
                               red_cost_model=red_cost_model, red_shape_model=red_shape_model)),
        ("bdd_mitm_hybrid", partial(LWE.primal_hybrid, mitm=True, babai=True,
                                    red_cost_model=red_cost_model, red_shape_model=red_shape_model)),
        ("dual", partial(LWE.dual, red_cost_model=red_cost_model)),
        ("dual_hybrid", partial(LWE.dual_hybrid, red_cost_model=red_cost_model)),
        ("dual_hybrid_ejk", partial(dual_hybrid_ejk, red_cost_model=red_cost_model)),
        ("dual_mitm_hybrid", partial(dual_hybrid_ejk, red_cost_model=red_cost_model,
                                     mitm_optimization=True)),
    ]
    res = dict(spec)
    res["q"] = str(Q)
    res["params_repr"] = repr(params)
    res["normalized_repr"] = repr(norm)
    res["attacks"] = {}
    t_all = time.time()
    for name, f in algos:
        if name in skip:
            res["attacks"][name] = {"status": "skipped"}
            continue
        t0 = time.time()
        # Arora-GB on a Gaussian error of small width (sigma = 3.2) spends minutes to
        # hours computing a degree of regularity and then reports an infinite cost
        # (it does at n = 1024, in 84 s); it gets a shorter limit.
        limit = min(timeout, ARORA_GB_LIMIT) if name == "arora-gb" else timeout
        try:
            alarm(limit)
            try:
                cost = f(norm)
            finally:
                cancel_alarm()
            a = _cost_to_json(cost)
            a["status"] = "ok"
        except AlarmInterrupt:
            a = {"status": "timeout after %d s" % limit}
        except Exception as exc:              # the estimator raises for inapplicable attacks
            a = {"status": "error: %s: %s" % (type(exc).__name__, str(exc)[:200])}
        a["seconds"] = round(time.time() - t0, 1)
        res["attacks"][name] = a
    # core-SVP figures (usvp and MATZOV dual under RC.ADPS16), as LWE.estimate.rough
    try:
        alarm(timeout)
        try:
            rough = LWE.estimate.rough(params, quiet=True)
        finally:
            cancel_alarm()
        res["rough"] = {k: _cost_to_json(v) for k, v in rough.items()}
    except AlarmInterrupt:
        res["rough"] = {"status": "timeout"}
    except Exception as exc:
        res["rough"] = {"status": "error: %s" % exc}
    res["seconds"] = round(time.time() - t_all, 1)
    summarise(res)
    return res


def summarise(res):
    best, best_name, incomplete = None, None, []
    for name, a in res["attacks"].items():
        if a.get("status") != "ok":
            if a.get("status") != "skipped":
                incomplete.append(name + " (" + a.get("status", "?") + ")")
            continue
        v = a.get("log2_rop")
        if v in (None, "inf"):
            continue
        if best is None or v < best:
            best, best_name = v, name
    res["best_attack"] = best_name
    res["best_log2_rop"] = best
    res["incomplete"] = incomplete
    r = res.get("rough", {})
    vals = [a["log2_rop"] for a in r.values()
            if isinstance(a, dict) and isinstance(a.get("log2_rop"), float)]
    res["rough_log2_rop"] = min(vals) if vals else None


# --------------------------------------------------------------------------- batch driver

def versions(estimator_path):
    out = {}
    try:
        out["estimator_commit"] = subprocess.run(
            ["git", "-C", estimator_path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        out["estimator_commit_date"] = subprocess.run(
            ["git", "-C", estimator_path, "log", "-1", "--format=%cd"], capture_output=True, text=True).stdout.strip()
    except Exception as exc:
        out["estimator_commit"] = "unknown (%s)" % exc
    try:
        from sage.version import version, date
        out["sage"] = "SageMath %s (%s)" % (version, date)
    except Exception as exc:
        out["sage"] = "unknown (%s)" % exc
    out["python"] = sys.version.split()[0]
    return out


def batch(args):
    specs = []
    for g in args.groups.split(","):
        specs.extend(specs_for_group(g.strip()))
    done = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            old = json.load(fh)
        for r in old.get("instances", []):
            if not r.get("incomplete") or not args.retry_incomplete:
                done[r["id"]] = r
    todo = [s for s in specs if s["id"] not in done]
    if args.reverse:
        todo.reverse()
    print("%d instances, %d already in %s, %d to run" % (len(specs), len(specs) - len(todo), args.out, len(todo)),
          flush=True)
    meta = versions(args.estimator)
    meta.update({"q": str(Q), "red_cost_model": "RC.MATZOV (estimator default)", "red_shape_model": "GSA",
                 "attack_timeout_s": args.timeout})

    def work(spec):
        cmd = [sys.executable, os.path.abspath(__file__), "one", "--estimator", args.estimator,
               "--timeout", str(args.timeout), "--spec", json.dumps(spec)]
        if args.skip:
            cmd += ["--skip", args.skip]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        if not line:
            r = dict(spec)
            r.update({"attacks": {}, "incomplete": ["process failed: " + p.stderr[-300:]],
                      "best_log2_rop": None, "best_attack": None, "rough_log2_rop": None})
            return r
        return json.loads(line[-1][7:])

    def save():
        allr = dict(done)
        keep = list(allr.values())
        if os.path.exists(args.out):               # keep instances of groups not run now
            with open(args.out) as fh:
                for r in json.load(fh).get("instances", []):
                    if r["id"] not in allr:
                        keep.append(r)
        keep.sort(key=lambda r: (r["group"], r["n"], r["secret"], r["error"].get("log2_sigma", 0), str(r.get("m"))))
        tmp = args.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"meta": meta, "instances": keep}, fh, indent=1)
        os.replace(tmp, args.out)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(work, todo)):
            done[r["id"]] = r
            print("[%d/%d] %-44s best %-17s 2^%s  rough 2^%s  %s s %s" % (
                i + 1, len(todo), r["id"], r.get("best_attack"),
                ("%.1f" % r["best_log2_rop"]) if r.get("best_log2_rop") else "?",
                ("%.1f" % r["rough_log2_rop"]) if r.get("rough_log2_rop") else "?",
                r.get("seconds"), ("INCOMPLETE " + "; ".join(r["incomplete"])) if r.get("incomplete") else ""),
                flush=True)
            if (i + 1) % 8 == 0:
                save()
    save()
    print("wrote", args.out)


# --------------------------------------------------------------------------- tables

def table(path):
    with open(path) as fh:
        data = json.load(fh)
    names = ["usvp", "bdd", "bdd_hybrid", "bdd_mitm_hybrid", "dual", "dual_hybrid", "dual_hybrid_ejk",
             "dual_mitm_hybrid", "bkw", "arora-gb"]
    print("| group | n | secret | error | m | best attack | log2 rop | beta | d | "
          + " | ".join(names) + " | rough (core-SVP) | incomplete |")
    print("|" + "---|" * (11 + len(names)))
    for r in data["instances"]:
        e = r["error"]
        es = ("sigma 2^%.2f" % e["log2_sigma"]) if e["kind"] == "gauss" else e["kind"]
        at = r.get("attacks", {})
        cols = []
        for nm in names:
            a = at.get(nm, {})
            v = a.get("log2_rop")
            cols.append(("%.1f" % v) if isinstance(v, float) else ("inf" if v == "inf" else
                        ("-" if a.get("status", "").startswith(("skip", "error")) or not a else "t/o")))
        b = at.get(r.get("best_attack") or "", {})
        print("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["group"], r["n"], r["secret"], es, "inf" if r.get("m") is None else r["m"],
            r.get("best_attack"), ("%.1f" % r["best_log2_rop"]) if r.get("best_log2_rop") else "?",
            b.get("beta", "-"), b.get("d", "-"), " | ".join(cols),
            ("%.1f" % r["rough_log2_rop"]) if r.get("rough_log2_rop") else "?",
            "; ".join(r.get("incomplete", [])) or ""))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--estimator", required=True)
    b.add_argument("--groups", default="a,b,c,d,demo")
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--timeout", type=int, default=1800, help="seconds per attack")
    b.add_argument("--skip", default="", help="comma separated attack names to skip")
    b.add_argument("--retry-incomplete", action="store_true")
    b.add_argument("--reverse", action="store_true", help="run the instances in reverse order "
                   "(to share a group between two drivers writing to different files)")
    b.add_argument("--out", default="bench/params_128.json")
    b.add_argument("--sets", default="", help="JSON list overriding SETS (group 'sets')")
    o = sub.add_parser("one")
    o.add_argument("--estimator", required=True)
    o.add_argument("--spec", required=True)
    o.add_argument("--timeout", type=int, default=1800)
    o.add_argument("--skip", default="")
    t = sub.add_parser("table")
    t.add_argument("path")
    args = ap.parse_args()
    if args.cmd == "table":
        table(args.path)
    elif args.cmd == "one":
        spec = json.loads(args.spec)
        spec.setdefault("group", "adhoc")
        spec.setdefault("id", spec_id(spec))
        res = run_one(spec, args.estimator, args.timeout, tuple(x for x in args.skip.split(",") if x))
        print("RESULT " + json.dumps(res))
    else:
        if args.sets:
            SETS[:] = [tuple(x) for x in json.loads(args.sets)]
        batch(args)


if __name__ == "__main__":
    main()
