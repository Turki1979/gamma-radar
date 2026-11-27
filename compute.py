"""رادار الغاما — يجلب سلسلة خيارات CBOE المتأخرة ويحسب الغاما والمستويات والتدفق، ويكتب data/*.json"""
import json, math, os, re, sys, urllib.request
from datetime import datetime, timezone, timedelta, time as dtime
from zoneinfo import ZoneInfo
import numpy as np

SYMS = [("SPX", "_SPX", "مؤشر S&P 500"), ("QQQ", "QQQ", "صندوق ناسداك 100"),
        ("NVDA", "NVDA", "NVDA"), ("TSLA", "TSLA", "TSLA")]
DIV = {"SPX": 0.013, "QQQ": 0.006}
R = 0.04
MAX_DAYS = 60
NY = ZoneInfo("America/New_York")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SYM_RE = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
SQ2PI = math.sqrt(2 * math.pi)


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.cboe.com/",
    "Origin": "https://www.cboe.com",
}


def fetch(code):
    urls = [f"https://cdn.cboe.com/api/global/delayed_quotes/options/{code}.json",
            f"https://cdn.cboe.com/api/global/delayed_quotes/options/{code.lstrip('_')}.json"]
    errs = []
    for url in urls:
        try:  # المحاولة الأولى: بايثون بترويسات متصفح
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["data"]
        except Exception as e:
            errs.append(f"py {e}")
        try:  # المحاولة الثانية: curl (بصمة اتصال مختلفة)
            import subprocess
            cmd = ["curl", "-sSfL", "--compressed", "--max-time", "60", url]
            for k, v in HEADERS.items():
                cmd += ["-H", f"{k}: {v}"]
            out = subprocess.run(cmd, capture_output=True, check=True).stdout
            return json.loads(out)["data"]
        except Exception as e:
            errs.append(f"curl {getattr(e, 'stderr', b'') or e}")
    raise RuntimeError(" | ".join(map(str, errs)))


def ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2)))


def npdf(x):
    return np.exp(-0.5 * np.asarray(x) ** 2) / SQ2PI


def third_friday(d):
    first = d.replace(day=1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


# أيام الإغلاق المبكر في السوق الأمريكي (13:00 نيويورك، وخيارات المؤشرات 13:15)
EARLY_CLOSE = {"2026-11-27", "2026-12-24", "2027-11-26"}


def expiry_dt(root, exp):
    am = root == "SPX" and exp == third_friday(exp)  # شهري SPX يُسوّى صباحاً
    if am:
        return datetime.combine(exp, dtime(9, 30), NY)
    if exp.isoformat() in EARLY_CLOSE:
        return datetime.combine(exp, dtime(13, 15) if root.startswith("SPX") else dtime(13, 0), NY)
    return datetime.combine(exp, dtime(16, 0), NY)


def bs_price(S, K, T, s, q, call):
    d1 = (math.log(S / K) + (R - q + s * s / 2) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    if call:
        return S * math.exp(-q * T) * N(d1) - K * math.exp(-R * T) * N(d2)
    return K * math.exp(-R * T) * N(-d2) - S * math.exp(-q * T) * N(-d1)


def implied(S, K, T, q, call, price):
    if price <= 0:
        return None
    lo, hi = 0.01, 5.0
    if bs_price(S, K, T, hi, q, call) < price:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, mid, q, call) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def greeks(S, K, T, s, q, call):
    """S قد يكون مصفوفة. يرجع gamma, delta, vanna, charm(لكل يوم)"""
    S = np.asarray(S, float)
    sq = s * np.sqrt(T)
    d1 = (np.log(S / K) + (R - q + s * s / 2) * T) / sq
    d2 = d1 - sq
    eq = math.exp(-q * T)
    pd1 = npdf(d1)
    gamma = eq * pd1 / (S * sq)
    delta = eq * ncdf(d1) if call else eq * (ncdf(d1) - 1)
    vanna = -eq * pd1 * d2 / s
    core = eq * pd1 * (2 * (R - q) * T - d2 * sq) / (2 * T * sq)
    charm = (q * eq * ncdf(d1) - core) if call else (-q * eq * ncdf(-d1) - core)
    return gamma, delta, vanna, charm / 365


def zero_cross(x, y, spot):
    best = None
    for i in range(1, len(x)):
        if y[i - 1] == 0 or (y[i - 1] < 0) != (y[i] < 0):
            t = 0 if y[i] == y[i - 1] else -y[i - 1] / (y[i] - y[i - 1])
            v = x[i - 1] + t * (x[i] - x[i - 1])
            if best is None or abs(v - spot) < abs(best - spot):
                best = v
    return None if best is None else round(float(best), 2)


def r2(v, n=2):
    return None if v is None else round(float(v), n)


def walls(strikes, cg, pg):
    net = [c + p for c, p in zip(cg, pg)]
    ci = int(np.argmax(cg)) if any(cg) else None
    pi = int(np.argmin(pg)) if any(pg) else None
    top = sorted(range(len(net)), key=lambda i: -abs(net[i]))[:5]
    return {"call_wall": strikes[ci] if ci is not None and cg[ci] > 0 else None,
            "put_wall": strikes[pi] if pi is not None and pg[pi] < 0 else None,
            "magnets": [{"k": strikes[i], "v": r2(net[i], 1)} for i in top if net[i] != 0]}


def build(sym, code, name, now):
    D = fetch(code)
    S = float(D.get("current_price") or D.get("close") or 0)
    if S <= 0:
        raise ValueError("no spot")
    q = DIV.get(sym, 0.0)
    rows = []
    for o in D["options"]:
        m = SYM_RE.match(o.get("option", ""))
        if not m:
            continue
        root, ds, cp, ks = m.groups()
        exp = datetime.strptime(ds, "%y%m%d").date()
        edt = expiry_dt(root, exp)
        mins = (edt - now).total_seconds() / 60
        if mins <= 0 or mins > MAX_DAYS * 1440:
            continue
        K = int(ks) / 1000
        call = cp == "C"
        T = max(mins, 30) / (365 * 1440)
        bid, ask = float(o.get("bid") or 0), float(o.get("ask") or 0)
        mid = (bid + ask) / 2 if ask > 0 else float(o.get("last_trade_price") or 0)
        iv = float(o.get("iv") or 0)
        if not (0.03 < iv < 3):  # CBOE يضع قيماً وهمية (0.01/1.0) للعقود الميتة
            iv = implied(S, K, T, q, call, mid) or 0
        if not (0.03 < iv < 3):
            iv = 0
        rows.append(dict(K=K, call=call, exp=exp, T=T, mins=mins, iv=iv, oi=float(o.get("open_interest") or 0),
                         vol=float(o.get("volume") or 0), bid=bid, ask=ask, mid=mid,
                         last=float(o.get("last_trade_price") or 0)))
    if not rows:
        raise ValueError("no contracts")
    front = min(r["exp"] for r in rows)
    fr = [r for r in rows if r["exp"] == front]
    active = [r for r in rows if r["oi"] > 0 and r["iv"] > 0]

    # المدى المتوقع من أقرب استحقاق باقٍ له 20 ساعة على الأقل (عقود آخر ساعات اليوم تذبذبها مضلل)
    mv_exp = min((r["exp"] for r in rows if r["mins"] >= 20 * 60), default=front)
    mv = [r for r in rows if r["exp"] == mv_exp and r["iv"] > 0]
    atm = min({r["K"] for r in mv}, key=lambda k: abs(k - S))
    pair = [r for r in mv if r["K"] == atm]
    ivs = [r["iv"] for r in pair if r["iv"] > 0]
    iv_atm = sum(ivs) / len(ivs) if ivs else 0.2
    daily = S * iv_atm * math.sqrt(1 / 252)
    daily_pct = daily / S * 100
    straddle = sum(r["mid"] for r in pair)

    span = min(max(8 * daily_pct, 5), 35) / 100
    X = S * np.linspace(1 - span, 1 + span, 161)
    prof_all, prof_front = np.zeros(161), np.zeros(161)
    near = 5 * daily_pct / 100
    K_keep = sorted({r["K"] for r in active if abs(r["K"] / S - 1) <= max(near, 0.03)})
    kidx = {k: i for i, k in enumerate(K_keep)}
    blank = lambda: {f: [0.0] * len(K_keep) for f in ("cg", "pg", "van", "chm", "coi", "poi")}
    st = {"all": blank(), "front": blank()}
    tot = dict(gex=0.0, gex_front=0.0, dex=0.0, vanna=0.0, charm=0.0)
    abs_all = abs_front = 0.0
    expiries = set()
    for r in active:
        sign = 1 if r["call"] else -1
        g, dl, va, ch = greeks(S, r["K"], r["T"], r["iv"], q, r["call"])
        mult = r["oi"] * 100
        gx = sign * float(g) * mult * S * S * 0.01
        isf = r["exp"] == front
        expiries.add(r["exp"])
        tot["gex"] += gx; tot["dex"] += sign * float(dl) * mult * S
        tot["vanna"] += sign * float(va) * mult * S * 0.01; tot["charm"] += sign * float(ch) * mult * S
        abs_all += abs(gx)
        if isf:
            tot["gex_front"] += gx; abs_front += abs(gx)
        gp = greeks(X, r["K"], r["T"], r["iv"], q, r["call"])[0]
        contrib = sign * gp * mult * X * X * 0.01
        prof_all += contrib
        if isf:
            prof_front += contrib
        if r["K"] in kidx:
            i = kidx[r["K"]]
            for key, use in (("all", True), ("front", isf)):
                if not use:
                    continue
                b = st[key]
                b["cg" if r["call"] else "pg"][i] += gx / 1e6
                b["van"][i] += sign * float(va) * mult * S * 0.01 / 1e6
                b["chm"][i] += sign * float(ch) * mult * S / 1e6
                b["coi" if r["call"] else "poi"][i] += r["oi"]
    for key in st:
        for f in st[key]:
            st[key][f] = [r2(v, 2) for v in st[key][f]]

    # الألم الأقصى لأقرب استحقاق
    fk = sorted({r["K"] for r in fr})
    def pain(P):
        return sum(r["oi"] * (max(P - r["K"], 0) if r["call"] else max(r["K"] - P, 0)) for r in fr)
    max_pain = min(fk, key=pain) if fk else None

    # التدفق غير المعتاد
    flow = []
    for r in rows:
        if r["vol"] >= 300 and r["vol"] >= r["oi"] and r["mid"] > 0:
            side = "ask" if r["ask"] and r["last"] >= r["ask"] else "bid" if r["bid"] and r["last"] <= r["bid"] else "mid"
            flow.append({"k": r["K"], "t": "C" if r["call"] else "P", "exp": r["exp"].isoformat(), "vol": int(r["vol"]),
                         "oi": int(r["oi"]), "r": r2(r["vol"] / max(r["oi"], 1), 1),
                         "prem": r2(r["vol"] * r["mid"] * 100 / 1000, 0), "iv": r2(r["iv"] * 100, 1), "side": side,
                         "itm": (S > r["K"]) if r["call"] else (S < r["K"])})
    flow.sort(key=lambda f: -f["prem"])

    coi = sum(r["oi"] for r in rows if r["call"]); poi = sum(r["oi"] for r in rows if not r["call"])
    cv = sum(r["vol"] for r in rows if r["call"]); pv = sum(r["vol"] for r in rows if not r["call"])
    pa, pf = (prof_all / 1e9).tolist(), (prof_front / 1e9).tolist()
    xs = X.tolist()
    chg = D.get("price_change")
    pct = D.get("percent_change")
    if pct is None and chg is not None and S - float(chg) > 0:
        pct = float(chg) / (S - float(chg)) * 100
    return {
        "sym": sym, "name": name, "updated": now.astimezone(timezone.utc).isoformat(timespec="minutes"),
        "source_ts": str(D.get("timestamp") or D.get("last_trade_time") or ""), "spot": r2(S), "spot_src": "quote",
        "change": r2(chg), "pct": r2(pct),
        "front": front.isoformat(), "front_hours": r2(min(r["mins"] for r in fr) / 60, 1),
        "n_expiries": len(expiries), "n_contracts": len(active),
        "regime": "pos" if interp(xs, pa, S) >= 0 else "neg",
        "totals": {"gex": r2(tot["gex"] / 1e9, 3), "gex_front": r2(tot["gex_front"] / 1e9, 3),
                   "front_share": r2(abs_front / abs_all * 100 if abs_all else 0, 1), "dex": r2(tot["dex"] / 1e9, 3),
                   "vanna": r2(tot["vanna"] / 1e9, 3), "charm": r2(tot["charm"] / 1e9, 3)},
        "levels": {"flip": zero_cross(xs, pa, S), "flip_front": zero_cross(xs, pf, S), "max_pain": max_pain,
                   "all": walls(K_keep, st["all"]["cg"], st["all"]["pg"]),
                   "front": walls(K_keep, st["front"]["cg"], st["front"]["pg"])},
        "move": {"iv_atm": r2(iv_atm * 100), "daily": r2(daily), "daily_pct": r2(daily_pct), "straddle": r2(straddle),
                 "atm": atm},
        "pcr": {"oi": r2(poi / coi if coi else 0), "vol": r2(pv / cv if cv else 0)},
        "profile": {"x": [r2(v) for v in xs], "all": [r2(v, 4) for v in pa], "front": [r2(v, 4) for v in pf]},
        "strikes": {"k": K_keep, "all": st["all"], "front": st["front"]},
        "flow": flow[:12],
    }


def interp(X, Y, v):
    return float(np.interp(v, X, Y))


def main():
    os.makedirs(OUT, exist_ok=True)
    now = datetime.now(timezone.utc)
    idx = {"updated": now.isoformat(timespec="minutes"), "symbols": [], "errors": {}}
    for sym, code, name in SYMS:
        try:
            d = build(sym, code, name, now)
            with open(os.path.join(OUT, sym + ".json"), "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
            idx["symbols"].append({"sym": sym, "name": name, "spot": d["spot"], "pct": d["pct"], "regime": d["regime"],
                                   "gex": d["totals"]["gex"], "flip": d["levels"]["flip"]})
            print(sym, "ok", d["spot"], d["totals"]["gex"])
        except Exception as e:  # رمز واحد فاشل لا يوقف الباقي
            idx["errors"][sym] = str(e)
            print(sym, "ERROR", e, file=sys.stderr)
    if not idx["symbols"]:
        sys.exit("all symbols failed")
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
