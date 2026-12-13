#!/usr/bin/env python3
"""
ICON-D2 und ICON-D2-RUC (DWD, ~2,2 km) -> georeferenzierte PNG-Karten fuer die Wetter-App.

Seit dem 30.11.2026 liefert der DWD diese Modelle nur noch im neuen Angebot
    https://opendata.dwd.de/weather/nwp/v1/m/<modell>/p/<PARAMETER>/r/<LAUF>/s/<SCHRITT>.grib2
und nur noch auf dem urspruenglichen ICON-Dreiecksgitter (kein regulaeres Lat/Lon-Gitter mehr, keine bz2-Dateien).
Dieses Skript liest das Dreiecksgitter (Zellmittelpunkte CLAT/CLON) und rechnet es einmal pro Lauf auf ein
Web-Mercator-Raster um (Mischung der 3 naechsten Zellen), danach wird jede Stunde nur noch indiziert und gefaerbt.

Ablauf
  1. Neuesten, vollstaendigen Lauf suchen (Verzeichnislisten, keine geratenen Dateinamen)
  2. GRIB2-Dateien aller Parameter/Stunden laden
  3. Dreiecksgitter -> Mercator-Raster, pro Stunde ein Paletten-PNG mit Transparenz
  4. manifest.json schreiben (Bounds, Farbskalen, Frames)

Aufruf:   python pipeline/build_maps.py --out site/maps                       (ICON-D2, 48 h)
          python pipeline/build_maps.py --model icon-d2-ruc --out site/maps   (ICON-D2-RUC, stuendlich neu, 14 h)
Optional: --steps 48 --px 0.01 --workers 8
Benoetigt: numpy, scipy, Pillow, eccodes (siehe requirements.txt)
"""
import argparse, bz2, json, math, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin, unquote
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import eccodes
from scipy.spatial import cKDTree

FEED = "https://opendata.dwd.de/weather/nwp/v1/m"
UA = {"User-Agent": "gewitterblick-map-builder/2.0"}
MODELS = {
    # core: diese Parameter muessen fuer einen "fertigen" Lauf in mind. min_steps Stunden vorliegen
    "icon-d2":     dict(title="ICON-D2",     core=["T_2M", "TOT_PREC", "CAPE_ML"], min_steps=27, max_step=48),
    "icon-d2-ruc": dict(title="ICON-D2-RUC", core=["T_2M", "TOT_PREC"],            min_steps=12, max_step=14),
}
ALIAS = {"hpbl": ["HPBL", "MH"]}   # Parameter, die im neuen Angebot evtl. anders heissen (der erste vorhandene gilt)

# Farbstops: (Anteil 0..1 zwischen min und max, "#RRGGBB" oder "#RRGGBBAA"); gamma<1 streckt kleine Werte.
# Parameter, die der DWD nicht (mehr) liefert, werden automatisch uebersprungen.
K = lambda a: a - 273.15
# Farbstops direkt in Werten angeben: V([(Wert, Farbe), ...], min, max)
V = lambda pairs, vmin, vmax: [((v - vmin) / (vmax - vmin), c) for v, c in pairs]
TEMP = [(0,"#8A2BE2"),(.12,"#4B3FD8"),(.25,"#2E7BFF"),(.38,"#27C6E8"),(.5,"#3ECF8E"),(.6,"#B6E34A"),(.7,"#FFE14A"),(.8,"#FF9B45"),(.9,"#FF4D4D"),(1,"#C2185B")]
PRECIP = [(0,"#A8E6A0B0"),(.1,"#5CCB5C"),(.25,"#2EA84A"),(.4,"#F2E84A"),(.55,"#FFA13D"),(.75,"#FF4D4D"),(.9,"#C21BC2"),(1,"#6A1B9A")]
SNOWPAL = [(0,"#BFEFFF"),(.2,"#5AC8FA"),(.4,"#2F7BFF"),(.65,"#7C3AED"),(.85,"#D946EF"),(1,"#FFFFFF")]
HEIGHT = [(0,"#E4D4FF"),(300,"#9B4DE0"),(650,"#1E40AF"),(1000,"#7DD3FC"),(1500,"#22C55E"),(2200,"#FACC15"),(3500,"#F59E0B"),(4500,"#FDBA74")]
CLOUDPAL = [(0,"#DCE6FF00"),(.3,"#DCE6FF55"),(1,"#F4F7FFD0")]


def feelslike(t, rh, u, v):
    """Gefuehlte Temperatur (Apparent Temperature) in °C aus Temperatur (K), Feuchte (%) und Wind (m/s)."""
    ta = t - 273.15
    e = rh / 100.0 * 6.105 * np.exp(17.27 * ta / (237.7 + ta))
    return ta + 0.33 * e - 0.70 * np.hypot(u, v) - 4.0


def _zsfc(ps, pm):
    """Gelaendehoehe (m) aus Boden- und Meeresspiegeldruck (barometrische Hoehenformel)."""
    return 44330.77 * (1.0 - (ps / pm) ** 0.190263)


def snow_fill(sl, t, rh, ps, pm):
    """Wo das Modell keine Schneefallgrenze liefert (sie liegt unter dem Gelaende), wird sie geschaetzt:
    Feuchttemperatur am Boden (Stull) und feuchtadiabatischer Gradient bis zur 1,3-°C-Schwelle."""
    tc = t - 273.15
    rh = np.clip(rh, 1.0, 100.0)
    tw = (tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(tc + rh) - np.arctan(rh - 1.676331)
          + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)
    est = np.clip(_zsfc(ps, pm) + (tw - 1.3) / 0.0055, 0, None)
    return np.where(np.isnan(sl), est, sl)


def zero_fill(zl, t, ps, pm):
    """Nullgradgrenze unter dem Gelaende: aus der Bodentemperatur mit 0,6 K pro 100 m geschaetzt."""
    est = np.clip(_zsfc(ps, pm) + (t - 273.15) / 0.006, 0, None)
    return np.where(np.isnan(zl), est, zl)


PARAMS = {
 "t2m":   dict(vars=["t_2m"], title="Temperatur (2 m)", unit="°C", min=-20, max=40, decimals=0, conv=K, stops=TEMP),
 "feelslike": dict(vars=["t_2m","relhum_2m","u_10m","v_10m"], title="Gefühlte Temperatur", unit="°C", min=-30, max=45, decimals=0,
               comb=feelslike, stops=TEMP),
 "td2m":  dict(vars=["td_2m"], title="Taupunkt (2 m)", unit="°C", min=-20, max=25, decimals=0, conv=K, stops=TEMP),
 "tground": dict(vars=["t_g"], title="Bodentemperatur", unit="°C", min=-20, max=50, decimals=0, conv=K, stops=TEMP),
 "rh":    dict(vars=["relhum_2m"], title="Luftfeuchte (2 m)", unit="%", min=20, max=100, decimals=0,
               stops=V([(20,"#92400E"),(40,"#F59E0B"),(55,"#FACC15"),(70,"#4ADE80"),(85,"#22D3EE"),(100,"#2563EB")], 20, 100)),
 "precip":dict(vars=["tot_prec"], title="Niederschlag (stündlich)", unit="mm", min=0, max=100, decimals=1, gamma=.4,
               hourly_diff=True, transparent_below=0.1, stops=PRECIP),
 "ptotal":dict(vars=["tot_prec"], title="Niederschlag (Summe seit Start)", unit="mm", min=0, max=500, decimals=0, gamma=.4,
               transparent_below=0.5, stops=PRECIP),
 "snow1h":dict(vars=["snow_gsp"], title="Schneefall (stündlich)", unit="mm", min=0, max=20, decimals=1, gamma=.5,
               hourly_diff=True, transparent_below=0.1, stops=SNOWPAL),
 "snowsum":dict(vars=["snow_gsp"], title="Schneefall (Summe seit Start)", unit="mm", min=0, max=100, decimals=0, gamma=.5,
               transparent_below=0.1, stops=SNOWPAL),
 "wind":  dict(vars=["u_10m","v_10m"], title="Wind (10 m, Mittel)", unit="km/h", min=0, max=100, decimals=0,
               comb=lambda u,v: np.hypot(u,v)*3.6, transparent_below=5,
               stops=[(0,"#7FDBFF66"),(.15,"#3ECF8E"),(.35,"#B6E34A"),(.5,"#FFE14A"),(.7,"#FF9B45"),(.85,"#FF4D4D"),(1,"#B18CFF")]),
 "gust":  dict(vars=["vmax_10m"], title="Windböen (10 m)", unit="km/h", min=0, max=150, decimals=0,
               conv=lambda a: a*3.6, transparent_below=20, skip_step0=True,
               stops=[(0,"#7FDBFF66"),(.2,"#3ECF8E"),(.35,"#B6E34A"),(.5,"#FFE14A"),(.65,"#FF9B45"),(.8,"#FF4D4D"),(.9,"#C21BC2"),(1,"#6A1B9A")]),
 "cape":  dict(vars=["cape_ml"], title="CAPE (Gewitterenergie)", unit="J/kg", min=0, max=3000, decimals=0, gamma=.6,
               transparent_below=50,
               stops=[(0,"#3ECF8E88"),(.12,"#3ECF8E"),(.3,"#F0C93E"),(.55,"#FF9B45"),(.8,"#FF4D4D"),(1,"#C21BC2")]),
 "cin":   dict(vars=["cin_ml"], title="CIN (Gewitterbremse)", unit="J/kg", min=0, max=300, decimals=0,
               conv=np.abs, transparent_below=5,
               stops=[(0,"#6E9CFF88"),(.3,"#6E9CFF"),(.6,"#B18CFF"),(1,"#6A1B9A")]),
 "lpi":   dict(vars=["lpi_max"], title="Blitzpotenzial (LPI)", unit="J/kg", min=0, max=20, decimals=1, gamma=.6,
               transparent_below=0.5, skip_step0=True,
               stops=V([(0,"#7DD3FC"),(2,"#FACC15"),(6,"#FB923C"),(12,"#EF4444"),(20,"#D946EF")], 0, 20)),
 "dbz":   dict(vars=["dbz_cmax"], title="Simulierte Radarreflektivität", unit="dBZ", min=0, max=75, decimals=0,
               transparent_below=10, skip_step0=True,
               stops=V([(0,"#7DD3FC"),(20,"#3FA9F5"),(30,"#22B04A"),(40,"#8BD02E"),(48,"#F4E21F"),(55,"#F7B718"),(62,"#EF4444"),(68,"#D81B8C"),(75,"#7B2FBE")], 0, 75)),
 "hpbl":  dict(vars=["hpbl"], title="Grenzschichthöhe", unit="m", min=0, max=3000, decimals=0,
               stops=V([(0,"#7C3AED"),(500,"#2563EB"),(1000,"#22D3EE"),(1500,"#4ADE80"),(2200,"#FACC15"),(3000,"#F97316")], 0, 3000)),
 "cloud": dict(vars=["clct"], title="Bewölkung", unit="%", min=0, max=100, decimals=0, transparent_below=8, stops=CLOUDPAL),
 "cloudlow":  dict(vars=["clcl"], title="Bewölkung tief", unit="%", min=0, max=100, decimals=0, transparent_below=8, stops=CLOUDPAL),
 "cloudmid":  dict(vars=["clcm"], title="Bewölkung mittel", unit="%", min=0, max=100, decimals=0, transparent_below=8, stops=CLOUDPAL),
 "cloudhigh": dict(vars=["clch"], title="Bewölkung hoch", unit="%", min=0, max=100, decimals=0, transparent_below=8, stops=CLOUDPAL),
 "vis":   dict(vars=["vis"], title="Sichtweite", unit="km", min=0, max=30, decimals=1, gamma=.5,
               conv=lambda a: a/1000, skip_step0=True,
               stops=V([(0,"#C2185B"),(1,"#EF4444"),(3,"#FB923C"),(8,"#FACC15"),(15,"#4ADE80"),(30,"#38BDF8")], 0, 30)),
 "pmsl":  dict(vars=["pmsl"], title="Luftdruck (auf Meereshöhe)", unit="hPa", min=980, max=1040, decimals=0,
               conv=lambda a: a/100,
               stops=V([(980,"#7C3AED"),(995,"#2563EB"),(1005,"#22D3EE"),(1013,"#4ADE80"),(1025,"#FACC15"),(1040,"#F97316")], 980, 1040)),
 "freezing": dict(vars=["hzerocl"], opt=["t_2m", "ps", "pmsl"], fill=zero_fill, title="Nullgradgrenze", unit="m", min=0, max=4500, decimals=0,
               stops=V(HEIGHT, 0, 4500)),
 "snowlmt": dict(vars=["snowlmt"], opt=["t_2m", "relhum_2m", "ps", "pmsl"], fill=snow_fill, title="Schneefallgrenze", unit="m", min=0, max=3500, decimals=0,
               stops=V(HEIGHT[:-1], 0, 3500)),
 "snowdepth": dict(vars=["h_snow"], title="Schneehöhe", unit="cm", min=0, max=150, decimals=0, gamma=.5,
               conv=lambda a: a*100, transparent_below=1, stops=SNOWPAL),
}
ALLVARS = sorted({v for p in PARAMS.values() for v in p["vars"] + p.get("opt", [])})
candidates = lambda var: ALIAS.get(var, [var.upper()])


# ---------------------------------------------------------------- Download / Verzeichnislisten
class NotFound(RuntimeError):
    pass


def http_get(url, retries=3):
    last = None
    for i in range(retries):
        try:
            with urlopen(Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except HTTPError as e:
            if e.code in (403, 404, 410):          # "gibt es nicht": nicht wiederholen (frueher kostete das Minuten)
                raise NotFound(f"HTTP {e.code}: {url}")
            last = e
        except Exception as e:  # noqa
            last = e
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET fehlgeschlagen: {url}: {last}")


HREF = re.compile(r'href="([^"?#]+)"')


def list_dir(url):
    """Unterverzeichnisse/Dateien einer Verzeichnisseite als absolute URLs (ohne Link zum uebergeordneten Ordner)."""
    html = http_get(url).decode("utf-8", "ignore")
    out = []
    for h in HREF.findall(html):
        u = urljoin(url, h)
        if u.startswith(url) and u != url and u not in out:
            out.append(u)
    return out


RUN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
STEP_RE = re.compile(r"PT(\d{3})H(\d{2})M")


def run_dirs(model, param):
    """Verfuegbare Laeufe eines Parameters: [(Lauf-Zeit als ISO-Text, Ordnername so wie in der Liste)], neueste zuerst."""
    base = f"{FEED}/{model}/p/{param}/r/"
    out = []
    for u in list_dir(base):
        seg = u[len(base):].strip("/")
        if RUN_RE.match(unquote(seg)):
            out.append((unquote(seg), seg))
    return sorted(out, reverse=True)


def step_files(model, param, run_seg):
    """{Vorhersagestunde: URL} nur fuer volle Stunden (der DWD liefert teils auch Viertelstunden)."""
    base = f"{FEED}/{model}/p/{param}/r/{run_seg}/s/"
    out = {}
    for u in list_dir(base):
        m = STEP_RE.search(unquote(u.rsplit("/", 1)[-1]))
        if m and int(m.group(2)) == 0 and u.endswith(".grib2"):
            out[int(m.group(1))] = u
    return out


def find_latest_run(model):
    """Neuester Lauf, bei dem die Kernparameter komplett sind. Fehlende Zusatzparameter werden uebersprungen."""
    cfg = MODELS[model]
    try:
        runs = run_dirs(model, cfg["core"][0])
    except RuntimeError as e:
        print("FEHLER beim Lesen der Laeufe:", e, file=sys.stderr)
        try:
            print("Vorhandene Parameter-Ordner:", [u.rstrip("/").rsplit("/", 1)[-1] for u in list_dir(f"{FEED}/{model}/p/")][:200], file=sys.stderr)
        except Exception as e2:  # noqa
            print("Auch die Parameterliste ist nicht lesbar:", e2, file=sys.stderr)
        raise SystemExit(f"Kein {cfg['title']}-Lauf lesbar.")
    print(f"  {len(runs)} Laeufe sichtbar, neuester: {runs[0][0] if runs else '-'}")
    for run_iso, seg in runs[:12]:
        counts = {}
        for P in cfg["core"]:
            try:
                counts[P] = len(step_files(model, P, seg))
            except RuntimeError:
                counts[P] = 0
        print(f"  Lauf {run_iso}: " + ", ".join(f"{p} {n} h" for p, n in counts.items()))
        if all(n >= cfg["min_steps"] for n in counts.values()):
            return run_iso, seg
    raise SystemExit(f"Kein vollstaendiger {cfg['title']}-Lauf gefunden.")


def collect_files(model, run_seg):
    """Alle gebrauchten Parameter fuer den gewaehlten Lauf: {kleiner_name: {stunde: url}}."""
    def one(var):
        for name in candidates(var):
            try:
                f = step_files(model, name, run_seg)
                if f:
                    return var, f
            except RuntimeError:
                continue
        return var, None
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, ALLVARS))
    return {v: f for v, f in res if f}


# ---------------------------------------------------------------- GRIB lesen
def read_values(raw):
    """Eine GRIB2-Datei (Dreiecksgitter, 1 Nachricht) -> 1D-Feld in Zellreihenfolge, fehlende Werte = NaN."""
    if raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    if raw[:4] != b"GRIB":
        raise RuntimeError("keine GRIB-Datei (" + repr(raw[:60]) + ")")
    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", 1e20)
        vals = eccodes.codes_get_values(gid).astype(np.float32)
    finally:
        eccodes.codes_release(gid)
    vals[vals > 1e19] = np.nan
    return vals


def load_native_grid(model, run_seg):
    """Zellmittelpunkte (Grad) aus den CLAT/CLON-Dateien des Angebots."""
    out = {}
    for name in ("CLAT", "CLON"):
        urls = None
        for seg in (run_seg, None):
            try:
                s = seg
                if s is None:                                   # Ersatz: neuester Lauf, in dem die Datei liegt
                    s = run_dirs(model, name)[0][1]
                lst = list_dir(f"{FEED}/{model}/p/{name}/r/{s}/s/")
                urls = [u for u in lst if u.endswith(".grib2")]
                if urls:
                    break
            except (RuntimeError, IndexError):
                continue
        if not urls:
            raise SystemExit(f"Gitterdatei {name} nicht gefunden unter {FEED}/{model}/p/{name}/ - bitte Verzeichnis im Browser pruefen.")
        out[name] = read_values(http_get(sorted(urls)[0])).astype(np.float64)
    lat, lon = out["CLAT"], out["CLON"]
    if np.nanmax(np.abs(lat)) <= 1.6:                           # Bogenmass -> Grad
        lat, lon = np.degrees(lat), np.degrees(lon)
    if lat.shape != lon.shape:
        raise SystemExit("CLAT und CLON passen nicht zusammen.")
    print(f"  Gitter: {lat.size} Zellen, Breite {lat.min():.2f}..{lat.max():.2f}, Laenge {lon.min():.2f}..{lon.max():.2f}")
    return lat, lon


# ---------------------------------------------------------------- Umrechnung Dreiecksgitter -> Mercator-Raster
def mercator_y(lat_deg):
    return np.log(np.tan(np.pi / 4 + np.radians(lat_deg) / 2))


def inv_mercator_y(y):
    return np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


class Regridder:
    """Einmal vorberechnet: fuer jeden Bildpunkt die 3 naechsten Gitterzellen samt Gewichten (1/Abstand)."""
    def __init__(self, lat, lon, px_deg=0.01, max_km=6.0):
        self.la1, self.la2, self.lo1, self.lo2 = float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max())
        w = int(round((self.lo2 - self.lo1) / px_deg))
        y0, y1 = mercator_y(self.la1), mercator_y(self.la2)
        h = int(round(w * (y1 - y0) / np.radians(self.lo2 - self.lo1)))
        plat = inv_mercator_y(np.linspace(y1, y0, h))            # Zeile 0 = Norden
        plon = np.linspace(self.lo1, self.lo2, w)
        tree = cKDTree(xyz(lat, lon))
        self.idx = np.empty((h, w, 3), dtype=np.int32)
        self.w = np.empty((h, w, 3), dtype=np.float32)
        self.far = np.empty((h, w), dtype=bool)
        thr = max_km / 6371.0                                    # Sehnenlaenge auf der Einheitskugel ~ Bogenlaenge
        step = max(1, 400000 // w)
        for r in range(0, h, step):
            pts = xyz(plat[r:r + step, None] + 0 * plon[None, :], plon[None, :] + 0 * plat[r:r + step, None])
            d, i = tree.query(pts.reshape(-1, 3), k=3, workers=-1)
            n = pts.shape[0]
            d, i = d.reshape(n, w, 3), i.reshape(n, w, 3)
            self.idx[r:r + n] = i
            inv = 1.0 / (d + 1e-6)
            self.w[r:r + n] = (inv / inv.sum(-1, keepdims=True)).astype(np.float32)
            self.far[r:r + n] = d[..., 0] > thr
        self.h, self.wd = h, w
        print(f"  Raster: {w} x {h} Pixel")

    def __call__(self, vals):
        v = vals[self.idx]
        ok = ~np.isnan(v)
        ww = self.w * ok
        s = ww.sum(-1)
        out = (np.where(ok, v, 0) * ww).sum(-1) / np.where(s > 0, s, 1)
        out[(s <= 0) | self.far] = np.nan
        return out.astype(np.float32)


def hex_rgba(s):
    s = s.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    a = int(s[6:8], 16) if len(s) >= 8 else 255
    return r, g, b, a


def build_palette(cfg):
    """256-Eintraege: Index 0 = transparent, 1..255 = Farbverlauf ueber min..max."""
    stops = [(p, hex_rgba(c)) for p, c in cfg["stops"]]
    pal = np.zeros((256, 4), dtype=np.uint8)
    for i in range(1, 256):
        t = (i - 1) / 254
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if p0 <= t <= p1:
                f = 0 if p1 == p0 else (t - p0) / (p1 - p0)
                pal[i] = [round(c0[k] + (c1[k] - c0[k]) * f) for k in range(4)]
                break
    return pal


def render(grid, cfg, pal, path):
    lo, hi = cfg["min"], cfg["max"]
    idx = np.clip((grid - lo) / (hi - lo), 0, 1) ** cfg.get("gamma", 1) * 254 + 1
    idx = np.rint(np.nan_to_num(idx, nan=0)).astype(np.uint8)
    hide = np.isnan(grid)
    if "transparent_below" in cfg:
        hide |= grid < cfg["transparent_below"]
    idx[hide] = 0
    im = Image.fromarray(idx)
    im.putpalette(pal[:, :3].reshape(-1).tolist())
    alpha = bytes(pal[:, 3].tolist()); alpha = b"\x00" + alpha[1:]
    im.save(path, optimize=True, transparency=alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="icon-d2", choices=sorted(MODELS))
    ap.add_argument("--out", default="site/maps")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--px", type=float, default=0.01, help="Grad pro Bildpunkt (0.01 = ca. 1 km)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    mcfg = MODELS[args.model]
    max_step = args.steps if args.steps is not None else mcfg["max_step"]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print(f"Suche neuesten {mcfg['title']}-Lauf ...")
    run_iso, run_seg = find_latest_run(args.model)
    run_dt = datetime.fromisoformat(run_iso).replace(tzinfo=timezone.utc)
    print("Verwende Lauf", run_iso)
    files = collect_files(args.model, run_seg)
    print("Parameter im Angebot:", ", ".join(sorted(files)))
    lat, lon = load_native_grid(args.model, run_seg)
    regrid = Regridder(lat, lon, args.px)
    manifest = {"model": mcfg["title"], "resolution_km": 2.2, "feed": "v1",
                "run": run_dt.isoformat().replace("+00:00", "Z"),
                "generated": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "bounds": [[regrid.la1, regrid.lo1], [regrid.la2, regrid.lo2]], "params": {}}
    cache = {}                                   # (var, step) -> Feld; mehrere Karten nutzen dieselbe Variable
    left = {}                                    # wie viele Karten brauchen die Variable noch? (danach Speicher freigeben)
    for c in PARAMS.values():
        for v in c["vars"] + c.get("opt", []):
            left[v] = left.get(v, 0) + 1

    def load(var, step):
        if (var, step) not in cache:
            vals = read_values(http_get(files[var][step]))
            if vals.size != lat.size:
                raise RuntimeError(f"{var} Stunde {step}: {vals.size} Werte, Gitter hat {lat.size} Zellen")
            cache[(var, step)] = vals
        return cache[(var, step)]

    def release(varlist):
        for v in varlist:
            left[v] -= 1
            if left[v] <= 0:
                for k in [k for k in cache if k[0] == v]:
                    cache.pop(k, None)

    for key, cfg in PARAMS.items():
        if any(v not in files for v in cfg["vars"]):
            print(f"[{key}] uebersprungen (nicht im DWD-Angebot)")
            release(cfg["vars"] + cfg.get("opt", []))
            continue
        # Zusatzvariablen (fuer das Auffuellen fehlender Werte) nur nutzen, wenn alle da sind
        use_opt = bool(cfg.get("opt")) and all(v in files for v in cfg["opt"])
        allv = cfg["vars"] + (cfg["opt"] if use_opt else [])
        steps = sorted(s for s in files[cfg["vars"][0]] if s <= max_step)
        steps = [s for s in steps if all(s in files[v] for v in allv)]
        if not steps:
            print(f"[{key}] uebersprungen (keine passenden Stunden)")
            release(cfg["vars"] + cfg.get("opt", []))
            continue
        print(f"[{key}] {len(steps)} Stunden" + (" (mit Auffuellen unter dem Gelaende)" if use_opt else ""))
        with ThreadPoolExecutor(args.workers) as ex:   # Downloads parallel vorab
            list(ex.map(lambda sv: load(sv[1], sv[0]), [(s, v) for s in steps for v in allv]))
        (out / key).mkdir(exist_ok=True)
        pal = build_palette(cfg); prev = None; frames = []
        for s in steps:
            arrs = [load(v, s) for v in allv]
            if "comb" in cfg:
                vals = cfg["comb"](*arrs)
            else:
                vals = arrs[0]
                if use_opt and cfg.get("fill"):
                    vals = cfg["fill"](vals, *arrs[1:])
                if cfg.get("hourly_diff"):
                    cur = vals
                    if s == 0 or prev is None:
                        prev = cur; continue
                    vals = np.maximum(cur - prev, 0); prev = cur
                if cfg.get("conv"):
                    vals = cfg["conv"](vals)
            if s == 0 and cfg.get("skip_step0"):
                continue
            render(regrid(vals), cfg, pal, out / key / f"{s:03d}.png")
            valid = run_dt + timedelta(hours=s)
            frames.append({"step": s, "valid": valid.isoformat().replace("+00:00", "Z"), "file": f"{key}/{s:03d}.png"})
        manifest["params"][key] = {"title": cfg["title"], "unit": cfg["unit"], "min": cfg["min"], "max": cfg["max"],
                                   "decimals": cfg["decimals"], "gamma": cfg.get("gamma", 1),
                                   "stops": cfg["stops"], "frames": frames}
        release(cfg["vars"] + cfg.get("opt", []))                         # Speicher freigeben

    if not manifest["params"]:
        raise SystemExit("Keine einzige Karte erzeugt - Angebot des DWD pruefen.")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    print("Fertig:", out / "manifest.json")


if __name__ == "__main__":
    main()
