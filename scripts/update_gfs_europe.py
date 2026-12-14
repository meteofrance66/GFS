#!/usr/bin/env python3
"""Grilles Europe NOAA GFS 0,25° pour les cartes des isobares et des fronts du site.

Produit, au même format que les cartes Europe du pipeline CEP (dépôt ECMWF, dossier ``maps-europe``), des grilles
numériques compactes « CEV1 » sur le cadre -45° à 41° de longitude, 28° à 61° N :

- ``pression`` : pression au niveau de la mer (hPa) ;
- ``temperature`` : température à 2 m (°C) ;
- ``pluie_1h`` : pluie tombée depuis l'échéance précédente (mm) ;
- ``temperature_850``, ``humidite_850``, ``geopotentiel_850`` : température (°C), humidité relative (%) et
  géopotentiel (m) à 850 hPa, pour le calcul des fronts ;
- ``jet_stream`` : vitesse du vent à 300 hPa (km/h), comme la grille du même nom du pipeline CEP ; ``vent_300_u`` et
  ``vent_300_v`` : ses composantes vers l'est et vers le nord (km/h), pour les flèches de direction.

Échéances : toutes les 3 h jusqu'à +120 h, puis toutes les 6 h jusqu'à +360 h. Les données viennent du filtre
NOMADS de la NOAA (sous-domaine et variables seulement : ~0,7 Mo par échéance).

Format CEV1 (gzip) : en-tête ``<4sHHff`` (« CEV1 », largeur, hauteur, minimum, maximum), puis largeur × hauteur
entiers 16 bits petit-boutistes, ligne 0 au nord, lignes régulières en ordonnée Web Mercator, colonnes régulières en
longitude ; 65535 = valeur manquante. Valeur = minimum + q / 65534 × (maximum − minimum).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import struct
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from eccodes import codes_get, codes_get_values, codes_grib_new_from_file, codes_release

LOGGER = logging.getLogger("gfs.europe")
USER_AGENT = "alertes-meteo.com/gfs-noaa-europe/1.0.0"
FILTER_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
NOMADS_PROD = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
DEFAULT_CURRENT_INDEX_URL = "https://raw.githubusercontent.com/meteofrance66/GFS/data-europe/maps-europe/index.json"

BOUNDS = {"south": 28.0, "west": -45.0, "north": 61.0, "east": 41.0}
STEP = 0.25
# Colonnes : une par point GFS (0,25°) ; lignes : même pas en ordonnée Mercator qu'en longitude au centre du cadre.
WIDTH = round((BOUNDS["east"] - BOUNDS["west"]) / STEP) + 1
MIN_HOURS = 120
DELAY_BETWEEN_REQUESTS_S = 0.6


def merc(lat: np.ndarray | float) -> np.ndarray | float:
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


Y_NORTH = float(merc(BOUNDS["north"]))
Y_SOUTH = float(merc(BOUNDS["south"]))
HEIGHT = round((Y_NORTH - Y_SOUTH) / math.radians(STEP)) + 1
# Latitude de chaque ligne de sortie (nord → sud).
ROW_LATS = np.degrees(2 * np.arctan(np.exp(np.linspace(Y_NORTH, Y_SOUTH, HEIGHT))) - np.pi / 2)


def lead_hours(max_hours: int) -> list[int]:
    return [h for h in list(range(0, 121, 3)) + list(range(126, 361, 6)) if h <= max_hours]


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_get(url: str, *, params: dict | None = None, timeout: tuple[int, int] = (15, 120)) -> requests.Response:
    last: Exception | None = None
    for attempt in range(1, 5):
        try:
            response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            return response
        except requests.RequestException as error:
            last = error
            if attempt == 4:
                break
            LOGGER.warning("Requête NOAA interrompue (%s/4) : %s", attempt, error)
            time.sleep(10 * attempt)
    assert last is not None
    raise last


def step_published(run: datetime, lead: int) -> bool:
    url = f"{NOMADS_PROD}/gfs.{run:%Y%m%d}/{run.hour:02d}/atmos/gfs.t{run.hour:02d}z.pgrb2.0p25.f{lead:03d}.idx"
    response = http_get(url, timeout=(10, 30))
    return response.status_code == 200 and ":PRMSL:" in response.text


def available_hours(run: datetime, wanted: list[int]) -> int:
    """Dernière échéance déjà publiée par la NOAA (recherche dichotomique), -1 si rien."""
    if not step_published(run, 0):
        return -1
    low, high = 0, len(wanted) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if step_published(run, wanted[middle]):
            low = middle
        else:
            high = middle - 1
    return wanted[low]


def current_run(url: str) -> tuple[str | None, int]:
    try:
        response = http_get(url, timeout=(10, 30))
        if response.status_code != 200:
            return None, -1
        data = response.json()
        return data.get("run_time"), max((s["lead_hour"] for s in data.get("steps", [])), default=-1)
    except (requests.RequestException, ValueError):
        return None, -1


def select_run(max_hours: int, current_index_url: str, force: bool) -> tuple[datetime, int] | None:
    now = datetime.now(timezone.utc)
    nominal = now.replace(hour=(now.hour // 6) * 6, minute=0, second=0, microsecond=0)
    wanted = lead_hours(max_hours)
    published_run, published_hours = current_run(current_index_url)
    for offset in range(4):
        run = nominal - timedelta(hours=6 * offset)
        hours = available_hours(run, wanted)
        if hours < MIN_HOURS:
            LOGGER.info("Run %s : +%s h seulement, trop tôt", iso(run), hours)
            continue
        if not force and published_run == iso(run) and published_hours >= hours:
            LOGGER.info("Run %s déjà publié jusqu'à +%s h : rien à faire", iso(run), published_hours)
            return None
        return run, hours
    return None


def download_step(run: datetime, lead: int, destination: Path) -> None:
    cycle = f"{run.hour:02d}"
    params = {
        "file": f"gfs.t{cycle}z.pgrb2.0p25.f{lead:03d}",
        "dir": f"/gfs.{run:%Y%m%d}/{cycle}/atmos",
        "var_PRMSL": "on", "var_TMP": "on", "var_RH": "on", "var_HGT": "on", "var_APCP": "on",
        "var_UGRD": "on", "var_VGRD": "on",
        "lev_mean_sea_level": "on", "lev_850_mb": "on", "lev_300_mb": "on", "lev_2_m_above_ground": "on", "lev_surface": "on",
        "subregion": "",
        "leftlon": str(BOUNDS["west"]), "rightlon": str(BOUNDS["east"]),
        "toplat": str(BOUNDS["north"]), "bottomlat": str(BOUNDS["south"]),
    }
    response = http_get(FILTER_URL, params=params, timeout=(20, 180))
    response.raise_for_status()
    destination.write_bytes(response.content)


def read_fields(path: Path) -> tuple[dict[str, np.ndarray], tuple[int, float] | None]:
    """Champs utiles du fichier GRIB, sur la grille du sous-domaine (lignes sud → nord), et le cumul de pluie
    depuis le début du run sous la forme (début de la période, valeurs)."""
    fields: dict[str, np.ndarray] = {}
    rain: tuple[int, np.ndarray] | None = None
    wind_300: dict[str, np.ndarray] = {}
    with path.open("rb") as handle:
        while True:
            gid = codes_grib_new_from_file(handle)
            if gid is None:
                break
            try:
                name = codes_get(gid, "shortName")
                level_type = codes_get(gid, "typeOfLevel")
                level = codes_get(gid, "level")
                ni, nj = codes_get(gid, "Ni"), codes_get(gid, "Nj")
                values = np.asarray(codes_get_values(gid), dtype=np.float64).reshape(nj, ni)
                if codes_get(gid, "jScansPositively") == 0:
                    values = values[::-1]
                missing = codes_get(gid, "missingValue")
                values = np.where(values == missing, np.nan, values)
                if name == "prmsl":
                    fields["pression"] = values / 100.0
                elif name == "2t":
                    fields["temperature"] = values - 273.15
                elif level_type == "isobaricInhPa" and level == 850:
                    if name == "t":
                        fields["temperature_850"] = values - 273.15
                    elif name == "r":
                        fields["humidite_850"] = values
                    elif name == "gh":
                        fields["geopotentiel_850"] = values
                elif level_type == "isobaricInhPa" and level == 300 and name in ("u", "v"):
                    wind_300[name] = values * 3.6
                elif name == "tp":
                    # Deux cumuls par fichier : depuis le début du run (0-N) et depuis la dernière remise à zéro ;
                    # on garde celui qui commence le plus tôt.
                    start = int(str(codes_get(gid, "stepRange")).split("-")[0])
                    if rain is None or start < rain[0]:
                        rain = (start, values)
            finally:
                codes_release(gid)
    # Jet stream : vent à 300 hPa (km/h), vitesse et composantes.
    if "u" in wind_300 and "v" in wind_300:
        fields["jet_stream"] = np.hypot(wind_300["u"], wind_300["v"])
        fields["vent_300_u"] = wind_300["u"]
        fields["vent_300_v"] = wind_300["v"]
    return fields, rain


def to_mercator(values: np.ndarray) -> np.ndarray:
    """Grille régulière lat/lon (lignes sud → nord, pas 0,25°) → lignes Mercator du cadre (nord → sud)."""
    rows = (ROW_LATS - BOUNDS["south"]) / STEP
    r0 = np.clip(np.floor(rows).astype(int), 0, values.shape[0] - 2)
    weight = (rows - r0)[:, None]
    return values[r0] * (1 - weight) + values[r0 + 1] * weight


def write_probe(values: np.ndarray, destination: Path) -> None:
    grid = to_mercator(values).astype(np.float64)
    valid = np.isfinite(grid)
    minimum = float(np.nanmin(grid)) if valid.any() else 0.0
    maximum = float(np.nanmax(grid)) if valid.any() else 1.0
    if not maximum > minimum:
        maximum = minimum + 1.0
    encoded = np.full(grid.shape, 65535, dtype="<u2")
    encoded[valid] = np.rint((grid[valid] - minimum) / (maximum - minimum) * 65534.0).astype("<u2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHff", b"CEV1", grid.shape[1], grid.shape[0], minimum, maximum)
    with destination.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
        compressed.write(header)
        compressed.write(encoded.tobytes(order="C"))


def build(run: datetime, hours: int, output: Path) -> None:
    root = output / "maps-europe"
    steps = []
    cumulative: dict[int, np.ndarray] = {}
    previous_lead: int | None = None
    with tempfile.TemporaryDirectory() as work:
        for lead in lead_hours(hours):
            grib = Path(work) / f"f{lead:03d}.grb2"
            download_step(run, lead, grib)
            fields, rain = read_fields(grib)
            grib.unlink()
            for required in ("pression", "temperature_850", "humidite_850", "geopotentiel_850"):
                if required not in fields:
                    raise RuntimeError(f"Champ {required} absent de l'échéance +{lead} h")
            if fields["pression"].shape[1] != WIDTH:
                raise RuntimeError(f"Grille inattendue : {fields['pression'].shape}")
            # Pluie depuis l'échéance précédente, d'après le cumul depuis le début du run.
            if rain is not None:
                start, values = rain
                cumulative[lead] = values if start == 0 else cumulative.get(start, np.zeros_like(values)) + values
            if previous_lead is not None and lead in cumulative:
                fields["pluie_1h"] = np.maximum(0.0, cumulative[lead] - cumulative.get(previous_lead, np.zeros_like(cumulative[lead])))
            probes = {}
            for key, values in fields.items():
                relative = f"maps-europe/values/{key}/{lead:03d}.hkv.gz"
                write_probe(values, output / relative)
                probes[key] = relative
            steps.append({"lead_hour": lead, "valid_time": iso(run + timedelta(hours=lead)), "probes": probes})
            LOGGER.info("+%s h : %s", lead, ", ".join(sorted(probes)))
            previous_lead = lead
            time.sleep(DELAY_BETWEEN_REQUESTS_S)
    index = {
        "model": "GFS 0,25° (NOAA / NCEP)",
        "run_time": iso(run),
        "generated_at": iso(datetime.now(timezone.utc)),
        "bounds": BOUNDS,
        "grid": {"width": WIDTH, "height": HEIGHT, "projection": "mercator"},
        "steps": steps,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Run %s publié jusqu'à +%s h (%s échéances)", iso(run), hours, len(steps))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--forecast-hours", type=int, default=360)
    parser.add_argument("--current-index-url", default=DEFAULT_CURRENT_INDEX_URL)
    parser.add_argument("--force", action="store_true", help="reconstruire même si le run est déjà publié")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    choice = select_run(args.forecast_hours, args.current_index_url, args.force)
    if choice is None:
        return
    run, hours = choice
    build(run, hours, args.output_dir)


if __name__ == "__main__":
    main()
