# -*- coding: utf-8 -*-
"""
prediccion_maxima_v11_backtesting_auto_colab.py
Modelo robusto para predicción de marcadores de fútbol internacional.

V11: agrega backtesting automático y optimización ligera de pesos.

La V11 conserva anti-blowout, coherencia xG/Elo y marcador recomendado por lectura; además permite correr una validación histórica temporal para elegir pesos con menor log loss sin ajustarse manualmente a uno o dos partidos.

Integra:
- results.csv de martj42/international_results
- manual_results.csv opcional para partidos nuevos todavía no publicados
- Elo interno calculado desde resultados históricos
- Elo externo opcional/automático desde eloratings.net
- cuotas/odds opcionales desde variables de entorno, The Odds API o odds.csv
- ajustes por lesiones/alineaciones/contexto desde variables de entorno o team_news.csv
- Dixon-Coles para corregir marcadores bajos
- lectura por clusters
- marcador recomendado por lectura, además del marcador modal
- backtesting automático temporal y optimización ligera de pesos

Uso en Colab:
!pip -q install pandas numpy scikit-learn lxml html5lib beautifulsoup4
os.environ["RUN_BACKTEST"] = "True"  # opcional
!python prediccion_maxima_v11_backtesting_auto_colab.py
"""

import math
import os
import re
import json
import warnings
from collections import defaultdict
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==========================================================
# CONFIGURACIÓN DEL PARTIDO
# ==========================================================

HOME_TEAM = os.getenv("HOME_TEAM", "Bosnia and Herzegovina")
AWAY_TEAM = os.getenv("AWAY_TEAM", "Qatar")
MATCH_DATE = os.getenv("MATCH_DATE", "2026-06-24")   # formato YYYY-MM-DD
NEUTRAL = os.getenv("NEUTRAL", "True").strip().lower() in ["1", "true", "sí", "si", "yes"]
TOURNAMENT = os.getenv("TOURNAMENT", "FIFA World Cup")

# Configuración del modelo
LOOKBACK_YEARS = 10
HALF_LIFE_YEARS = 3.0
MAX_GOALS = 8
BASE_HOME_ADVANTAGE_ELO = 55

# Pesos del ensamble
# V7: el Elo externo se usa con más peso porque corrige sesgos por rivales débiles/fuertes.
EXTERNAL_ELO_WEIGHT = float(os.getenv("EXTERNAL_ELO_WEIGHT", "0.65"))
INTERNAL_ELO_WEIGHT = float(os.getenv("INTERNAL_ELO_WEIGHT", str(1.0 - EXTERNAL_ELO_WEIGHT)))
MARKET_BLEND_WEIGHT = float(os.getenv("MARKET_BLEND_WEIGHT", "0.25"))       # peso de cuotas si existen
ELO_RESULT_BLEND_WEIGHT = float(os.getenv("ELO_RESULT_BLEND_WEIGHT", "0.34")) # V9: mezcla 1X2 final con Elo un poco más fuerte
CURRENT_TOURNAMENT_BOOST = float(os.getenv("CURRENT_TOURNAMENT_BOOST", "3.0"))
OPPONENT_STRENGTH_IMPACT = float(os.getenv("OPPONENT_STRENGTH_IMPACT", "0.18"))
# V11/V9: las goleadas extremas no deben dominar el modelo. Un 6-0 se trata como máximo +3/-3.
BLOWOUT_CAP = int(float(os.getenv("BLOWOUT_CAP", "3")))
BLOWOUT_IMPACT = float(os.getenv("BLOWOUT_IMPACT", "0.025"))
CURRENT_TOURNAMENT_GD_WEIGHT = float(os.getenv("CURRENT_TOURNAMENT_GD_WEIGHT", "0.030"))

# V9: coherencia entre favorito por Elo y goles esperados.
# Evita casos donde el modelo dice que un equipo es favorito por fuerza,
# pero le asigna menos xG que al rival por una goleada reciente aislada.
ELO_XG_COHERENCE_THRESHOLD = float(os.getenv("ELO_XG_COHERENCE_THRESHOLD", "70"))
ELO_XG_COHERENCE_STRENGTH = float(os.getenv("ELO_XG_COHERENCE_STRENGTH", "0.35"))
ELO_XG_COHERENCE_MAX_SHIFT = float(os.getenv("ELO_XG_COHERENCE_MAX_SHIFT", "0.25"))
TEAM_NEWS_MAX_IMPACT = 0.18       # límite para no sobreajustar lesiones/alineaciones

# Backtesting automático opcional.
# En Colab puedes activarlo con:
# os.environ["RUN_BACKTEST"] = "True"
RUN_BACKTEST = os.getenv("RUN_BACKTEST", "False").strip().lower() in ["1", "true", "sí", "si", "yes"]
BACKTEST_START = os.getenv("BACKTEST_START", "2023-01-01")
BACKTEST_END = os.getenv("BACKTEST_END", MATCH_DATE)
BACKTEST_MAX_MATCHES = int(float(os.getenv("BACKTEST_MAX_MATCHES", "120")))
BACKTEST_GRID = os.getenv("BACKTEST_GRID", "quick").strip().lower()  # off, quick, wide
BACKTEST_TOURNAMENT_FILTER = os.getenv("BACKTEST_TOURNAMENT_FILTER", "").strip()
BACKTEST_USE_EXTERNAL_ELO = os.getenv("BACKTEST_USE_EXTERNAL_ELO", "False").strip().lower() in ["1", "true", "sí", "si", "yes"]
BACKTEST_OPTIMIZE_BY = os.getenv("BACKTEST_OPTIMIZE_BY", "logloss").strip().lower()  # logloss, rps, brier

# URLs
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
ELO_URLS = [
    "https://www.eloratings.net/2026_World_Cup",
    "https://www.eloratings.net/",
]

# The Odds API es opcional. Si tienes API key, ponla en Colab con os.environ["ODDS_API_KEY"].
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
ODDS_API_REGIONS = os.getenv("ODDS_API_REGIONS", "us,uk,eu").strip()
ODDS_API_MARKETS = os.getenv("ODDS_API_MARKETS", "h2h").strip()
ODDS_API_SPORT_KEY = os.getenv("ODDS_API_SPORT_KEY", "AUTO").strip()
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# Nombres alternativos para empatar fuentes externas
TEAM_ALIASES = {
    "Bosnia": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia and Hercegovina": "Bosnia and Herzegovina",
    "Czech Republic": "Czechia",
    "Ivory Coast": "Ivory Coast",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "DR Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "D.R. Congo": "DR Congo",
    "USA": "United States",
    "United States of America": "United States",
    "South Korea": "South Korea",
    "Korea Republic": "South Korea",
    "UAE": "United Arab Emirates",
    "Cape Verde Islands": "Cape Verde",
    "Curaçao": "Curacao",
}

# ==========================================================
# UTILIDADES
# ==========================================================

def normalize_team_name(name: str) -> str:
    if pd.isna(name):
        return ""
    s = str(name).strip()
    s = re.sub(r"\s+", " ", s)
    return TEAM_ALIASES.get(s, s)


def safe_float(x, default=np.nan):
    try:
        if pd.isna(x):
            return default
        return float(str(x).replace(",", "").strip())
    except Exception:
        return default


def cap_goal_diff(gd: float, cap: Optional[int] = None) -> float:
    """
    V11/V9: limita diferencias extremas para evitar que una goleada aislada
    domine forma, torneo actual y diagnóstico.
    Ejemplo: +6 se usa como +3; -6 se usa como -3.

    Nota V11: el cap se lee dinámicamente para que el backtesting
    pueda cambiar BLOWOUT_CAP sin reiniciar el script.
    """
    if cap is None:
        cap = BLOWOUT_CAP
    return float(np.clip(float(gd), -abs(cap), abs(cap)))


def tournament_weight(tournament: str) -> float:
    name = str(tournament).lower()
    if "fifa world cup" in name and "qualification" not in name:
        return 1.55
    if "qualification" in name or "qualifier" in name:
        return 1.15
    important = [
        "uefa euro", "copa américa", "copa america", "africa cup",
        "asian cup", "gold cup", "nations league", "confederations cup",
        "copa centroamericana", "afc asian cup"
    ]
    if any(w in name for w in important):
        return 1.25
    if "friendly" in name:
        return 0.70
    return 1.00


def recency_weight(match_date: pd.Timestamp, event_date: pd.Timestamp, half_life_years: float = HALF_LIFE_YEARS) -> float:
    days_old = max((match_date - event_date).days, 0)
    half_life_days = max(365.25 * half_life_years, 1)
    return 0.5 ** (days_old / half_life_days)


def poisson_pmf(k: int, lam: float) -> float:
    lam = max(float(lam), 1e-9)
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def expected_score_elo(ra: float, rb: float) -> float:
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def match_result(home_score: int, away_score: int) -> float:
    if home_score > away_score:
        return 1.0
    if home_score == away_score:
        return 0.5
    return 0.0


def implied_probs_from_odds(home_odds: float, draw_odds: float, away_odds: float) -> Optional[Dict[str, float]]:
    vals = [home_odds, draw_odds, away_odds]
    if any(pd.isna(v) or v <= 1 for v in vals):
        return None
    raw = np.array([1/home_odds, 1/draw_odds, 1/away_odds], dtype=float)
    probs = raw / raw.sum()
    return {"home": float(probs[0]), "draw": float(probs[1]), "away": float(probs[2])}

# ==========================================================
# CARGA DE DATOS
# ==========================================================

def load_results() -> pd.DataFrame:
    local_file = Path("results.csv")
    try:
        print("Descargando results.csv actualizado desde GitHub...")
        df = pd.read_csv(RESULTS_URL)
        df.to_csv("results.csv", index=False)
        print("OK: results.csv descargado.")
    except Exception as e:
        if local_file.exists():
            print(f"No pude descargar GitHub; usando archivo local: {local_file} ({e})")
            df = pd.read_csv(local_file)
        else:
            raise RuntimeError("No pude descargar results.csv y no existe archivo local.")

    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df["home_team"] = df["home_team"].map(normalize_team_name)
    df["away_team"] = df["away_team"].map(normalize_team_name)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    if "neutral" not in df.columns:
        df["neutral"] = False
    if df["neutral"].dtype != bool:
        df["neutral"] = df["neutral"].astype(str).str.lower().str.strip().map({"true": True, "false": False})
    df["neutral"] = df["neutral"].fillna(False).astype(bool)
    if "tournament" not in df.columns:
        df["tournament"] = "Unknown"
    return df


def merge_manual_results(df: pd.DataFrame) -> pd.DataFrame:
    manual_path = Path("manual_results.csv")
    if not manual_path.exists():
        return df
    print("Detecté manual_results.csv: agregando resultados manuales...")
    manual = pd.read_csv(manual_path)
    manual.columns = [c.strip() for c in manual.columns]
    manual["date"] = pd.to_datetime(manual["date"], errors="coerce")
    manual["home_team"] = manual["home_team"].map(normalize_team_name)
    manual["away_team"] = manual["away_team"].map(normalize_team_name)
    if "neutral" not in manual.columns:
        manual["neutral"] = True
    if "city" not in manual.columns:
        manual["city"] = "Unknown"
    if "country" not in manual.columns:
        manual["country"] = "Unknown"
    if "tournament" not in manual.columns:
        manual["tournament"] = TOURNAMENT
    combined = pd.concat([df, manual[df.columns.intersection(manual.columns)]], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["date", "home_team", "away_team", "tournament"],
        keep="last"
    )
    print(f"OK: {len(manual)} resultado(s) manual(es) leído(s).")
    return combined

# ==========================================================
# ELO INTERNO
# ==========================================================

def build_internal_elo(matches: pd.DataFrame) -> Dict[str, float]:
    ratings = defaultdict(lambda: 1500.0)
    matches = matches.sort_values("date")

    for row in matches.itertuples(index=False):
        home = row.home_team
        away = row.away_team
        hs = int(row.home_score)
        aw = int(row.away_score)
        neutral = bool(row.neutral)
        tournament = getattr(row, "tournament", "Unknown")
        home_adv = 0 if neutral else BASE_HOME_ADVANTAGE_ELO
        rh = ratings[home] + home_adv
        ra = ratings[away]
        exp_h = expected_score_elo(rh, ra)
        res_h = match_result(hs, aw)
        gd = abs(hs - aw)
        margin = 1.0 if gd == 0 else math.log(gd + 1) * (2.2 / ((abs(rh - ra) * 0.001) + 2.2))
        k = 26 * tournament_weight(tournament)
        change = k * margin * (res_h - exp_h)
        ratings[home] += change
        ratings[away] -= change

    return dict(ratings)

# ==========================================================
# ELO EXTERNO: archivo local o scrape de eloratings.net
# ==========================================================

def parse_external_elo_table(df: pd.DataFrame) -> Dict[str, float]:
    """Intenta detectar columnas de equipo y rating en tablas scrapeadas."""
    if df is None or df.empty:
        return {}

    tmp = df.copy()
    tmp.columns = [str(c).strip() for c in tmp.columns]
    # Flatten MultiIndex columns if needed
    if isinstance(df.columns, pd.MultiIndex):
        tmp.columns = [" ".join([str(x) for x in c if str(x) != "nan"]).strip() for c in df.columns]

    # Crear candidatos de columnas
    cols = list(tmp.columns)
    team_col = None
    rating_col = None

    for c in cols:
        cl = c.lower()
        if team_col is None and any(k in cl for k in ["team", "country", "name"]):
            team_col = c
        if rating_col is None and (cl in ["r", "rating", "elo"] or "rating" in cl or cl.endswith(" r")):
            rating_col = c

    # Heurística si no encontró nombres claros
    if team_col is None:
        for c in cols:
            sample = tmp[c].astype(str).head(30).str.cat(sep=" ")
            if any(t in sample for t in ["Spain", "Argentina", "France", "Qatar", "Bosnia"]):
                team_col = c
                break

    if rating_col is None:
        numeric_cols = []
        for c in cols:
            vals = pd.to_numeric(tmp[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
            # ratings suelen estar aprox entre 800 y 2300
            good = vals.between(800, 2300).sum()
            if good >= max(3, len(vals) * 0.25):
                numeric_cols.append((c, good))
        if numeric_cols:
            rating_col = numeric_cols[0][0]

    if team_col is None or rating_col is None:
        return {}

    out = {}
    for _, row in tmp.iterrows():
        team = normalize_team_name(row.get(team_col, ""))
        elo = safe_float(row.get(rating_col, np.nan))
        if team and not pd.isna(elo) and 800 <= elo <= 2400:
            out[team] = float(elo)
    return out


def parse_international_football_country_page(team: str) -> Dict[str, float]:
    """
    Fallback más estable que pd.read_html(eloratings.net).
    Lee el perfil del país en international-football.net, que muestra:
    Elo Score, Elo Ranking, Attack y Defence.
    """
    import requests
    from bs4 import BeautifulSoup
    from urllib.parse import urlencode

    candidates = [team]
    # Variantes útiles para que el sitio encuentre el país.
    if team == "Bosnia and Herzegovina":
        candidates += ["Bosnia & Herzegovina", "Bosnia Herzegovina", "Bosnia"]
    if team == "United States":
        candidates += ["USA", "United States of America"]
    if team == "Czechia":
        candidates += ["Czech Republic"]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }

    for q in candidates:
        url = "https://www.international-football.net/country?" + urlencode({"team": q})
        try:
            r = requests.get(url, headers=headers, timeout=20)
            if r.status_code != 200 or not r.text.strip():
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            text = soup.get_text("\n", strip=True)

            # Elo Score 1596 / Attack 82 / Defence 59 aparecen como texto.
            elo_m = re.search(r"Elo\s+Score\s*([0-9]{3,4})", text, flags=re.I)
            attack_m = re.search(r"Attack\s*([0-9]{1,3})", text, flags=re.I)
            defense_m = re.search(r"Defen[cs]e\s*([0-9]{1,3})", text, flags=re.I)

            if elo_m:
                out = {"elo": float(elo_m.group(1))}
                if attack_m:
                    out["attack"] = float(attack_m.group(1))
                if defense_m:
                    out["defense"] = float(defense_m.group(1))
                return out
        except Exception:
            continue
    return {}


def load_external_elo() -> Dict[str, float]:
    """
    Carga Elo externo.
    Orden:
    1) external_elo.csv si existe.
    2) international-football.net por equipo, más estable para Colab.
    3) eloratings.net como intento secundario.
    """
    local = Path("external_elo.csv")
    if local.exists():
        try:
            print("Detecté external_elo.csv: usando Elo externo local...")
            ext = pd.read_csv(local)
            ext.columns = [c.strip().lower() for c in ext.columns]
            team_col = "team" if "team" in ext.columns else ext.columns[0]
            elo_col = "elo" if "elo" in ext.columns else None
            if elo_col is None:
                for c in ext.columns:
                    if c != team_col and pd.to_numeric(ext[c], errors="coerce").notna().sum() > 0:
                        elo_col = c
                        break
            ratings = {}
            for _, r in ext.iterrows():
                team = normalize_team_name(r[team_col])
                elo = safe_float(r[elo_col])
                if team and not pd.isna(elo):
                    ratings[team] = float(elo)
            print(f"OK: {len(ratings)} Elo externos leídos desde external_elo.csv.")
            return ratings
        except Exception as e:
            print(f"No pude leer external_elo.csv: {e}")

    # Fallback recomendado: leer los 2 perfiles concretos del partido.
    print("Intentando leer Elo externo desde international-football.net...")
    ratings = {}
    extra_info = {}
    for team in [HOME_TEAM, AWAY_TEAM]:
        parsed = parse_international_football_country_page(team)
        if parsed.get("elo"):
            team_n = normalize_team_name(team)
            ratings[team_n] = float(parsed["elo"])
            extra_info[team_n] = parsed

    if len(ratings) >= 2:
        pd.DataFrame([
            {
                "team": team,
                "elo": vals.get("elo"),
                "attack": vals.get("attack"),
                "defense": vals.get("defense"),
            }
            for team, vals in extra_info.items()
        ]).to_csv("external_elo_cache.csv", index=False)
        print(f"OK: Elo externo obtenido para {len(ratings)} equipos desde international-football.net.")
        for team, vals in extra_info.items():
            details = f"Elo {vals.get('elo'):.0f}"
            if vals.get("attack") is not None:
                details += f", ataque {vals.get('attack'):.0f}"
            if vals.get("defense") is not None:
                details += f", defensa {vals.get('defense'):.0f}"
            print(f"- {team}: {details}")
        return ratings
    else:
        print("No se pudo obtener Elo suficiente desde international-football.net.")

    # Intento secundario con eloratings.net. Puede fallar por estructura/Cloudflare/no tablas.
    for url in ELO_URLS:
        try:
            print(f"Intentando leer Elo externo desde: {url}")
            tables = pd.read_html(url)
            merged = {}
            for t in tables:
                parsed = parse_external_elo_table(t)
                merged.update(parsed)
            if len(merged) >= 20:
                print(f"OK: {len(merged)} ratings Elo externos obtenidos.")
                pd.DataFrame([{"team": k, "elo": v} for k, v in merged.items()]).to_csv("external_elo_cache.csv", index=False)
                return merged
            else:
                print(f"La tabla no tuvo suficientes equipos detectables ({len(merged)}).")
        except Exception as e:
            print(f"No pude leer {url}: {e}")

    print("No hay Elo externo utilizable. Continuaré con Elo interno.")
    return {}

# ==========================================================
# ODDS / CUOTAS OPCIONALES
# ==========================================================

def _get_env_float(name: str) -> Optional[float]:
    val = os.getenv(name, "").strip()
    if not val:
        return None
    try:
        return float(val.replace(",", "."))
    except Exception:
        return None


def load_odds_from_env() -> Optional[Dict[str, float]]:
    """Permite no crear odds.csv. Usa variables de entorno de Colab."""
    h = _get_env_float("HOME_ODDS")
    d = _get_env_float("DRAW_ODDS")
    a = _get_env_float("AWAY_ODDS")
    if h and d and a:
        probs = implied_probs_from_odds(h, d, a)
        if probs:
            print("OK: cuotas leídas desde variables HOME_ODDS, DRAW_ODDS, AWAY_ODDS.")
            return probs
    return None


def load_odds_from_csv() -> Optional[Dict[str, float]]:
    path = Path("odds.csv")
    if not path.exists():
        return None
    try:
        odds = pd.read_csv(path)
        odds.columns = [c.strip().lower() for c in odds.columns]
        row = odds.iloc[0]
        aliases = {
            "home": ["home_odds", "home", "h", "1", "avg_h", "avgh", "maxh"],
            "draw": ["draw_odds", "draw", "d", "x", "avg_d", "avgd", "maxd"],
            "away": ["away_odds", "away", "a", "2", "avg_a", "avga", "maxa"],
        }
        vals = {}
        for key, names in aliases.items():
            for n in names:
                if n in odds.columns:
                    vals[key] = safe_float(row[n])
                    break
        if set(vals.keys()) != {"home", "draw", "away"}:
            print("odds.csv existe, pero no encontré home/draw/away odds.")
            return None
        probs = implied_probs_from_odds(vals["home"], vals["draw"], vals["away"])
        if probs:
            print("OK: odds.csv leído y convertido a probabilidades sin overround.")
            return probs
    except Exception as e:
        print(f"No pude leer odds.csv: {e}")
    return None


def _http_get_json(url: str, params: Dict[str, str]) -> Optional[object]:
    try:
        import requests
        r = requests.get(url, params=params, timeout=20)
        if r.status_code != 200:
            print(f"The Odds API respondió {r.status_code}: {r.text[:180]}")
            return None
        return r.json()
    except Exception as e:
        print(f"No pude consultar The Odds API: {e}")
        return None


def discover_odds_sport_keys() -> List[str]:
    """Busca sport keys activos de fútbol internacional/mundial en The Odds API."""
    if not ODDS_API_KEY:
        return []
    if ODDS_API_SPORT_KEY and ODDS_API_SPORT_KEY.upper() != "AUTO":
        return [ODDS_API_SPORT_KEY]

    data = _http_get_json(f"{ODDS_API_BASE}/sports", {"apiKey": ODDS_API_KEY})
    if not data:
        # Fallback probable para Mundial si el endpoint de deportes falla.
        return ["soccer_fifa_world_cup"]

    candidates = []
    priority_words = ["world cup", "fifa", "international"]
    for sport in data:
        key = str(sport.get("key", ""))
        title = str(sport.get("title", ""))
        group = str(sport.get("group", ""))
        active = sport.get("active", True)
        text = f"{key} {title} {group}".lower()
        if active and "soccer" in text and any(w in text for w in priority_words):
            candidates.append(key)

    if "soccer_fifa_world_cup" not in candidates:
        candidates.append("soccer_fifa_world_cup")
    return list(dict.fromkeys(candidates))


def _name_match(a: str, b: str) -> bool:
    a = normalize_team_name(a).lower()
    b = normalize_team_name(b).lower()
    if a == b:
        return True
    # Manejo suave para nombres de selecciones con variantes.
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio() >= 0.78


def parse_event_odds(event: Dict[str, object], home_team: str, away_team: str) -> Optional[Dict[str, float]]:
    event_home = str(event.get("home_team", ""))
    event_away = str(event.get("away_team", ""))
    teams_text = " ".join([event_home, event_away] + [str(x) for x in event.get("teams", [])])
    if not (_name_match(home_team, teams_text) and _name_match(away_team, teams_text)):
        if not ((_name_match(home_team, event_home) or _name_match(home_team, event_away)) and (_name_match(away_team, event_home) or _name_match(away_team, event_away))):
            return None

    h_prices, d_prices, a_prices = [], [], []
    for book in event.get("bookmakers", []) or []:
        for market in book.get("markets", []) or []:
            if market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes", []) or []:
                name = str(outcome.get("name", ""))
                price = safe_float(outcome.get("price", np.nan))
                if pd.isna(price) or price <= 1:
                    continue
                if name.lower() == "draw":
                    d_prices.append(price)
                elif _name_match(name, home_team):
                    h_prices.append(price)
                elif _name_match(name, away_team):
                    a_prices.append(price)
    if h_prices and d_prices and a_prices:
        # Promedio robusto: mediana de casas para evitar outliers.
        h, d, a = float(np.median(h_prices)), float(np.median(d_prices)), float(np.median(a_prices))
        probs = implied_probs_from_odds(h, d, a)
        if probs:
            print(f"OK: cuotas automáticas desde The Odds API: H={h:.2f}, D={d:.2f}, A={a:.2f}")
            return probs
    return None


def load_odds_from_api() -> Optional[Dict[str, float]]:
    if not ODDS_API_KEY:
        return None
    keys = discover_odds_sport_keys()
    if not keys:
        return None
    for key in keys:
        print(f"Buscando cuotas automáticas en The Odds API sport_key={key}...")
        url = f"{ODDS_API_BASE}/sports/{key}/odds"
        params = {
            "apiKey": ODDS_API_KEY,
            "regions": ODDS_API_REGIONS,
            "markets": ODDS_API_MARKETS,
            "oddsFormat": "decimal",
            "dateFormat": "iso",
        }
        data = _http_get_json(url, params)
        if not isinstance(data, list):
            continue
        for event in data:
            probs = parse_event_odds(event, HOME_TEAM, AWAY_TEAM)
            if probs:
                return probs
    print("No encontré cuotas automáticas para este partido. Continuaré sin mercado.")
    return None


def load_odds() -> Optional[Dict[str, float]]:
    """Orden de prioridad: variables Colab > The Odds API > odds.csv."""
    return load_odds_from_env() or load_odds_from_api() or load_odds_from_csv()

# ==========================================================
# TEAM NEWS / LESIONES / ALINEACIONES OPCIONALES
# ==========================================================

def _bounded_mult(value: Optional[float], default: float = 1.0) -> float:
    if value is None or pd.isna(value):
        value = default
    return float(np.clip(value, 1-TEAM_NEWS_MAX_IMPACT, 1+TEAM_NEWS_MAX_IMPACT))


def load_team_news_from_env() -> Dict[str, Dict[str, float]]:
    """
    Permite no crear team_news.csv. Usa variables de entorno:
    HOME_ATTACK_MULT, HOME_DEFENSE_CONCEDE_MULT, HOME_OVERALL_MULT,
    AWAY_ATTACK_MULT, AWAY_DEFENSE_CONCEDE_MULT, AWAY_OVERALL_MULT.

    También acepta TEAM_NEWS_JSON con formato:
    {
      "Bosnia and Herzegovina": {"attack_mult":1.0,"defense_concede_mult":1.0,"overall_mult":1.0},
      "Qatar": {"attack_mult":0.96,"defense_concede_mult":1.08,"overall_mult":0.97}
    }
    """
    raw_json = os.getenv("TEAM_NEWS_JSON", "").strip()
    if raw_json:
        try:
            data = json.loads(raw_json)
            out = {}
            for team, vals in data.items():
                team_n = normalize_team_name(team)
                out[team_n] = {
                    "attack_mult": _bounded_mult(safe_float(vals.get("attack_mult", 1.0), 1.0)),
                    "defense_concede_mult": _bounded_mult(safe_float(vals.get("defense_concede_mult", 1.0), 1.0)),
                    "overall_mult": _bounded_mult(safe_float(vals.get("overall_mult", 1.0), 1.0)),
                }
            print(f"OK: team news leído desde TEAM_NEWS_JSON para {len(out)} equipo(s).")
            return out
        except Exception as e:
            print(f"TEAM_NEWS_JSON no es válido: {e}")

    mapping = {
        HOME_TEAM: {
            "attack_mult": _bounded_mult(_get_env_float("HOME_ATTACK_MULT"), 1.0),
            "defense_concede_mult": _bounded_mult(_get_env_float("HOME_DEFENSE_CONCEDE_MULT"), 1.0),
            "overall_mult": _bounded_mult(_get_env_float("HOME_OVERALL_MULT"), 1.0),
        },
        AWAY_TEAM: {
            "attack_mult": _bounded_mult(_get_env_float("AWAY_ATTACK_MULT"), 1.0),
            "defense_concede_mult": _bounded_mult(_get_env_float("AWAY_DEFENSE_CONCEDE_MULT"), 1.0),
            "overall_mult": _bounded_mult(_get_env_float("AWAY_OVERALL_MULT"), 1.0),
        },
    }
    # Solo reporta si hubo algún ajuste distinto a 1.00.
    changed = any(abs(v[k] - 1.0) > 1e-9 for v in mapping.values() for k in v)
    if changed:
        print("OK: ajustes de alineaciones/lesiones leídos desde variables de Colab.")
        return mapping
    return {}


def load_team_news_from_csv() -> Dict[str, Dict[str, float]]:
    path = Path("team_news.csv")
    if not path.exists():
        return {}
    try:
        news = pd.read_csv(path)
        news.columns = [c.strip().lower() for c in news.columns]
        if "team" not in news.columns:
            print("team_news.csv existe, pero le falta columna team.")
            return {}
        out = {}
        for _, row in news.iterrows():
            team = normalize_team_name(row["team"])
            attack = _bounded_mult(safe_float(row.get("attack_mult", 1.0), 1.0))
            defense = _bounded_mult(safe_float(row.get("defense_concede_mult", 1.0), 1.0))
            overall = _bounded_mult(safe_float(row.get("overall_mult", 1.0), 1.0))
            out[team] = {"attack_mult": attack, "defense_concede_mult": defense, "overall_mult": overall}
        print(f"OK: team_news.csv leído para {len(out)} equipo(s).")
        return out
    except Exception as e:
        print(f"No pude leer team_news.csv: {e}")
        return {}


def load_team_news() -> Dict[str, Dict[str, float]]:
    """Orden de prioridad: variables Colab/JSON > team_news.csv."""
    return load_team_news_from_env() or load_team_news_from_csv()

# ==========================================================
# ESTADÍSTICAS DE EQUIPO
# ==========================================================

def weighted_team_stats(team: str, recent: pd.DataFrame, match_date: pd.Timestamp, base_goals: float) -> Dict[str, float]:
    team = normalize_team_name(team)
    tm = recent[(recent["home_team"] == team) | (recent["away_team"] == team)].copy()
    if tm.empty:
        return {
            "matches": 0, "gf": base_goals, "ga": base_goals,
            "ppg_last5": 1.0, "ppg_last10": 1.0,
            "gf_last5": base_goals, "ga_last5": base_goals,
            "rest_days": 6.0,
        }

    gfs, gas, weights = [], [], []
    for row in tm.itertuples(index=False):
        is_home = row.home_team == team
        gf = int(row.home_score) if is_home else int(row.away_score)
        ga = int(row.away_score) if is_home else int(row.home_score)
        w = recency_weight(match_date, row.date) * tournament_weight(row.tournament)
        # boost si es el mismo torneo y mismo año
        if str(row.tournament).lower() == TOURNAMENT.lower() and row.date.year == match_date.year:
            w *= CURRENT_TOURNAMENT_BOOST
        gfs.append(gf)
        gas.append(ga)
        weights.append(w)

    gf_avg = float(np.average(gfs, weights=weights))
    ga_avg = float(np.average(gas, weights=weights))

    def points_for(df_slice):
        pts = 0
        gf_list, ga_list = [], []
        for r in df_slice.itertuples(index=False):
            is_home = r.home_team == team
            gf = int(r.home_score) if is_home else int(r.away_score)
            ga = int(r.away_score) if is_home else int(r.home_score)
            gf_list.append(gf)
            ga_list.append(ga)
            if gf > ga:
                pts += 3
            elif gf == ga:
                pts += 1
        n = max(len(df_slice), 1)
        return pts/n, np.mean(gf_list) if gf_list else base_goals, np.mean(ga_list) if ga_list else base_goals

    last5 = tm.sort_values("date").tail(5)
    last10 = tm.sort_values("date").tail(10)
    ppg5, gf5, ga5 = points_for(last5)
    ppg10, _, _ = points_for(last10)
    last_date = tm["date"].max()
    rest_days = max((match_date - last_date).days, 0) if not pd.isna(last_date) else 6

    return {
        "matches": len(tm), "gf": gf_avg, "ga": ga_avg,
        "ppg_last5": float(ppg5), "ppg_last10": float(ppg10),
        "gf_last5": float(gf5), "ga_last5": float(ga5),
        "rest_days": float(rest_days),
    }


def smooth(value: float, sample_size: int, prior: float, strength: float = 12.0) -> float:
    return ((value * sample_size) + (prior * strength)) / (sample_size + strength)


def team_recent_context(team: str,
                        recent: pd.DataFrame,
                        match_date: pd.Timestamp,
                        internal_elo: Dict[str, float],
                        base_goals: float) -> Dict[str, float]:
    """
    V7: contexto adicional para reducir sesgos.
    - Fuerza promedio de rivales: evita inflar a equipos que golean rivales débiles.
    - Forma del torneo actual: pesa lo que ya pasó en la misma copa.
    - Último partido: detecta goleadas recientes que suelen revelar problemas defensivos.
    """
    team = normalize_team_name(team)
    tm = recent[(recent["home_team"] == team) | (recent["away_team"] == team)].copy()
    if tm.empty:
        return {
            "avg_opp_elo": 1500.0,
            "opp_quality_mult": 1.0,
            "last5_gd_per_match": 0.0,
            "current_tournament_gd_per_match": 0.0,
            "current_tournament_ga_per_match": base_goals,
            "last_match_gd": 0.0,
            "last_match_ga": base_goals,
        }

    opp_elos, weights, goal_diffs, gas = [], [], [], []
    for row in tm.itertuples(index=False):
        is_home = row.home_team == team
        opp = row.away_team if is_home else row.home_team
        gf = int(row.home_score) if is_home else int(row.away_score)
        ga = int(row.away_score) if is_home else int(row.home_score)
        w = recency_weight(match_date, row.date) * tournament_weight(row.tournament)
        if str(row.tournament).lower() == TOURNAMENT.lower() and row.date.year == match_date.year:
            w *= CURRENT_TOURNAMENT_BOOST
        opp_elos.append(float(internal_elo.get(opp, 1500.0)))
        weights.append(w)
        goal_diffs.append(cap_goal_diff(gf - ga))
        gas.append(ga)

    avg_opp_elo = float(np.average(opp_elos, weights=weights)) if weights else 1500.0
    # Si el equipo enfrentó rivales fuertes, sus números se vuelven más creíbles.
    # Si enfrentó rivales débiles, se encoge su ataque y se castiga un poco su defensa.
    opp_quality_mult = float(np.clip(1 + ((avg_opp_elo - 1500.0) / 400.0) * OPPONENT_STRENGTH_IMPACT, 0.88, 1.12))

    ordered = tm.sort_values("date")
    last5 = ordered.tail(5)
    gd5 = []
    for r in last5.itertuples(index=False):
        is_home = r.home_team == team
        gf = int(r.home_score) if is_home else int(r.away_score)
        ga = int(r.away_score) if is_home else int(r.home_score)
        gd5.append(cap_goal_diff(gf - ga))
    last5_gd = float(np.mean(gd5)) if gd5 else 0.0

    ct = ordered[(ordered["tournament"].astype(str).str.lower() == TOURNAMENT.lower()) & (ordered["date"].dt.year == match_date.year)]
    ct_gd, ct_ga = [], []
    for r in ct.itertuples(index=False):
        is_home = r.home_team == team
        gf = int(r.home_score) if is_home else int(r.away_score)
        ga = int(r.away_score) if is_home else int(r.home_score)
        ct_gd.append(cap_goal_diff(gf - ga))
        ct_ga.append(ga)
    current_tournament_gd = float(np.mean(ct_gd)) if ct_gd else 0.0
    current_tournament_ga = float(np.mean(ct_ga)) if ct_ga else base_goals

    last = ordered.tail(1)
    if len(last):
        r = next(last.itertuples(index=False))
        is_home = r.home_team == team
        gf = int(r.home_score) if is_home else int(r.away_score)
        ga = int(r.away_score) if is_home else int(r.home_score)
        last_match_gd = cap_goal_diff(gf - ga)
        last_match_ga = float(ga)
    else:
        last_match_gd = 0.0
        last_match_ga = base_goals

    return {
        "avg_opp_elo": avg_opp_elo,
        "opp_quality_mult": opp_quality_mult,
        "last5_gd_per_match": last5_gd,
        "current_tournament_gd_per_match": current_tournament_gd,
        "current_tournament_ga_per_match": current_tournament_ga,
        "last_match_gd": last_match_gd,
        "last_match_ga": last_match_ga,
    }

# ==========================================================
# MODELO DE GOLES ESPERADOS
# ==========================================================

def compute_lambdas(history: pd.DataFrame,
                    home_team: str,
                    away_team: str,
                    match_date: pd.Timestamp,
                    neutral: bool,
                    internal_elo: Dict[str, float],
                    external_elo: Dict[str, float],
                    team_news: Dict[str, Dict[str, float]]) -> Tuple[float, float, Dict[str, object]]:

    recent_start = match_date - pd.DateOffset(years=LOOKBACK_YEARS)
    recent = history[history["date"] >= recent_start].copy()
    if recent.empty:
        recent = history.copy()

    base_goals = (recent["home_score"].sum() + recent["away_score"].sum()) / max(2 * len(recent), 1)
    base_goals = float(np.clip(base_goals, 0.8, 2.0))

    hstats = weighted_team_stats(home_team, recent, match_date, base_goals)
    astats = weighted_team_stats(away_team, recent, match_date, base_goals)
    hctx = team_recent_context(home_team, recent, match_date, internal_elo, base_goals)
    actx = team_recent_context(away_team, recent, match_date, internal_elo, base_goals)

    home_gf = smooth(hstats["gf"], hstats["matches"], base_goals)
    home_ga = smooth(hstats["ga"], hstats["matches"], base_goals)
    away_gf = smooth(astats["gf"], astats["matches"], base_goals)
    away_ga = smooth(astats["ga"], astats["matches"], base_goals)

    home_attack = home_gf / base_goals
    home_def_weak = home_ga / base_goals
    away_attack = away_gf / base_goals
    away_def_weak = away_ga / base_goals

    # V7: ajuste por fuerza de rivales.
    # Evita que equipos con muchos partidos ante rivales débiles inflen ataque/defensa.
    home_attack *= hctx["opp_quality_mult"]
    away_attack *= actx["opp_quality_mult"]
    home_def_weak /= hctx["opp_quality_mult"]
    away_def_weak /= actx["opp_quality_mult"]

    lh = base_goals * home_attack * away_def_weak
    la = base_goals * away_attack * home_def_weak

    # Localía
    if not neutral:
        lh *= 1.09
        la *= 0.94

    # Elo interno + externo
    ih = internal_elo.get(home_team, 1500.0)
    ia = internal_elo.get(away_team, 1500.0)
    internal_diff = ih - ia
    if not neutral:
        internal_diff += BASE_HOME_ADVANTAGE_ELO

    eh = external_elo.get(home_team)
    ea = external_elo.get(away_team)
    if eh is not None and ea is not None:
        external_diff = eh - ea
        if not neutral:
            external_diff += BASE_HOME_ADVANTAGE_ELO
        elo_diff = (INTERNAL_ELO_WEIGHT * internal_diff) + (EXTERNAL_ELO_WEIGHT * external_diff)
        elo_source = "interno + externo"
    else:
        elo_diff = internal_diff
        elo_source = "interno"

    # V7: Elo más influyente. En V6 el Elo apenas movía lambdas y podía perder contra promedios inflados.
    elo_factor = math.exp(elo_diff / 900)
    lh *= elo_factor ** 0.52
    la *= elo_factor ** -0.52

    # Forma reciente
    form_diff = (0.60 * (hstats["ppg_last5"] - astats["ppg_last5"])) + (0.40 * (hstats["ppg_last10"] - astats["ppg_last10"]))
    form_home = float(np.clip(1 + form_diff * 0.035, 0.87, 1.13))
    form_away = float(np.clip(1 - form_diff * 0.035, 0.87, 1.13))
    lh *= form_home
    la *= form_away

    # Descanso: penaliza mucho descanso corto; poco impacto si ambos descansaron similar
    rest_diff = hstats["rest_days"] - astats["rest_days"]
    rest_factor_home = float(np.clip(1 + rest_diff * 0.010, 0.94, 1.06))
    rest_factor_away = float(np.clip(1 - rest_diff * 0.010, 0.94, 1.06))
    lh *= rest_factor_home
    la *= rest_factor_away

    # V8: forma específica del torneo actual, con GD capado para no sobrepremiar goleadas.
    ct_diff = hctx["current_tournament_gd_per_match"] - actx["current_tournament_gd_per_match"]
    ct_factor = float(np.clip(1 + ct_diff * CURRENT_TOURNAMENT_GD_WEIGHT, 0.90, 1.10))
    lh *= ct_factor
    la /= ct_factor

    # Si el rival viene de recibir goleada, aumenta la expectativa ofensiva del oponente.
    if actx["last_match_gd"] <= -3:
        boost = 1 + min(0.12, abs(actx["last_match_gd"]) * BLOWOUT_IMPACT)
        lh *= boost
        la *= 0.97
    if hctx["last_match_gd"] <= -3:
        boost = 1 + min(0.12, abs(hctx["last_match_gd"]) * BLOWOUT_IMPACT)
        la *= boost
        lh *= 0.97

    # Team news / lesiones / alineaciones manuales
    hn = team_news.get(home_team, {"attack_mult": 1.0, "defense_concede_mult": 1.0, "overall_mult": 1.0})
    an = team_news.get(away_team, {"attack_mult": 1.0, "defense_concede_mult": 1.0, "overall_mult": 1.0})

    lh *= hn["attack_mult"] * an["defense_concede_mult"] * math.sqrt(hn["overall_mult"]) / math.sqrt(an["overall_mult"])
    la *= an["attack_mult"] * hn["defense_concede_mult"] * math.sqrt(an["overall_mult"]) / math.sqrt(hn["overall_mult"])

    # ==========================================================
    # V9: AJUSTE DE COHERENCIA XG VS FAVORITO POR ELO
    # ==========================================================
    # Preserva el total esperado, pero corrige contradicciones fuertes:
    # si Elo dice que el local es claramente superior y aun así queda con
    # menos xG, movemos una parte controlada del xG hacia el favorito.
    # Esto evita que un 6-0 ante rival débil incline demasiado el ataque rival.
    xg_coherence_applied = False
    xg_coherence_delta = 0.0
    total_xg_pre_coherence = max(lh + la, 0.10)

    if elo_diff > ELO_XG_COHERENCE_THRESHOLD and lh < la:
        target_home_share = float(np.clip(0.50 + (elo_diff / 1800.0), 0.54, 0.68))
        target_lh = total_xg_pre_coherence * target_home_share
        delta = (target_lh - lh) * ELO_XG_COHERENCE_STRENGTH
        delta = float(np.clip(delta, 0.0, ELO_XG_COHERENCE_MAX_SHIFT))
        lh += delta
        la -= delta
        xg_coherence_applied = delta > 0
        xg_coherence_delta = delta

    elif elo_diff < -ELO_XG_COHERENCE_THRESHOLD and la < lh:
        target_away_share = float(np.clip(0.50 + (abs(elo_diff) / 1800.0), 0.54, 0.68))
        target_la = total_xg_pre_coherence * target_away_share
        delta = (target_la - la) * ELO_XG_COHERENCE_STRENGTH
        delta = float(np.clip(delta, 0.0, ELO_XG_COHERENCE_MAX_SHIFT))
        la += delta
        lh -= delta
        xg_coherence_applied = delta > 0
        xg_coherence_delta = -delta

    # Evitar extremos
    lh = float(np.clip(lh, 0.15, 4.75))
    la = float(np.clip(la, 0.15, 4.75))

    info = {
        "base_goals": base_goals,
        "home_stats": hstats,
        "away_stats": astats,
        "home_context": hctx,
        "away_context": actx,
        "internal_elo_home": ih,
        "internal_elo_away": ia,
        "external_elo_home": eh,
        "external_elo_away": ea,
        "elo_source": elo_source,
        "elo_diff_used": elo_diff,
        "xg_coherence_applied": xg_coherence_applied,
        "xg_coherence_delta": xg_coherence_delta,
        "form_diff": form_diff,
        "rest_diff": rest_diff,
    }
    return lh, la, info

# ==========================================================
# DIXON-COLES + MATRIZ DE MARCADORES
# ==========================================================

def dixon_coles_tau(x: int, y: int, lh: float, la: float, rho: float) -> float:
    # Corrección estándar para marcadores bajos
    if x == 0 and y == 0:
        return 1 - (lh * la * rho)
    if x == 0 and y == 1:
        return 1 + (lh * rho)
    if x == 1 and y == 0:
        return 1 + (la * rho)
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0


def score_matrix(lh: float, la: float, rho: float = -0.08, max_goals: int = MAX_GOALS) -> pd.DataFrame:
    rows = []
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = poisson_pmf(h, lh) * poisson_pmf(a, la) * dixon_coles_tau(h, a, lh, la, rho)
            p = max(p, 0.0)
            rows.append({"home_goals": h, "away_goals": a, "prob": p})
    sm = pd.DataFrame(rows)
    sm["prob"] = sm["prob"] / sm["prob"].sum()
    return sm.sort_values("prob", ascending=False).reset_index(drop=True)


def outcome_probs(scores: pd.DataFrame) -> Dict[str, float]:
    return {
        "home": float(scores.loc[scores.home_goals > scores.away_goals, "prob"].sum()),
        "draw": float(scores.loc[scores.home_goals == scores.away_goals, "prob"].sum()),
        "away": float(scores.loc[scores.home_goals < scores.away_goals, "prob"].sum()),
    }




def elo_result_target_probs(elo_diff: float, draw_prob: float) -> Dict[str, float]:
    """
    Convierte diferencia Elo a una distribución 1X2 suave.
    Mantiene el empate estimado por el modelo y redistribuye el no-empate por Elo.
    """
    draw_prob = float(np.clip(draw_prob, 0.18, 0.34))
    p_home_no_draw = expected_score_elo(1500.0 + elo_diff, 1500.0)
    return {
        "home": (1.0 - draw_prob) * p_home_no_draw,
        "draw": draw_prob,
        "away": (1.0 - draw_prob) * (1.0 - p_home_no_draw),
    }

def blend_scores_with_market(scores: pd.DataFrame, market_probs: Dict[str, float], market_weight: float = MARKET_BLEND_WEIGHT) -> pd.DataFrame:
    if not market_probs:
        return scores
    model = outcome_probs(scores)
    target = {
        k: (1 - market_weight) * model[k] + market_weight * market_probs[k]
        for k in ["home", "draw", "away"]
    }
    out = scores.copy()
    masks = {
        "home": out.home_goals > out.away_goals,
        "draw": out.home_goals == out.away_goals,
        "away": out.home_goals < out.away_goals,
    }
    for k, mask in masks.items():
        current = out.loc[mask, "prob"].sum()
        if current > 0:
            out.loc[mask, "prob"] *= target[k] / current
    out["prob"] = out["prob"] / out["prob"].sum()
    return out.sort_values("prob", ascending=False).reset_index(drop=True)

# ==========================================================
# RHO DIXON-COLES: calibración ligera
# ==========================================================

def calibrate_rho_light(history: pd.DataFrame, base_goals: float) -> float:
    """
    Calibración simple con frecuencia de marcadores bajos recientes.
    Evita backtest pesado pero corrige si el entorno reciente genera más/menos empates bajos.
    """
    recent = history.sort_values("date").tail(1500).copy()
    if recent.empty:
        return -0.08
    actual_low_draws = ((recent.home_score == recent.away_score) & (recent.home_score <= 1)).mean()
    actual_00 = ((recent.home_score == 0) & (recent.away_score == 0)).mean()
    # Probabilidad base independiente con lambdas promedio
    p00 = poisson_pmf(0, base_goals) * poisson_pmf(0, base_goals)
    p11 = poisson_pmf(1, base_goals) * poisson_pmf(1, base_goals)
    base_low_draws = p00 + p11
    # Si hay más empates bajos reales de lo esperado, rho más negativo incrementa 0-0/1-1 relativo.
    delta = actual_low_draws - base_low_draws
    rho = -0.08 - (delta * 0.65) - ((actual_00 - p00) * 0.35)
    return float(np.clip(rho, -0.18, 0.08))

# ==========================================================
# SALIDA
# ==========================================================

def print_prediction(scores: pd.DataFrame, lh: float, la: float, info: Dict[str, object], market_probs: Optional[Dict[str, float]], rho: float):
    probs = outcome_probs(scores)
    over15 = float(scores.loc[(scores.home_goals + scores.away_goals) > 1.5, "prob"].sum())
    over25 = float(scores.loc[(scores.home_goals + scores.away_goals) > 2.5, "prob"].sum())
    btts = float(scores.loc[(scores.home_goals > 0) & (scores.away_goals > 0), "prob"].sum())
    clean_home = float(scores.loc[scores.away_goals == 0, "prob"].sum())
    clean_away = float(scores.loc[scores.home_goals == 0, "prob"].sum())

    h1 = float(scores.loc[(scores.home_goals > scores.away_goals) & ((scores.home_goals - scores.away_goals) == 1), "prob"].sum())
    h2 = float(scores.loc[(scores.home_goals > scores.away_goals) & ((scores.home_goals - scores.away_goals) >= 2), "prob"].sum())
    a1 = float(scores.loc[(scores.away_goals > scores.home_goals) & ((scores.away_goals - scores.home_goals) == 1), "prob"].sum())
    low = float(scores.loc[(scores.home_goals + scores.away_goals) <= 2, "prob"].sum())
    med = float(scores.loc[((scores.home_goals + scores.away_goals) >= 3) & ((scores.home_goals + scores.away_goals) <= 4), "prob"].sum())

    print("\n" + "=" * 74)
    print("PREDICCIÓN MÁXIMA V11 | HISTÓRICO + ELO + RIVALES + TORNEO + ODDS + BACKTEST")
    print("=" * 74)
    print(f"Partido: {HOME_TEAM} vs {AWAY_TEAM}")
    print(f"Fecha de predicción: {MATCH_DATE}")
    print(f"Cancha neutral: {'Sí' if NEUTRAL else 'No'}")
    print(f"Torneo: {TOURNAMENT}")

    print("\nElo usado:")
    print(f"- Fuente: {info['elo_source']}")
    print(f"- Elo interno {HOME_TEAM}: {info['internal_elo_home']:.0f}")
    print(f"- Elo interno {AWAY_TEAM}: {info['internal_elo_away']:.0f}")
    if info.get("external_elo_home") is not None and info.get("external_elo_away") is not None:
        print(f"- Elo externo {HOME_TEAM}: {info['external_elo_home']:.0f}")
        print(f"- Elo externo {AWAY_TEAM}: {info['external_elo_away']:.0f}")
    print(f"- Diferencia Elo ponderada usada: {info['elo_diff_used']:.1f}")
    print(f"- Anti-blowout: GD máximo usado ±{BLOWOUT_CAP}; peso GD torneo {CURRENT_TOURNAMENT_GD_WEIGHT:.3f}; peso Elo final {ELO_RESULT_BLEND_WEIGHT:.2f}")
    if info.get("xg_coherence_applied"):
        direction = HOME_TEAM if info.get("xg_coherence_delta", 0) > 0 else AWAY_TEAM
        print(f"- Coherencia xG/Elo aplicada hacia {direction}: ajuste {abs(info.get('xg_coherence_delta', 0)):.2f} xG")
    else:
        print("- Coherencia xG/Elo: sin ajuste necesario")

    print("\nGoles esperados finales:")
    print(f"- {HOME_TEAM}: {lh:.2f}")
    print(f"- {AWAY_TEAM}: {la:.2f}")
    print(f"- Total esperado: {lh + la:.2f}")
    print(f"- Rho Dixon-Coles calibrado: {rho:.3f}")

    print("\nProbabilidades generales:")
    print(f"- Gana {HOME_TEAM}: {probs['home']*100:.2f}%")
    print(f"- Empate: {probs['draw']*100:.2f}%")
    print(f"- Gana {AWAY_TEAM}: {probs['away']*100:.2f}%")
    print(f"- Más de 1.5 goles: {over15*100:.2f}%")
    print(f"- Más de 2.5 goles: {over25*100:.2f}%")
    print(f"- Ambos anotan: {btts*100:.2f}%")
    print(f"- {HOME_TEAM} deja en cero a {AWAY_TEAM}: {clean_home*100:.2f}%")
    print(f"- {AWAY_TEAM} deja en cero a {HOME_TEAM}: {clean_away*100:.2f}%")

    if market_probs:
        print("\nSeñal de mercado integrada:")
        print(f"- Mercado {HOME_TEAM}: {market_probs['home']*100:.2f}%")
        print(f"- Mercado empate: {market_probs['draw']*100:.2f}%")
        print(f"- Mercado {AWAY_TEAM}: {market_probs['away']*100:.2f}%")
        print(f"- Peso usado para mercado: {MARKET_BLEND_WEIGHT*100:.0f}%")

    print("\nMarcadores más probables:")
    for _, x in scores.head(14).iterrows():
        print(f"{HOME_TEAM} {int(x.home_goals)} - {int(x.away_goals)} {AWAY_TEAM} | {x.prob*100:.2f}%")

    # =========================
    # MARCADOR RECOMENDADO POR LECTURA
    # =========================
    # El marcador modal es el escenario individual más probable, pero en fútbol
    # puede ser un empate bajo aunque el modelo global favorezca a un equipo.
    # Esta lectura elige el marcador más coherente con el favorito 1X2, siempre
    # que no esté demasiado lejos del marcador modal.
    modal = scores.iloc[0]
    modal_prob = float(modal.prob)
    recommended_reason = "marcador modal"

    if probs["home"] > probs["draw"] and probs["home"] > probs["away"]:
        coherent_scores = scores[
            (scores.home_goals > scores.away_goals) &
            (scores.prob >= modal_prob * 0.60)
        ]
        recommended_reason = f"{HOME_TEAM} es favorito global"
    elif probs["away"] > probs["draw"] and probs["away"] > probs["home"]:
        coherent_scores = scores[
            (scores.away_goals > scores.home_goals) &
            (scores.prob >= modal_prob * 0.60)
        ]
        recommended_reason = f"{AWAY_TEAM} es favorito global"
    else:
        coherent_scores = scores[
            (scores.home_goals == scores.away_goals) &
            (scores.prob >= modal_prob * 0.60)
        ]
        recommended_reason = "empate es el escenario global más fuerte"

    if len(coherent_scores) > 0:
        recommended_score = coherent_scores.iloc[0]
    else:
        recommended_score = modal
        recommended_reason = "ningún marcador coherente quedó suficientemente cerca del modal"

    print("\nMarcador recomendado por lectura:")
    print(
        f"{HOME_TEAM} {int(recommended_score.home_goals)} - "
        f"{int(recommended_score.away_goals)} {AWAY_TEAM}"
        f" | {float(recommended_score.prob) * 100:.2f}%"
    )
    print(f"- Motivo: {recommended_reason}.")
    print(
        "- Nota: el marcador modal es el más probable individualmente; "
        "el recomendado combina marcador probable + favorito 1X2."
    )

    print("\nLectura por clusters:")
    print(f"- Victoria de {HOME_TEAM} por 1 gol: {h1*100:.2f}%")
    print(f"- Victoria de {HOME_TEAM} por 2+ goles: {h2*100:.2f}%")
    print(f"- Victoria de {AWAY_TEAM} por 1 gol: {a1*100:.2f}%")
    print(f"- Partido de 0 a 2 goles totales: {low*100:.2f}%")
    print(f"- Partido de 3 a 4 goles totales: {med*100:.2f}%")

    best = max(probs, key=probs.get)
    print("\nPronóstico interpretado:")
    if best == "home":
        if h1 > h2:
            print(f"{HOME_TEAM} es favorito, pero el escenario dominante es victoria corta o empate.")
        else:
            print(f"{HOME_TEAM} es favorito y el modelo ve posibilidad real de ventaja por 2+ goles.")
    elif best == "draw":
        print("El empate es el resultado global más fuerte; prioriza marcadores cerrados.")
    else:
        print(f"{AWAY_TEAM} aparece con ventaja global; revisa si la señal de mercado o team_news empujó el ajuste.")

    print("\nDiagnóstico de datos:")
    hs = info["home_stats"]
    ast = info["away_stats"]
    print(f"- Partidos recientes usados {HOME_TEAM}: {hs['matches']}")
    print(f"- Partidos recientes usados {AWAY_TEAM}: {ast['matches']}")
    print(f"- Forma últimos 5, {HOME_TEAM}: {hs['ppg_last5']:.2f} pts/partido")
    print(f"- Forma últimos 5, {AWAY_TEAM}: {ast['ppg_last5']:.2f} pts/partido")
    print(f"- Días de descanso {HOME_TEAM}: {hs['rest_days']:.0f}")
    print(f"- Días de descanso {AWAY_TEAM}: {ast['rest_days']:.0f}")
    hctx = info.get("home_context", {})
    actx = info.get("away_context", {})
    if hctx and actx:
        print(f"- Rival promedio Elo {HOME_TEAM}: {hctx.get('avg_opp_elo', 1500):.0f}")
        print(f"- Rival promedio Elo {AWAY_TEAM}: {actx.get('avg_opp_elo', 1500):.0f}")
        print(f"- GD torneo actual {HOME_TEAM}: {hctx.get('current_tournament_gd_per_match', 0):.2f}")
        print(f"- GD torneo actual {AWAY_TEAM}: {actx.get('current_tournament_gd_per_match', 0):.2f}")
        print(f"- GD último partido {HOME_TEAM}: {hctx.get('last_match_gd', 0):.0f}")
        print(f"- GD último partido {AWAY_TEAM}: {actx.get('last_match_gd', 0):.0f}")

    print("\nArchivos opcionales que puedes agregar para hacerlo más fuerte:")
    print("- odds.csv: home_odds, draw_odds, away_odds")
    print("- team_news.csv: team, attack_mult, defense_concede_mult, overall_mult, notes")
    print("- external_elo.csv: team, elo  (si quieres reemplazar/forzar Elo externo)")
    print("- manual_results.csv: resultados nuevos ya terminados")

    print("\nImportante:")
    print("El modelo no garantiza marcador exacto. Lo más estable es el cluster: 1X2, goles esperados,")
    print("top 5 marcadores, ambos anotan y rango de goles. Las lesiones/alineaciones se integran")
    print("si las configuras por variables o CSV. Automatizar lesiones reales requiere una API deportiva confiable.")


# ==========================================================
# V11: BACKTESTING AUTOMÁTICO + OPTIMIZACIÓN LIGERA
# ==========================================================

def actual_outcome_label(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def rps_score_1x2(probs: Dict[str, float], actual: str) -> float:
    """Ranked Probability Score para 1X2 en orden home-draw-away."""
    order = ["home", "draw", "away"]
    p = np.array([probs.get(k, 0.0) for k in order], dtype=float)
    y = np.array([1.0 if actual == k else 0.0 for k in order], dtype=float)
    return float(np.sum((np.cumsum(p) - np.cumsum(y)) ** 2) / (len(order) - 1))


def brier_score_1x2(probs: Dict[str, float], actual: str) -> float:
    order = ["home", "draw", "away"]
    return float(np.mean([(probs.get(k, 0.0) - (1.0 if actual == k else 0.0)) ** 2 for k in order]))


def apply_model_params(params: Dict[str, float]) -> None:
    """Aplica pesos globales para que compute_lambdas use los parámetros probados."""
    global BLOWOUT_CAP, CURRENT_TOURNAMENT_GD_WEIGHT, ELO_RESULT_BLEND_WEIGHT
    global ELO_XG_COHERENCE_STRENGTH, ELO_XG_COHERENCE_THRESHOLD, ELO_XG_COHERENCE_MAX_SHIFT

    if "BLOWOUT_CAP" in params:
        BLOWOUT_CAP = int(params["BLOWOUT_CAP"])
    if "CURRENT_TOURNAMENT_GD_WEIGHT" in params:
        CURRENT_TOURNAMENT_GD_WEIGHT = float(params["CURRENT_TOURNAMENT_GD_WEIGHT"])
    if "ELO_RESULT_BLEND_WEIGHT" in params:
        ELO_RESULT_BLEND_WEIGHT = float(params["ELO_RESULT_BLEND_WEIGHT"])
    if "ELO_XG_COHERENCE_STRENGTH" in params:
        ELO_XG_COHERENCE_STRENGTH = float(params["ELO_XG_COHERENCE_STRENGTH"])
    if "ELO_XG_COHERENCE_THRESHOLD" in params:
        ELO_XG_COHERENCE_THRESHOLD = float(params["ELO_XG_COHERENCE_THRESHOLD"])
    if "ELO_XG_COHERENCE_MAX_SHIFT" in params:
        ELO_XG_COHERENCE_MAX_SHIFT = float(params["ELO_XG_COHERENCE_MAX_SHIFT"])


def get_backtest_grid() -> List[Dict[str, float]]:
    """Grid compacto: evita probar cientos de combinaciones y sobreajustar."""
    current = {
        "name": "current",
        "BLOWOUT_CAP": BLOWOUT_CAP,
        "CURRENT_TOURNAMENT_GD_WEIGHT": CURRENT_TOURNAMENT_GD_WEIGHT,
        "ELO_RESULT_BLEND_WEIGHT": ELO_RESULT_BLEND_WEIGHT,
        "ELO_XG_COHERENCE_STRENGTH": ELO_XG_COHERENCE_STRENGTH,
        "ELO_XG_COHERENCE_THRESHOLD": ELO_XG_COHERENCE_THRESHOLD,
        "ELO_XG_COHERENCE_MAX_SHIFT": ELO_XG_COHERENCE_MAX_SHIFT,
    }

    if BACKTEST_GRID == "off":
        return [current]

    quick = [
        current,
        {**current, "name": "conservador_elo", "BLOWOUT_CAP": 2, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.015, "ELO_RESULT_BLEND_WEIGHT": 0.40, "ELO_XG_COHERENCE_STRENGTH": 0.30},
        {**current, "name": "balanceado", "BLOWOUT_CAP": 3, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.025, "ELO_RESULT_BLEND_WEIGHT": 0.34, "ELO_XG_COHERENCE_STRENGTH": 0.35},
        {**current, "name": "torneo_moderado", "BLOWOUT_CAP": 3, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.040, "ELO_RESULT_BLEND_WEIGHT": 0.30, "ELO_XG_COHERENCE_STRENGTH": 0.35},
        {**current, "name": "coherencia_fuerte", "BLOWOUT_CAP": 3, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.030, "ELO_RESULT_BLEND_WEIGHT": 0.38, "ELO_XG_COHERENCE_STRENGTH": 0.50},
        {**current, "name": "coherencia_suave", "BLOWOUT_CAP": 3, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.030, "ELO_RESULT_BLEND_WEIGHT": 0.30, "ELO_XG_COHERENCE_STRENGTH": 0.20},
        {**current, "name": "anti_goleada_fuerte", "BLOWOUT_CAP": 2, "CURRENT_TOURNAMENT_GD_WEIGHT": 0.020, "ELO_RESULT_BLEND_WEIGHT": 0.36, "ELO_XG_COHERENCE_STRENGTH": 0.40},
    ]

    if BACKTEST_GRID == "quick":
        return quick

    # Wide sigue siendo razonable; no es un grid enorme para no tardar demasiado en Colab.
    wide = []
    for cap in [2, 3, 4]:
        for gd_w in [0.015, 0.030, 0.045]:
            for elo_w in [0.28, 0.34, 0.42]:
                for coh in [0.20, 0.35, 0.50]:
                    wide.append({
                        **current,
                        "name": f"cap{cap}_gd{gd_w:.3f}_elo{elo_w:.2f}_coh{coh:.2f}",
                        "BLOWOUT_CAP": cap,
                        "CURRENT_TOURNAMENT_GD_WEIGHT": gd_w,
                        "ELO_RESULT_BLEND_WEIGHT": elo_w,
                        "ELO_XG_COHERENCE_STRENGTH": coh,
                    })
    return wide


def select_backtest_matches(df: pd.DataFrame, prediction_match_date: pd.Timestamp) -> pd.DataFrame:
    start = pd.to_datetime(BACKTEST_START)
    end = pd.to_datetime(BACKTEST_END) if BACKTEST_END else prediction_match_date

    # Por defecto, no usa partidos del día objetivo ni posteriores.
    end = min(end, prediction_match_date)
    test = df[(df["date"] >= start) & (df["date"] < end)].copy()

    if BACKTEST_TOURNAMENT_FILTER:
        pattern = BACKTEST_TOURNAMENT_FILTER.lower()
        test = test[test["tournament"].astype(str).str.lower().str.contains(pattern, na=False)]

    test = test.sort_values("date")
    if BACKTEST_MAX_MATCHES > 0 and len(test) > BACKTEST_MAX_MATCHES:
        test = test.tail(BACKTEST_MAX_MATCHES)
    return test.reset_index(drop=True)


def predict_for_backtest_match(full_df: pd.DataFrame,
                               row: pd.Series,
                               external_elo_for_backtest: Optional[Dict[str, float]] = None) -> Optional[Dict[str, object]]:
    match_date = pd.to_datetime(row["date"])
    home = normalize_team_name(row["home_team"])
    away = normalize_team_name(row["away_team"])
    neutral = bool(row.get("neutral", True))

    history = full_df[full_df["date"] < match_date].copy()
    if len(history) < 500:
        return None

    teams = set(history["home_team"]).union(set(history["away_team"]))
    if home not in teams or away not in teams:
        return None

    internal_elo = build_internal_elo(history)
    external_elo = external_elo_for_backtest or {}
    team_news = {}

    try:
        lh, la, info = compute_lambdas(
            history=history,
            home_team=home,
            away_team=away,
            match_date=match_date,
            neutral=neutral,
            internal_elo=internal_elo,
            external_elo=external_elo,
            team_news=team_news,
        )
        rho = calibrate_rho_light(history, info["base_goals"])
        scores = score_matrix(lh, la, rho=rho, max_goals=MAX_GOALS)
        pre_probs = outcome_probs(scores)
        elo_target = elo_result_target_probs(info["elo_diff_used"], pre_probs["draw"])
        scores = blend_scores_with_market(scores, elo_target, market_weight=ELO_RESULT_BLEND_WEIGHT)
        probs = outcome_probs(scores)
    except Exception:
        return None

    actual = actual_outcome_label(int(row["home_score"]), int(row["away_score"]))
    pred = max(probs, key=probs.get)
    p_actual = max(probs.get(actual, 1e-12), 1e-12)

    top1 = scores.iloc[0]
    top3 = scores.head(3)
    top5 = scores.head(5)
    actual_h = int(row["home_score"])
    actual_a = int(row["away_score"])

    exact_top1 = int(int(top1.home_goals) == actual_h and int(top1.away_goals) == actual_a)
    exact_top3 = int(((top3.home_goals.astype(int) == actual_h) & (top3.away_goals.astype(int) == actual_a)).any())
    exact_top5 = int(((top5.home_goals.astype(int) == actual_h) & (top5.away_goals.astype(int) == actual_a)).any())

    return {
        "date": match_date.date().isoformat(),
        "home_team": home,
        "away_team": away,
        "home_score": actual_h,
        "away_score": actual_a,
        "tournament": row.get("tournament", ""),
        "actual": actual,
        "predicted": pred,
        "p_home": probs["home"],
        "p_draw": probs["draw"],
        "p_away": probs["away"],
        "logloss": -math.log(p_actual),
        "brier": brier_score_1x2(probs, actual),
        "rps": rps_score_1x2(probs, actual),
        "hit_1x2": int(pred == actual),
        "lambda_home": lh,
        "lambda_away": la,
        "mae_goals": (abs(lh - actual_h) + abs(la - actual_a)) / 2,
        "top1_score": f"{int(top1.home_goals)}-{int(top1.away_goals)}",
        "exact_top1": exact_top1,
        "exact_top3": exact_top3,
        "exact_top5": exact_top5,
    }


def summarize_backtest_results(results: pd.DataFrame, params: Dict[str, float]) -> Dict[str, object]:
    if results.empty:
        return {"name": params.get("name", "params"), "n": 0}

    return {
        "name": params.get("name", "params"),
        "n": int(len(results)),
        "accuracy_1x2": float(results["hit_1x2"].mean()),
        "logloss": float(results["logloss"].mean()),
        "brier": float(results["brier"].mean()),
        "rps": float(results["rps"].mean()),
        "mae_goals": float(results["mae_goals"].mean()),
        "exact_top1": float(results["exact_top1"].mean()),
        "exact_top3": float(results["exact_top3"].mean()),
        "exact_top5": float(results["exact_top5"].mean()),
        "BLOWOUT_CAP": params["BLOWOUT_CAP"],
        "CURRENT_TOURNAMENT_GD_WEIGHT": params["CURRENT_TOURNAMENT_GD_WEIGHT"],
        "ELO_RESULT_BLEND_WEIGHT": params["ELO_RESULT_BLEND_WEIGHT"],
        "ELO_XG_COHERENCE_STRENGTH": params["ELO_XG_COHERENCE_STRENGTH"],
        "ELO_XG_COHERENCE_THRESHOLD": params["ELO_XG_COHERENCE_THRESHOLD"],
        "ELO_XG_COHERENCE_MAX_SHIFT": params["ELO_XG_COHERENCE_MAX_SHIFT"],
    }


def choose_best_backtest_row(summary: pd.DataFrame) -> pd.Series:
    metric = BACKTEST_OPTIMIZE_BY
    if metric not in ["logloss", "rps", "brier"]:
        metric = "logloss"

    # En empate de métrica, preferimos mayor accuracy y mejor top5.
    ranked = summary.sort_values(
        by=[metric, "accuracy_1x2", "exact_top5"],
        ascending=[True, False, False]
    )
    return ranked.iloc[0]


def run_backtest_and_optimize(full_df: pd.DataFrame, prediction_match_date: pd.Timestamp) -> Optional[Dict[str, float]]:
    print("\n" + "=" * 74)
    print("BACKTESTING AUTOMÁTICO V11")
    print("=" * 74)
    print("Probando pesos con partidos pasados, usando solo datos anteriores a cada partido.")
    print("Por defecto NO usa Elo externo en backtest para evitar contaminación temporal.")

    test_matches = select_backtest_matches(full_df, prediction_match_date)
    if test_matches.empty:
        print("No encontré partidos suficientes para backtesting. Se mantienen los pesos actuales.")
        return None

    print(f"Partidos de prueba: {len(test_matches)}")
    print(f"Ventana: {test_matches['date'].min().date()} a {test_matches['date'].max().date()}")
    if BACKTEST_TOURNAMENT_FILTER:
        print(f"Filtro torneo: {BACKTEST_TOURNAMENT_FILTER}")

    external_elo_for_backtest = load_external_elo() if BACKTEST_USE_EXTERNAL_ELO else {}
    if BACKTEST_USE_EXTERNAL_ELO:
        print("Aviso: BACKTEST_USE_EXTERNAL_ELO=True puede contaminar pruebas históricas si el Elo externo es actual.")

    original_params = {
        "BLOWOUT_CAP": BLOWOUT_CAP,
        "CURRENT_TOURNAMENT_GD_WEIGHT": CURRENT_TOURNAMENT_GD_WEIGHT,
        "ELO_RESULT_BLEND_WEIGHT": ELO_RESULT_BLEND_WEIGHT,
        "ELO_XG_COHERENCE_STRENGTH": ELO_XG_COHERENCE_STRENGTH,
        "ELO_XG_COHERENCE_THRESHOLD": ELO_XG_COHERENCE_THRESHOLD,
        "ELO_XG_COHERENCE_MAX_SHIFT": ELO_XG_COHERENCE_MAX_SHIFT,
    }

    all_summaries = []
    best_detail = None
    best_name = None

    grid = get_backtest_grid()
    print(f"Combinaciones de pesos: {len(grid)}")

    for idx, params in enumerate(grid, start=1):
        apply_model_params(params)
        rows = []
        for _, match in test_matches.iterrows():
            pred = predict_for_backtest_match(full_df, match, external_elo_for_backtest)
            if pred is not None:
                pred["params_name"] = params.get("name", f"params_{idx}")
                rows.append(pred)

        detail = pd.DataFrame(rows)
        summary = summarize_backtest_results(detail, params)
        all_summaries.append(summary)

        print(
            f"[{idx}/{len(grid)}] {params.get('name', 'params')}: "
            f"n={summary.get('n', 0)}, "
            f"acc={summary.get('accuracy_1x2', 0)*100:.1f}%, "
            f"logloss={summary.get('logloss', np.nan):.3f}, "
            f"top5={summary.get('exact_top5', 0)*100:.1f}%"
        )

        if best_detail is None or (summary.get(BACKTEST_OPTIMIZE_BY, np.inf) < pd.DataFrame([summarize_backtest_results(best_detail, {"name": best_name, **original_params})]).iloc[0].get(BACKTEST_OPTIMIZE_BY, np.inf)):
            best_detail = detail.copy()
            best_name = params.get("name", "params")

    summary_df = pd.DataFrame(all_summaries)
    if summary_df.empty or summary_df["n"].max() == 0:
        print("Backtest sin predicciones válidas. Se mantienen los pesos actuales.")
        apply_model_params(original_params)
        return None

    best = choose_best_backtest_row(summary_df)
    best_params = {
        "BLOWOUT_CAP": int(best["BLOWOUT_CAP"]),
        "CURRENT_TOURNAMENT_GD_WEIGHT": float(best["CURRENT_TOURNAMENT_GD_WEIGHT"]),
        "ELO_RESULT_BLEND_WEIGHT": float(best["ELO_RESULT_BLEND_WEIGHT"]),
        "ELO_XG_COHERENCE_STRENGTH": float(best["ELO_XG_COHERENCE_STRENGTH"]),
        "ELO_XG_COHERENCE_THRESHOLD": float(best["ELO_XG_COHERENCE_THRESHOLD"]),
        "ELO_XG_COHERENCE_MAX_SHIFT": float(best["ELO_XG_COHERENCE_MAX_SHIFT"]),
    }

    summary_df = summary_df.sort_values(BACKTEST_OPTIMIZE_BY, ascending=True)
    summary_df.to_csv("backtest_summary.csv", index=False)
    if best_detail is not None and not best_detail.empty:
        best_detail.to_csv("backtest_match_results.csv", index=False)

    pd.DataFrame([best_params]).to_csv("backtest_best_params.csv", index=False)

    print("\nMejores pesos encontrados:")
    print(f"- Perfil: {best['name']}")
    print(f"- Optimizado por: {BACKTEST_OPTIMIZE_BY}")
    print(f"- Accuracy 1X2: {best['accuracy_1x2']*100:.2f}%")
    print(f"- Log loss: {best['logloss']:.3f}")
    print(f"- Brier: {best['brier']:.3f}")
    print(f"- RPS: {best['rps']:.3f}")
    print(f"- Top 5 marcador exacto: {best['exact_top5']*100:.2f}%")
    print(f"- MAE goles: {best['mae_goals']:.2f}")
    print("\nArchivos generados:")
    print("- backtest_summary.csv")
    print("- backtest_match_results.csv")
    print("- backtest_best_params.csv")

    apply_model_params(best_params)
    print("\nAplicando estos pesos a la predicción actual...")
    return best_params

# ==========================================================
# MAIN
# ==========================================================

def main():
    global HOME_TEAM, AWAY_TEAM
    HOME_TEAM = normalize_team_name(HOME_TEAM)
    AWAY_TEAM = normalize_team_name(AWAY_TEAM)
    match_date = pd.to_datetime(MATCH_DATE)

    df = load_results()
    df = merge_manual_results(df)

    if RUN_BACKTEST:
        run_backtest_and_optimize(df, match_date)

    # Evita usar el partido a predecir o resultados futuros.
    history = df[df["date"] < match_date].copy()

    teams = sorted(set(history["home_team"]).union(set(history["away_team"])))
    for team in [HOME_TEAM, AWAY_TEAM]:
        if team not in teams:
            print(f"\nNo encontré el equipo: {team}")
            print("Opciones similares:")
            for opt in get_close_matches(team, teams, n=10):
                print(f"- {opt}")
            raise SystemExit(1)

    internal_elo = build_internal_elo(history)
    external_elo = load_external_elo()
    market_probs = load_odds()
    team_news = load_team_news()

    lh, la, info = compute_lambdas(
        history=history,
        home_team=HOME_TEAM,
        away_team=AWAY_TEAM,
        match_date=match_date,
        neutral=NEUTRAL,
        internal_elo=internal_elo,
        external_elo=external_elo,
        team_news=team_news,
    )

    rho = calibrate_rho_light(history, info["base_goals"])
    scores = score_matrix(lh, la, rho=rho, max_goals=MAX_GOALS)

    # V8: mezcla final con 1X2 derivado de Elo; ayuda a corregir promedios inflados por goleadas.
    model_probs_pre = outcome_probs(scores)
    elo_target = elo_result_target_probs(info["elo_diff_used"], model_probs_pre["draw"])
    scores = blend_scores_with_market(scores, elo_target, market_weight=ELO_RESULT_BLEND_WEIGHT)

    # Si hay cuotas reales, se integran después con menor peso.
    scores = blend_scores_with_market(scores, market_probs, market_weight=MARKET_BLEND_WEIGHT)

    # Guardar resultados para análisis posterior
    scores.to_csv("predicted_score_distribution.csv", index=False)
    pd.DataFrame([outcome_probs(scores)]).to_csv("predicted_outcome_probs.csv", index=False)

    print_prediction(scores, lh, la, info, market_probs, rho)

if __name__ == "__main__":
    main()
