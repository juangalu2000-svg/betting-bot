"""
Cliente de datos históricos — dos fuentes:

1. football-data.co.uk  ← RECOMENDADO
   CSVs gratuitos sin API key · incluye cuotas B365/Pinnacle/10 bookmakers
   Temporadas desde 1993/94 hasta la actual · actualizado semanalmente
   URL: https://www.football-data.co.uk/mmz4281/YYZZ/LEAGUE.csv

2. football-data.org    ← alternativa con API key
   JSON REST API · temporadas 2021–2025 (activa) · requiere registro gratuito
   https://www.football-data.org/client/register

Temporadas disponibles (ambas fuentes):
  2021 → 2021/22 | 2022 → 2022/23 | 2023 → 2023/24
  2024 → 2024/25 | 2025 → 2025/26 (ACTUAL, en curso)
"""

import requests
import pandas as pd
import io
import time

# ── FOOTBALL-DATA.CO.UK ───────────────────────────────────────────────
# Códigos de liga para football-data.co.uk
FDCOUK_CODES = {
    'la_liga':        'SP1',
    'segunda':        'SP2',
    'premier_league': 'E0',
    'championship':   'E1',
    'serie_a':        'I1',
    'serie_b':        'I2',
    'bundesliga':     'D1',
    'bundesliga2':    'D2',
    'ligue_1':        'F1',
    'ligue_2':        'F2',
    'eredivisie':     'N1',
    'primeira_liga':  'P1',
    'jupiler':        'B1',
}

# Columnas de cuotas en football-data.co.uk
ODDS_COLS = {
    'B365H': 'b365_home', 'B365D': 'b365_draw', 'B365A': 'b365_away',
    'PSH':   'ps_home',   'PSD':   'ps_draw',   'PSA':   'ps_away',
    'BWH':   'bw_home',   'BWD':   'bw_draw',   'BWA':   'bw_away',
    'IWH':   'iw_home',   'IWD':   'iw_draw',   'IWA':   'iw_away',
}

def _season_code(year: int) -> str:
    """Convierte año de inicio a código de football-data.co.uk: 2024 → '2425'"""
    return f"{str(year)[2:]}{str(year+1)[2:]}"


class FootballDataCoUK:
    """
    Cliente para football-data.co.uk — sin API key, datos gratuitos.
    Incluye cuotas históricas de B365, Pinnacle y otros bookmakers.
    """
    BASE = "https://www.football-data.co.uk/mmz4281"

    def get_matches(self, league: str, season: int,
                    include_odds: bool = True) -> pd.DataFrame:
        """
        Descarga resultados (y cuotas opcionales) de una temporada.

        Parámetros:
          league  : clave de liga (ej: 'la_liga', 'premier_league')
          season  : año de inicio (ej: 2024 para 2024/25)
          include_odds: si True, añade columnas de cuotas B365/Pinnacle

        Retorna DataFrame con columnas estándar:
          date, home_team, away_team, home_score, away_score, season
          + columnas de cuotas si include_odds=True
        """
        code = FDCOUK_CODES.get(league, league.upper())
        sc   = _season_code(season)
        url  = f"{self.BASE}/{sc}/{code}.csv"

        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
        except requests.HTTPError as e:
            raise RuntimeError(
                f"No se pudo descargar {url}\n"
                f"HTTP {e.response.status_code} — "
                f"comprueba que el código de liga '{code}' y temporada '{sc}' existen.\n"
                f"Lista completa: https://www.football-data.co.uk/data.php"
            )

        # Leer CSV (football-data.co.uk usa encoding latin-1)
        try:
            df_raw = pd.read_csv(
                io.StringIO(resp.content.decode('latin-1')),
                on_bad_lines='skip'
            )
        except Exception:
            df_raw = pd.read_csv(io.StringIO(resp.text), on_bad_lines='skip')

        if df_raw.empty:
            return pd.DataFrame()

        # Columnas requeridas
        required = {'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'}
        if not required.issubset(df_raw.columns):
            raise RuntimeError(
                f"CSV malformado o vacío para {league} {season}. "
                f"Columnas disponibles: {list(df_raw.columns)[:10]}"
            )

        # Parsear fecha (football-data.co.uk usa dd/mm/yy o dd/mm/yyyy)
        date_col = next((c for c in ['Date','date'] if c in df_raw.columns), None)
        if date_col:
            df_raw[date_col] = pd.to_datetime(
                df_raw[date_col], dayfirst=True, errors='coerce')

        # Filtrar partidos sin resultado (no jugados aún)
        df_raw = df_raw.dropna(subset=['FTHG', 'FTAG'])
        df_raw = df_raw[df_raw['FTHG'].astype(str).str.match(r'^\d+$', na=False)]

        rows = []
        for _, row in df_raw.iterrows():
            entry = {
                'date':       row.get(date_col, pd.NaT) if date_col else pd.NaT,
                'home_team':  str(row['HomeTeam']).strip(),
                'away_team':  str(row['AwayTeam']).strip(),
                'home_score': int(row['FTHG']),
                'away_score': int(row['FTAG']),
                'season':     season,
            }
            if include_odds:
                for src_col, dst_col in ODDS_COLS.items():
                    entry[dst_col] = pd.to_numeric(
                        row.get(src_col, None), errors='coerce')
            rows.append(entry)

        df = pd.DataFrame(rows)
        if not df.empty and 'date' in df.columns:
            df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)
        return df

    def get_matches_multi_season(self, league: str, seasons: list,
                                  include_odds: bool = True) -> pd.DataFrame:
        """Descarga y concatena múltiples temporadas."""
        dfs = []
        for season in seasons:
            try:
                df = self.get_matches(league, season, include_odds)
                if not df.empty:
                    dfs.append(df)
                    print(f"  ✓ {league} {season}/{season%100+1} — {len(df)} partidos")
            except Exception as e:
                print(f"  ✗ {league} {season}: {e}")
        if not dfs:
            return pd.DataFrame()
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.drop_duplicates(
            subset=['date', 'home_team', 'away_team']
        ).sort_values('date').reset_index(drop=True)
        return combined


# ── FOOTBALL-DATA.ORG ─────────────────────────────────────────────────
FDORG_CODES = {
    'la_liga':        'PD',
    'premier_league': 'PL',
    'serie_a':        'SA',
    'bundesliga':     'BL1',
    'ligue_1':        'FL1',
    'eredivisie':     'DED',
    'primeira_liga':  'PPL',
}

class FootballDataClient:
    """
    Cliente para football-data.org — requiere API key gratuita.
    Registro: https://www.football-data.org/client/register
    Temporadas soportadas: 2021, 2022, 2023, 2024, 2025 (actual)
    """
    BASE = "https://api.football-data.org/v4"

    def __init__(self, api_key: str):
        self.headers = {'X-Auth-Token': api_key}
        self._last = 0

    def _get(self, endpoint: str) -> dict:
        elapsed = time.time() - self._last
        if elapsed < 6.5:
            time.sleep(6.5 - elapsed)
        r = requests.get(f"{self.BASE}/{endpoint}",
                         headers=self.headers, timeout=15)
        self._last = time.time()
        if r.status_code == 429:
            raise RuntimeError("Rate limit. Espera 1 min.")
        if r.status_code == 403:
            raise RuntimeError("API key inválida o sin acceso a esta liga/temporada.")
        if r.status_code != 200:
            raise RuntimeError(f"Error API {r.status_code}: {r.text[:100]}")
        return r.json()

    def get_matches(self, league: str, season: int) -> pd.DataFrame:
        code = FDORG_CODES.get(league, league.upper())
        data = self._get(
            f"competitions/{code}/matches?season={season}&status=FINISHED")
        rows = []
        for m in data.get('matches', []):
            s = m.get('score', {}).get('fullTime', {})
            hs, as_ = s.get('home'), s.get('away')
            if hs is None or as_ is None:
                continue
            rows.append({
                'date':       pd.Timestamp(m['utcDate'][:10]),
                'home_team':  m['homeTeam']['shortName'],
                'away_team':  m['awayTeam']['shortName'],
                'home_score': int(hs),
                'away_score': int(as_),
                'season':     season,
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values('date').reset_index(drop=True)
        return df

    def get_matches_multi_season(self, league: str, seasons: list) -> pd.DataFrame:
        dfs = []
        for season in seasons:
            try:
                df = self.get_matches(league, season)
                if not df.empty:
                    dfs.append(df)
            except Exception as e:
                print(f"  ✗ {league} {season}: {e}")
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True).drop_duplicates(
            subset=['date','home_team','away_team']
        ).sort_values('date').reset_index(drop=True)


# ── DATOS DE DEMO (sin APIs) ──────────────────────────────────────────

def get_sample_data(league: str = 'la_liga') -> pd.DataFrame:
    """
    Dataset de muestra multi-temporada (2021/22 → 2025/26) para tests sin API.
    Incluye equipos reales de la 2025/26 (con Levante, sin Valladolid, etc.)
    """
    if league == 'la_liga':
        # Equipos 2025/26: Real Madrid, Barcelona, Atletico, Athletic, Real Sociedad,
        # Villarreal, Betis, Celta, Rayo, Getafe, Sevilla, Mallorca, Valencia,
        # Osasuna, Alaves, Espanyol, Girona, Leganés, Levante, Las Palmas
        data = [
            # 2021/22 (peso bajo con decay)
            ('Real Madrid','Barcelona',2,1,'2021-10-24'),
            ('Barcelona','Atletico',0,1,'2021-11-06'),
            ('Atletico','Real Madrid',2,1,'2022-02-12'),
            ('Real Sociedad','Athletic Club',0,0,'2021-10-02'),
            ('Sevilla','Real Madrid',2,2,'2022-04-17'),
            ('Real Madrid','Getafe',2,0,'2021-10-03'),
            ('Barcelona','Valencia',3,1,'2021-11-20'),
            ('Villarreal','Atletico',0,2,'2021-09-25'),
            ('Real Madrid','Atletico',2,0,'2021-09-18'),
            ('Betis','Villarreal',1,1,'2022-01-23'),
            ('Athletic Club','Villarreal',1,1,'2022-02-06'),
            ('Real Madrid','Rayo',1,0,'2022-03-20'),
            # 2022/23 (peso medio)
            ('Real Madrid','Barcelona',3,1,'2023-03-19'),
            ('Barcelona','Real Madrid',2,1,'2022-10-16'),
            ('Atletico','Barcelona',2,0,'2023-01-08'),
            ('Real Sociedad','Atletico',1,0,'2022-08-21'),
            ('Barcelona','Villarreal',1,0,'2022-11-20'),
            ('Betis','Barcelona',2,4,'2023-05-07'),
            ('Real Madrid','Getafe',1,0,'2022-10-08'),
            ('Athletic Club','Real Sociedad',2,1,'2023-02-05'),
            ('Sevilla','Atletico',1,1,'2022-09-18'),
            ('Real Madrid','Villarreal',2,0,'2023-01-07'),
            ('Celta','Atletico',0,0,'2022-12-31'),
            ('Real Sociedad','Barcelona',0,0,'2023-04-22'),
            # 2023/24 (peso alto)
            ('Real Madrid','Barcelona',2,1,'2023-10-28'),
            ('Barcelona','Real Madrid',3,2,'2024-04-21'),
            ('Atletico','Real Sociedad',2,1,'2023-10-07'),
            ('Real Madrid','Athletic Club',2,0,'2023-08-12'),
            ('Barcelona','Celta',2,1,'2023-12-09'),
            ('Real Sociedad','Athletic Club',1,1,'2024-02-18'),
            ('Atletico','Athletic Club',2,0,'2024-04-07'),
            ('Barcelona','Atletico',1,0,'2024-03-17'),
            ('Real Madrid','Atletico',1,1,'2024-02-04'),
            ('Girona','Real Madrid',3,2,'2024-02-10'),
            ('Barcelona','Girona',4,2,'2024-05-04'),
            ('Athletic Club','Atletico',1,0,'2024-04-27'),
            ('Real Madrid','Celta',4,0,'2024-05-12'),
            ('Villarreal','Atletico',1,3,'2024-05-12'),
            ('Betis','Real Madrid',1,3,'2024-05-25'),
            # 2024/25 (peso muy alto)
            ('Real Madrid','Mallorca',1,1,'2024-09-14'),
            ('Barcelona','Valladolid',7,0,'2024-08-31'),
            ('Atletico','Getafe',1,0,'2024-08-25'),
            ('Athletic Club','Girona',2,1,'2024-09-14'),
            ('Barcelona','Sevilla',5,1,'2024-11-23'),
            ('Real Madrid','Barcelona',0,4,'2024-10-26'),
            ('Atletico','Osasuna',3,1,'2024-11-09'),
            ('Real Sociedad','Betis',1,1,'2024-11-23'),
            ('Barcelona','Real Madrid',5,2,'2025-01-11'),
            ('Atletico','Villarreal',2,1,'2025-01-11'),
            ('Real Madrid','Atletico',4,2,'2025-02-01'),
            ('Athletic Club','Barcelona',0,4,'2025-04-01'),
            ('Barcelona','Real Sociedad',2,0,'2025-04-05'),
            ('Atletico','Athletic Club',0,1,'2025-04-13'),
            ('Barcelona','Espanyol',2,0,'2025-05-15'),
            ('Atletico','Osasuna',1,0,'2025-05-11'),
            # 2025/26 — temporada actual (peso máximo)
            ('Real Madrid','Mallorca',3,1,'2025-08-17'),
            ('Barcelona','Valencia',4,1,'2025-08-16'),
            ('Atletico','Getafe',2,0,'2025-08-17'),
            ('Athletic Club','Osasuna',2,1,'2025-08-17'),
            ('Real Sociedad','Celta',1,0,'2025-08-17'),
            ('Barcelona','Athletic Club',3,0,'2025-08-24'),
            ('Real Madrid','Rayo',3,1,'2025-08-30'),
            ('Atletico','Villarreal',1,0,'2025-08-30'),
            ('Real Sociedad','Levante',2,0,'2025-08-30'),
            ('Barcelona','Osasuna',2,1,'2025-09-20'),
            ('Real Madrid','Atletico',2,1,'2025-09-27'),
            ('Athletic Club','Real Sociedad',1,2,'2025-10-04'),
            ('Atletico','Barcelona',2,1,'2025-10-25'),
            ('Real Madrid','Barcelona',2,1,'2025-10-26'),
            ('Atletico','Real Madrid',1,1,'2025-11-08'),
            ('Barcelona','Real Sociedad',3,0,'2025-11-22'),
            ('Athletic Club','Atletico',0,1,'2025-12-06'),
            ('Real Madrid','Sevilla',4,0,'2025-12-22'),
            ('Barcelona','Mallorca',2,0,'2026-01-11'),
            ('Real Madrid','Las Palmas',3,0,'2026-01-18'),
            ('Atletico','Barcelona',1,2,'2026-01-25'),
            ('Real Madrid','Athletic Club',3,0,'2026-02-01'),
            ('Barcelona','Atletico',2,1,'2026-03-15'),
            ('Real Madrid','Real Sociedad',2,0,'2026-03-22'),
            ('Atletico','Athletic Club',2,0,'2026-04-05'),
        ]
    else:
        # Premier League demo 2022/23 → 2025/26
        data = [
            ('Man City','Arsenal',2,1,'2022-08-13'),
            ('Arsenal','Man City',3,1,'2023-01-15'),
            ('Liverpool','Man City',1,0,'2022-10-16'),
            ('Man City','Liverpool',3,0,'2023-04-01'),
            ('Arsenal','Tottenham',2,2,'2022-10-01'),
            ('Man City','Chelsea',1,0,'2023-01-08'),
            ('Liverpool','Chelsea',1,1,'2022-09-18'),
            ('Man City','Arsenal',4,1,'2023-04-26'),
            ('Arsenal','Liverpool',2,2,'2023-04-09'),
            ('Man City','Arsenal',1,0,'2023-08-19'),
            ('Arsenal','Man City',0,1,'2024-03-31'),
            ('Liverpool','Arsenal',2,2,'2024-02-04'),
            ('Man City','Liverpool',1,1,'2023-11-25'),
            ('Arsenal','Chelsea',5,0,'2024-04-23'),
            ('Liverpool','Man City',1,1,'2024-03-10'),
            ('Arsenal','Man City',2,2,'2024-09-22'),
            ('Man City','Arsenal',0,2,'2025-02-02'),
            ('Liverpool','Arsenal',2,0,'2025-02-23'),
            ('Arsenal','Liverpool',3,1,'2024-12-21'),
            ('Man City','Liverpool',4,0,'2025-03-02'),
        ]

    rows = []
    for item in data:
        home, away, hs, as_, date_str = item
        rows.append({'date': pd.Timestamp(date_str), 'home_team': home,
                     'away_team': away, 'home_score': hs, 'away_score': as_})
    return pd.DataFrame(rows).sort_values('date').reset_index(drop=True)


# ── ALIASES DE CONVENIENCIA ──────────────────────────────────────────
_fdcuk = FootballDataCoUK()

def fetch_fdcuk_multi(league: str, seasons: list) -> pd.DataFrame:
    """Wrapper funcional sobre FootballDataCoUK.get_matches_multi_season."""
    return _fdcuk.get_matches_multi_season(league, seasons)

FDCUK_LEAGUES = {k: v for k, v in {
    'la_liga':'SP1','la_liga2':'SP2','premier_league':'E0',
    'championship':'E1','serie_a':'I1','serie_b':'I2',
    'bundesliga':'D1','bundesliga2':'D2','ligue_1':'F1','ligue_2':'F2',
    'eredivisie':'N1','primeira_liga':'P1',
}.items()}

SEASON_LABELS = {
    2018:'2018/19',2019:'2019/20',2020:'2020/21',2021:'2021/22',
    2022:'2022/23',2023:'2023/24',2024:'2024/25',2025:'2025/26 (en curso)',
}
