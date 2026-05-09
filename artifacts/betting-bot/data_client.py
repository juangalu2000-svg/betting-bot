"""
Módulo de descarga de datos históricos de fútbol.
Fuente: football-data.org (API gratuita con registro)

Ligas soportadas (tier gratuito):
    PL  → Premier League
    PD  → La Liga (Primera División)
    SA  → Serie A
    BL1 → Bundesliga
    FL1 → Ligue 1
    PPL → Primeira Liga
    DED → Eredivisie
    BSA → Brasil Série A
"""

import requests
import pandas as pd
from datetime import datetime
import time


# ------------------------------------------------------------------ #
#  CONFIGURACIÓN                                                       #
# ------------------------------------------------------------------ #

BASE_URL = "https://api.football-data.org/v4"

LEAGUE_CODES = {
    'premier_league': 'PL',
    'la_liga': 'PD',
    'serie_a': 'SA',
    'bundesliga': 'BL1',
    'ligue_1': 'FL1',
    'eredivisie': 'DED',
    'primeira_liga': 'PPL',
}

# Temporadas disponibles (formato: año de inicio)
AVAILABLE_SEASONS = [2020, 2021, 2022, 2023, 2024]


# ------------------------------------------------------------------ #
#  CLIENTE DE API                                                      #
# ------------------------------------------------------------------ #

class FootballDataClient:
    """
    Cliente para la API de football-data.org.

    Registro gratuito en: https://www.football-data.org/client/register
    El tier gratuito permite ~10 requests/minuto y acceso a 12 ligas.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {'X-Auth-Token': api_key}
        self._request_count = 0
        self._last_request_time = 0

    def _get(self, endpoint: str) -> dict:
        """Petición GET con rate limiting automático."""
        # Respetar límite de 10 req/min del tier gratuito
        elapsed = time.time() - self._last_request_time
        if elapsed < 6.5 and self._request_count > 0:
            time.sleep(6.5 - elapsed)

        url = f"{BASE_URL}/{endpoint}"
        resp = requests.get(url, headers=self.headers, timeout=15)
        self._last_request_time = time.time()
        self._request_count += 1

        if resp.status_code == 429:
            raise RuntimeError("Rate limit alcanzado. Espera 1 minuto.")
        if resp.status_code == 403:
            raise RuntimeError("API key inválida o sin acceso a esta liga.")
        if resp.status_code != 200:
            raise RuntimeError(f"Error API: {resp.status_code} - {resp.text[:200]}")

        return resp.json()

    def get_matches(self, league: str, season: int) -> pd.DataFrame:
        """
        Descarga todos los partidos de una liga y temporada.

        Parámetros:
            league  : código de liga (ej: 'la_liga', 'premier_league')
            season  : año de inicio de temporada (ej: 2023 para 2023/24)

        Retorna DataFrame con columnas:
            date, home_team, away_team, home_score, away_score, status
        """
        code = LEAGUE_CODES.get(league, league.upper())
        data = self._get(f"competitions/{code}/matches?season={season}")

        rows = []
        for m in data.get('matches', []):
            if m['status'] != 'FINISHED':
                continue
            score = m.get('score', {}).get('fullTime', {})
            home_s = score.get('home')
            away_s = score.get('away')
            if home_s is None or away_s is None:
                continue
            rows.append({
                'date': m['utcDate'][:10],
                'home_team': m['homeTeam']['shortName'],
                'away_team': m['awayTeam']['shortName'],
                'home_score': int(home_s),
                'away_score': int(away_s),
                'matchday': m.get('matchday', 0),
                'status': m['status'],
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
        return df

    def get_upcoming_matches(self, league: str, matchday: int = None) -> pd.DataFrame:
        """
        Obtiene próximos partidos programados (sin resultado).

        Retorna DataFrame con: date, home_team, away_team, matchday
        """
        code = LEAGUE_CODES.get(league, league.upper())
        endpoint = f"competitions/{code}/matches?status=SCHEDULED"
        if matchday:
            endpoint += f"&matchday={matchday}"

        data = self._get(endpoint)

        rows = []
        for m in data.get('matches', []):
            rows.append({
                'date': m['utcDate'][:10],
                'home_team': m['homeTeam']['shortName'],
                'away_team': m['awayTeam']['shortName'],
                'matchday': m.get('matchday', 0),
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
        return df

    def get_standings(self, league: str, season: int = None) -> pd.DataFrame:
        """Clasificación actual de la liga."""
        code = LEAGUE_CODES.get(league, league.upper())
        endpoint = f"competitions/{code}/standings"
        if season:
            endpoint += f"?season={season}"
        data = self._get(endpoint)

        rows = []
        for table in data.get('standings', []):
            if table['type'] == 'TOTAL':
                for entry in table['table']:
                    rows.append({
                        'pos': entry['position'],
                        'equipo': entry['team']['shortName'],
                        'pj': entry['playedGames'],
                        'pts': entry['points'],
                        'gf': entry['goalsFor'],
                        'gc': entry['goalsAgainst'],
                        'dif': entry['goalDifference'],
                    })
        return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
#  DATOS DE PRUEBA (sin API key)                                      #
# ------------------------------------------------------------------ #

def get_sample_data(league: str = 'la_liga') -> pd.DataFrame:
    """
    Datos de muestra para testear el modelo sin API key.
    Temporada 2023/24 parcial (primeras 10 jornadas aprox.)
    """
    if league == 'la_liga':
        data = [
            # jornada 1
            ('Real Madrid', 'Athletic Club', 2, 0),
            ('Barcelona', 'Getafe', 4, 2),
            ('Atletico', 'Villarreal', 3, 1),
            ('Sevilla', 'Valencia', 1, 1),
            ('Real Sociedad', 'Celta Vigo', 1, 0),
            # jornada 2
            ('Villarreal', 'Real Madrid', 0, 2),
            ('Athletic Club', 'Barcelona', 0, 1),
            ('Valencia', 'Atletico', 0, 1),
            ('Getafe', 'Real Sociedad', 1, 1),
            ('Celta Vigo', 'Sevilla', 2, 1),
            # jornada 3
            ('Real Madrid', 'Getafe', 2, 1),
            ('Barcelona', 'Celta Vigo', 5, 0),
            ('Atletico', 'Real Sociedad', 2, 1),
            ('Sevilla', 'Athletic Club', 0, 1),
            ('Villarreal', 'Valencia', 3, 2),
            # jornada 4
            ('Athletic Club', 'Real Madrid', 1, 2),
            ('Celta Vigo', 'Atletico', 0, 2),
            ('Real Sociedad', 'Villarreal', 2, 0),
            ('Valencia', 'Sevilla', 1, 0),
            ('Getafe', 'Barcelona', 0, 3),
            # jornada 5
            ('Real Madrid', 'Barcelona', 2, 1),
            ('Atletico', 'Athletic Club', 2, 1),
            ('Villarreal', 'Sevilla', 1, 1),
            ('Celta Vigo', 'Getafe', 1, 0),
            ('Real Sociedad', 'Valencia', 3, 0),
            # jornada 6-10
            ('Barcelona', 'Real Sociedad', 2, 2),
            ('Athletic Club', 'Villarreal', 1, 1),
            ('Sevilla', 'Real Madrid', 1, 3),
            ('Valencia', 'Celta Vigo', 2, 1),
            ('Getafe', 'Atletico', 0, 2),
            ('Real Madrid', 'Celta Vigo', 3, 0),
            ('Atletico', 'Barcelona', 1, 0),
            ('Villarreal', 'Getafe', 2, 1),
            ('Real Sociedad', 'Athletic Club', 2, 1),
            ('Sevilla', 'Valencia', 0, 1),
            ('Barcelona', 'Athletic Club', 2, 1),
            ('Celta Vigo', 'Real Sociedad', 0, 2),
            ('Getafe', 'Sevilla', 1, 2),
            ('Valencia', 'Real Madrid', 1, 2),
            ('Athletic Club', 'Atletico', 0, 1),
            ('Real Madrid', 'Villarreal', 3, 2),
            ('Real Sociedad', 'Barcelona', 1, 1),
            ('Atletico', 'Valencia', 2, 0),
            ('Sevilla', 'Celta Vigo', 2, 0),
            ('Athletic Club', 'Getafe', 1, 0),
        ]
    else:
        # Premier League sample
        data = [
            ('Man City', 'Arsenal', 2, 1), ('Liverpool', 'Chelsea', 1, 1),
            ('Man Utd', 'Wolves', 1, 0), ('Tottenham', 'Man City', 0, 2),
            ('Arsenal', 'Liverpool', 1, 1), ('Chelsea', 'Man Utd', 2, 1),
            ('Wolves', 'Tottenham', 1, 2), ('Man City', 'Chelsea', 3, 0),
            ('Liverpool', 'Man Utd', 2, 0), ('Arsenal', 'Tottenham', 2, 2),
            ('Man Utd', 'Man City', 0, 3), ('Chelsea', 'Arsenal', 0, 1),
            ('Tottenham', 'Liverpool', 2, 1), ('Man City', 'Wolves', 4, 0),
            ('Arsenal', 'Man Utd', 3, 1), ('Liverpool', 'Wolves', 3, 1),
            ('Chelsea', 'Tottenham', 2, 0), ('Man Utd', 'Arsenal', 1, 3),
            ('Wolves', 'Chelsea', 1, 1), ('Tottenham', 'Man Utd', 2, 2),
        ]

    rows = []
    for i, (home, away, hs, as_) in enumerate(data):
        rows.append({
            'date': pd.Timestamp('2023-08-01') + pd.Timedelta(weeks=i // 5),
            'home_team': home,
            'away_team': away,
            'home_score': hs,
            'away_score': as_,
        })
    return pd.DataFrame(rows)
