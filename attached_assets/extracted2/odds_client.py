"""
Odds Client — cuotas en tiempo real
====================================
Fuente primaria : The Odds API (https://the-odds-api.com)
  ✅ 500 requests/mes gratis (sin tarjeta)
  ✅ Cuotas Bet365, Pinnacle, Betfair en tiempo real
  ✅ Partidos de hoy y próxima jornada

Fuente secundaria: cuotas históricas de football-data.co.uk
  ✅ B365H/B365D/B365A incluidas en el CSV de resultados
  ✅ Útil para backtesting con cuotas reales de mercado

Registro gratuito en: https://the-odds-api.com/#get-access
"""

import requests
import pandas as pd
from datetime import datetime, timezone
import time

# ── THE ODDS API ──────────────────────────────────────────────────────

ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# Mapeo liga interna → sport_key de The Odds API
ODDS_API_SPORTS = {
    'la_liga':        'soccer_spain_la_liga',
    'la_liga2':       'soccer_spain_segunda_division',
    'premier_league': 'soccer_epl',
    'championship':   'soccer_england_championship',
    'serie_a':        'soccer_italy_serie_a',
    'bundesliga':     'soccer_germany_bundesliga',
    'ligue_1':        'soccer_france_ligue_one',
    'eredivisie':     'soccer_netherlands_eredivisie',
    'champions_league': 'soccer_uefa_champs_league',
}

# Bookmakers preferidos (en orden de prioridad)
PREFERRED_BOOKS = ['bet365', 'pinnacle', 'betfair_ex_eu', 'unibet_eu', 'williamhill']


class OddsAPIClient:
    """
    Cliente para The Odds API v4.
    Registro gratuito: https://the-odds-api.com/#get-access
    Límite gratuito: 500 requests/mes.

    Cada llamada a get_upcoming_odds() consume 1 request.
    Con uso diario (1 liga/día) = ~30 requests/mes → muy holgado.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.requests_remaining = None
        self.requests_used = None

    def _get(self, endpoint: str, params: dict) -> dict | list:
        params['apiKey'] = self.api_key
        r = requests.get(f"{ODDS_API_BASE}/{endpoint}", params=params, timeout=15)

        # Cuota de uso
        self.requests_remaining = r.headers.get('x-requests-remaining')
        self.requests_used       = r.headers.get('x-requests-used')

        if r.status_code == 401:
            raise RuntimeError("API key inválida. Regístrate en https://the-odds-api.com")
        if r.status_code == 429:
            raise RuntimeError("Límite mensual de requests alcanzado (500/mes en tier gratuito).")
        if r.status_code != 200:
            raise RuntimeError(f"Error Odds API {r.status_code}: {r.text[:200]}")
        return r.json()

    def get_upcoming_odds(self, league: str,
                          bookmakers: list = None,
                          days_from_now: int = 2) -> pd.DataFrame:
        """
        Descarga partidos próximos con cuotas 1X2.

        Parámetros:
          league        : clave de liga interna ('la_liga', 'premier_league', etc.)
          bookmakers    : lista de bookmakers a incluir (None = todos disponibles)
          days_from_now : partidos en las próximas N días

        Retorna DataFrame con columnas:
          match_id, date, home_team, away_team,
          odds_home_b365, odds_draw_b365, odds_away_b365,
          odds_home_pin,  odds_draw_pin,  odds_away_pin,   (Pinnacle si disponible)
          bookmakers_available
        """
        sport = ODDS_API_SPORTS.get(league)
        if not sport:
            raise ValueError(f"Liga '{league}' no soportada. Disponibles: {list(ODDS_API_SPORTS.keys())}")

        books = ','.join(bookmakers or PREFERRED_BOOKS)
        params = {
            'sport':   sport,
            'regions': 'eu',
            'markets': 'h2h',
            'oddsFormat': 'decimal',
            'bookmakers': books,
        }

        data = self._get(f"sports/{sport}/odds", params)

        rows = []
        for event in data:
            home = event.get('home_team', '')
            away = event.get('away_team', '')
            date = pd.Timestamp(event.get('commence_time', '')).tz_convert('Europe/Madrid')

            row = {
                'match_id':   event.get('id', ''),
                'date':       date.strftime('%Y-%m-%d %H:%M'),
                'home_team':  home,
                'away_team':  away,
                'odds_home_b365': None, 'odds_draw_b365': None, 'odds_away_b365': None,
                'odds_home_pin':  None, 'odds_draw_pin':  None, 'odds_away_pin':  None,
                'odds_home_best': None, 'odds_draw_best': None, 'odds_away_best': None,
                'bookmakers_available': [],
            }

            for bm in event.get('bookmakers', []):
                key  = bm.get('key', '')
                name = bm.get('title', key)
                row['bookmakers_available'].append(name)

                for market in bm.get('markets', []):
                    if market.get('key') != 'h2h':
                        continue
                    outcomes = {o['name']: o['price'] for o in market.get('outcomes', [])}
                    h_odds = outcomes.get(home)
                    d_odds = outcomes.get('Draw')
                    a_odds = outcomes.get(away)

                    if key == 'bet365':
                        row['odds_home_b365'] = h_odds
                        row['odds_draw_b365'] = d_odds
                        row['odds_away_b365'] = a_odds

                    if key == 'pinnacle':
                        row['odds_home_pin'] = h_odds
                        row['odds_draw_pin'] = d_odds
                        row['odds_away_pin'] = a_odds

                    # Mejor cuota disponible
                    if h_odds and (row['odds_home_best'] is None or h_odds > row['odds_home_best']):
                        row['odds_home_best'] = h_odds
                    if d_odds and (row['odds_draw_best'] is None or d_odds > row['odds_draw_best']):
                        row['odds_draw_best'] = d_odds
                    if a_odds and (row['odds_away_best'] is None or a_odds > row['odds_away_best']):
                        row['odds_away_best'] = a_odds

            row['bookmakers_available'] = ', '.join(row['bookmakers_available'])
            rows.append(row)

        df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not df.empty:
            df = df.sort_values('date').reset_index(drop=True)
        return df

    def get_available_sports(self) -> list:
        """Lista los deportes disponibles en tu tier."""
        return self._get("sports", {'active': True})

    @property
    def usage_info(self) -> dict:
        return {
            'used':      self.requests_used,
            'remaining': self.requests_remaining,
        }


# ── NORMALIZACIÓN DE NOMBRES DE EQUIPOS ──────────────────────────────
# The Odds API usa nombres en inglés; football-data.co.uk usa nombres
# en el idioma local. Necesitamos mapear para que coincidan.

TEAM_NAME_MAP = {
    # La Liga
    'Atletico Madrid':     'Atletico',
    'Athletic Club':       'Athletic Club',
    'Real Sociedad':       'Real Sociedad',
    'Real Betis':          'Betis',
    'Villarreal':          'Villarreal',
    'Celta Vigo':          'Celta',
    'Deportivo Alaves':    'Alavés',
    'RCD Espanyol':        'Espanyol',
    'Rayo Vallecano':      'Rayo',
    'UD Las Palmas':       'Las Palmas',
    'RCD Mallorca':        'Mallorca',
    'CA Osasuna':          'Osasuna',
    'Getafe':              'Getafe',
    'Valencia':            'Valencia',
    'Girona':              'Girona',
    'Sevilla':             'Sevilla',
    'Leganes':             'Leganés',
    'Levante':             'Levante',
    # Premier League
    'Manchester City':     'Man City',
    'Manchester United':   'Man Utd',
    'Tottenham Hotspur':   'Tottenham',
    'Newcastle United':    'Newcastle',
    'West Ham United':     'West Ham',
    'Wolverhampton Wanderers': 'Wolves',
    'Nottingham Forest':   "Nott'm Forest",
    'Brighton & Hove Albion': 'Brighton',
    'Leicester City':      'Leicester',
    'Leeds United':        'Leeds',
    # Serie A
    'AC Milan':            'Milan',
    'Inter Milan':         'Inter',
    'AS Roma':             'Roma',
    'SS Lazio':            'Lazio',
    'SSC Napoli':          'Napoli',
    'Juventus':            'Juventus',
    # Bundesliga
    'Bayern Munich':       'Bayern München',
    'Borussia Dortmund':   'Dortmund',
    'RB Leipzig':          'RB Leipzig',
    'Bayer Leverkusen':    'Leverkusen',
    # Ligue 1
    'Paris Saint-Germain': 'Paris SG',
    'Olympique de Marseille': 'Marseille',
    'Olympique Lyonnais':  'Lyon',
}

def normalize_team(name: str, known_teams: list = None) -> str:
    """
    Normaliza un nombre de equipo de The Odds API al formato del modelo.
    Si known_teams está disponible, intenta hacer fuzzy matching.
    """
    # Primero intenta el mapa exacto
    if name in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[name]

    # Si hay equipos conocidos del modelo, busca el más parecido
    if known_teams:
        name_lower = name.lower()
        for known in known_teams:
            if known.lower() in name_lower or name_lower in known.lower():
                return known
        # Fallback: primera palabra
        first_word = name.split()[0]
        for known in known_teams:
            if first_word.lower() in known.lower():
                return known

    return name  # sin cambios si no hay match


def normalize_df_teams(df: pd.DataFrame, known_teams: list) -> pd.DataFrame:
    """Normaliza home_team y away_team de un DataFrame de odds."""
    df = df.copy()
    df['home_team_raw'] = df['home_team']
    df['away_team_raw'] = df['away_team']
    df['home_team'] = df['home_team'].apply(lambda n: normalize_team(n, known_teams))
    df['away_team'] = df['away_team'].apply(lambda n: normalize_team(n, known_teams))
    return df


# ── PARTIDOS DE DEMO (sin API key) ───────────────────────────────────

def get_sample_upcoming(league: str = 'la_liga', teams: list = None) -> pd.DataFrame:
    """
    Jornada de demo para testear sin API key de The Odds API.
    Simula partidos con cuotas realistas de Bet365.
    """
    from datetime import date, timedelta
    today = date.today()
    next_sat = today + timedelta(days=(5 - today.weekday()) % 7)
    next_sun = next_sat + timedelta(days=1)

    if league == 'la_liga':
        fixtures = [
            ('Real Madrid',   'Athletic Club',  1.75, 3.80, 4.50),
            ('Barcelona',     'Real Sociedad',  1.55, 4.00, 5.50),
            ('Atletico',      'Villarreal',      1.90, 3.50, 4.00),
            ('Betis',         'Celta',           2.10, 3.30, 3.40),
            ('Girona',        'Osasuna',         2.20, 3.20, 3.20),
        ]
        dates = [next_sat, next_sat, next_sun, next_sun, next_sun]
        times = ['16:15', '18:30', '14:00', '16:15', '18:30']
    else:
        fixtures = [
            ('Arsenal',       'Man City',    3.20, 3.40, 2.20),
            ('Liverpool',     'Chelsea',     1.80, 3.60, 4.20),
            ('Tottenham',     'Man Utd',     2.10, 3.30, 3.50),
        ]
        dates = [next_sat, next_sat, next_sun]
        times = ['15:00', '17:30', '14:00']

    rows = []
    for (home, away, oh, od, oa), d, t in zip(fixtures, dates, times):
        # Normalizar nombres al formato del modelo si hay equipos conocidos
        h = normalize_team(home, teams) if teams else home
        a = normalize_team(away, teams) if teams else away
        rows.append({
            'match_id':          f"demo_{home[:3]}_{away[:3]}",
            'date':              f"{d} {t}",
            'home_team':         h,
            'away_team':         a,
            'home_team_raw':     home,
            'away_team_raw':     away,
            'odds_home_b365':    oh,
            'odds_draw_b365':    od,
            'odds_away_b365':    oa,
            'odds_home_best':    oh,
            'odds_draw_best':    od,
            'odds_away_best':    oa,
            'bookmakers_available': 'Bet365 (demo)',
        })

    return pd.DataFrame(rows)
