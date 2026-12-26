"""
train_export.py — Entrena BT + ZSD y exporta params.json para Google Apps Script.

Ubicación: artifacts/betting-bot/train_export.py (junto a ensemble.py y data_client.py)
Uso:       python train_export.py            → todas las ligas de LEAGUES
           python train_export.py la_liga    → solo una
"""
import json
import sys

import numpy as np
import time
from datetime import datetime, timezone

from ensemble import EnsembleModel
from data_client import fetch_fdcuk_multi

# Ligas a entrenar (claves de data_client / odds_client)
LEAGUES = ['la_liga', 'premier_league', 'serie_a', 'bundesliga', 'ligue_1']

N_SEASONS = 4          # temporadas hacia atrás (incluida la actual)
DECAY = 2.0
BT_WEIGHT = 0.40
OUT_FILE = 'params.json'


def current_season_start(today=None):
    today = today or datetime.now()
    return today.year if today.month >= 7 else today.year - 1


def effective_games(df, decay):
    """Partidos por equipo ponderados con el mismo decay del modelo (1 = partido de hoy).
    Un ascendido con 14 partidos recientes ≈ 13; un equipo con 2 temporadas ≈ 35."""
    dates = df['date'].astype('datetime64[ns]')
    days = (dates.max() - dates).dt.days.to_numpy()
    w = np.exp(-decay * days / 365.0)
    out = {}
    for col in ('home_team', 'away_team'):
        for team, wt in zip(df[col], w):
            out[team] = out.get(team, 0.0) + float(wt)
    return {t: round(v, 1) for t, v in out.items()}


def export_model(model, df=None, decay=DECAY):
    """Extrae del EnsembleModel solo lo necesario para predecir en JS."""
    bt, zsd = model.bt, model.zsd
    return {
        'teams': model.teams,
        'effective_games': effective_games(df, decay) if df is not None else {},
        'weights': {'bt': model.bt_weight, 'zsd': model.zsd_weight},
        'bt': {
            'hfa': float(bt.hfa),
            'ratings': {t: float(r) for t, r in bt.ratings.items()},
            'reg_intercept': float(bt.reg_intercept),
            'reg_coef': float(bt.reg_coef),
            'reg_std_error': float(bt.reg_std_error),
        },
        'zsd': {
            'hfa': float(zsd.hfa),
            'pi': float(zsd.pi),
            'max_goals': int(zsd.max_goals),
            'attack': {t: float(v) for t, v in zsd.attack.items()},
            'defense': {t: float(v) for t, v in zsd.defense.items()},
        },
        'stats': {
            'games': int(model.train_stats['total_games']),
            'date_range': model.train_stats['date_range'],
        },
    }


def train_league(league, df=None):
    if df is None:
        start = current_season_start()
        seasons = list(range(start - N_SEASONS + 1, start + 1))
        df = fetch_fdcuk_multi(league, seasons)
    if df.empty:
        raise RuntimeError(f'Sin datos para {league}')
    model = EnsembleModel(bt_weight=BT_WEIGHT, zsd_weight=round(1 - BT_WEIGHT, 2),
                          decay_lambda=DECAY)
    model.fit(df)
    return export_model(model, df, DECAY)


def main():
    leagues = sys.argv[1:] or LEAGUES
    out = {'generated_at': datetime.now(timezone.utc).isoformat(), 'leagues': {}}
    for lg in leagues:
        t0 = time.time()
        try:
            out['leagues'][lg] = train_league(lg)
            print(f'[OK]  {lg}: {out["leagues"][lg]["stats"]["games"]} partidos, '
                  f'{time.time() - t0:.0f}s', flush=True)
        except Exception as e:
            # Una liga que falla no debe tumbar las demás
            print(f'[ERR] {lg}: {e}', flush=True)
    if not out['leagues']:
        sys.exit('Ninguna liga se entrenó correctamente; no se escribe params.json')
    # Una sola liga → params_<liga>.json (para el workflow en paralelo)
    destino = f'params_{leagues[0]}.json' if len(leagues) == 1 else OUT_FILE
    with open(destino, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    print(f'Escrito {destino} con {len(out["leagues"])} ligas')


if __name__ == '__main__':
    main()
