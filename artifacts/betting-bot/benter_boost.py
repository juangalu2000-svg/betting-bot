"""
Benter Boost — Cap. 13, "Statistical Sports Models in Excel" (Mack)

Idea central:
  El modelo base (BT/ZSD ensemble) captura la fuerza estructural de los equipos
  pero ignora el contexto inmediato del partido.
  El Benter Boost añade una capa de regresión logística que ajusta las
  probabilidades base incorporando variables contextuales:

    logit(p_ajustada) = logit(p_base) + β₁·forma + β₂·h2h + β₃·descanso
                        + β₄·lesiones + β₅·motivacion

  Los coeficientes β se estiman sobre datos históricos donde
  conocemos el resultado real y podemos construir las features.

Variables del boost:
  forma_diff   : diferencia de puntos en los últimos 5 partidos (local − visitante)
                 rango: −15 a +15
  h2h_diff     : victorias H2H últimos 5 enfrentamientos (local − visitante)
                 rango: −5 a +5
  descanso_diff: diferencia en días de descanso (local − visitante)
                 rango: −7 a +7
  lesiones     : impacto estimado de lesiones (manual)
                 +2=visitante muy afectado, 0=neutral, −2=local muy afectado
  motivacion   : partido de alta motivación para el local
                 +1=derby/final, 0=normal, −1=local sin incentivo

Flujo de uso:
  1. fit_boost(games_df)      → estima los β con datos históricos
  2. predict_boost(base_pred, features) → aplica el boost al partido
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
import warnings
warnings.filterwarnings('ignore')


# ── FEATURE ENGINEERING AUTOMÁTICO ───────────────────────────────────

def build_form(games_df, team, before_date, n=5):
    """
    Calcula los puntos acumulados del equipo en sus últimos n partidos
    anteriores a before_date.
    Victorias=3, empates=1, derrotas=0.
    """
    df = games_df[games_df['date'] < before_date].copy()
    team_games = df[(df['home_team'] == team) | (df['away_team'] == team)]
    team_games = team_games.sort_values('date').tail(n)

    pts = 0
    for _, row in team_games.iterrows():
        if row['home_team'] == team:
            if row['home_score'] > row['away_score']:   pts += 3
            elif row['home_score'] == row['away_score']: pts += 1
        else:
            if row['away_score'] > row['home_score']:   pts += 3
            elif row['home_score'] == row['away_score']: pts += 1
    # Normalizar: máximo posible = 3×n
    return pts / (3 * n) if n > 0 else 0.0


def build_h2h(games_df, home_team, away_team, before_date, n=5):
    """
    Diferencia H2H entre home_team y away_team en los últimos n enfrentamientos
    previos a before_date.
    Retorna valor en [−1, 1]: +1 = home ganó todos, −1 = away ganó todos.
    """
    df = games_df[games_df['date'] < before_date].copy()
    h2h = df[
        ((df['home_team'] == home_team) & (df['away_team'] == away_team)) |
        ((df['home_team'] == away_team) & (df['away_team'] == home_team))
    ].sort_values('date').tail(n)

    if h2h.empty:
        return 0.0

    home_wins = away_wins = 0
    for _, row in h2h.iterrows():
        if row['home_team'] == home_team:
            if row['home_score'] > row['away_score']:   home_wins += 1
            elif row['home_score'] < row['away_score']: away_wins += 1
        else:
            if row['away_score'] > row['home_score']:   home_wins += 1
            elif row['away_score'] < row['home_score']: away_wins += 1

    total = len(h2h)
    return (home_wins - away_wins) / total


def build_features(games_df, home_team, away_team, date,
                   descanso_diff=0.0, lesiones=0.0, motivacion=0.0,
                   form_n=5, h2h_n=5):
    """
    Construye el vector de features para un partido.
    Las features automáticas (forma, H2H) se calculan desde games_df.
    Las manuales (descanso, lesiones, motivación) se pasan explícitamente.
    """
    forma_home = build_form(games_df, home_team, date, form_n)
    forma_away = build_form(games_df, away_team, date, form_n)
    forma_diff = forma_home - forma_away          # [−1, 1]

    h2h = build_h2h(games_df, home_team, away_team, date, h2h_n)  # [−1, 1]

    # Normalizar descanso: /7 para escala similar al resto
    rest_norm = np.clip(descanso_diff / 7.0, -1.0, 1.0)

    # Lesiones: ya en [−2,+2], normalizar a [−1,+1]
    lesiones_norm = np.clip(lesiones / 2.0, -1.0, 1.0)

    # Motivación: ya en {−1, 0, 1}
    mot_norm = np.clip(motivacion, -1.0, 1.0)

    return np.array([forma_diff, h2h, rest_norm, lesiones_norm, mot_norm])


# ── BENTER BOOST MODEL ────────────────────────────────────────────────

class BenterBoost:

    def __init__(self):
        self.betas = None          # coeficientes [β_intercept, β1..β5]
        self.feature_names = ['forma_diff', 'h2h', 'descanso', 'lesiones', 'motivacion']
        self.is_fitted = False
        self.n_train = 0
        self.fit_stats = {}

    # ── ENTRENAMIENTO ────────────────────────────────────────────────

    def fit(self, games_df, base_probs_df):
        """
        Estima los coeficientes β por máxima verosimilitud.

        Parámetros:
          games_df     : DataFrame completo de partidos (con date, scores, etc.)
          base_probs_df: DataFrame con columnas:
                         [date, home_team, away_team, p_home_base, real_result]
                         generado por el backtester o el ensemble
        """
        df = games_df.copy()
        df['date'] = pd.to_datetime(df['date'])

        bdf = base_probs_df.copy()
        bdf['date'] = pd.to_datetime(bdf['date'])

        rows = []
        for _, row in bdf.iterrows():
            ht, at = row['home_team'], row['away_team']
            date   = row['date']
            p_base = np.clip(row['p_home_base'], 0.01, 0.99)
            y      = 1 if row['real_result'] == 'home' else 0

            feats = build_features(df, ht, at, date)
            lo    = logit(p_base)   # log-odds del modelo base

            rows.append({'logit_base': lo, 'y': y,
                         **dict(zip(self.feature_names, feats))})

        if len(rows) < 20:
            # Datos insuficientes → usar betas cero (sin boost)
            self.betas = np.zeros(len(self.feature_names) + 1)
            self.is_fitted = True
            self.fit_stats = {'n_train': len(rows), 'method': 'zero (insufficient data)'}
            return self

        fit_df = pd.DataFrame(rows)
        X = fit_df[['logit_base'] + self.feature_names].values
        y = fit_df['y'].values

        def neg_ll(params):
            log_odds = X @ params
            p = expit(log_odds)
            p = np.clip(p, 1e-9, 1-1e-9)
            return -np.sum(y * np.log(p) + (1-y) * np.log(1-p))

        x0 = np.zeros(X.shape[1])
        x0[0] = 1.0   # coeficiente del logit base ≈ 1 para empezar cerca

        result = minimize(neg_ll, x0, method='L-BFGS-B')
        self.betas = result.x
        self.is_fitted = True
        self.n_train = len(rows)

        # Diagnóstico: cuánto cambia el boost vs base
        log_odds_base    = X[:,0]
        log_odds_boosted = X @ self.betas
        boost_delta = np.abs(log_odds_boosted - log_odds_base)

        self.fit_stats = {
            'n_train': len(rows),
            'method': 'MLE',
            'beta_base': round(float(self.betas[0]), 4),
            'betas': {n: round(float(b), 4)
                      for n, b in zip(self.feature_names, self.betas[1:])},
            'mean_boost_delta': round(float(boost_delta.mean()), 4),
            'max_boost_delta':  round(float(boost_delta.max()), 4),
        }
        return self

    # ── PREDICCIÓN ───────────────────────────────────────────────────

    def apply(self, p_home_base, p_draw_base, p_away_base, features_vec):
        """
        Aplica el boost al resultado 1X2 del ensemble base.

        Estrategia:
          1. Calcular log-odds boosteado para home y away
          2. Convertir de vuelta a probabilidades
          3. Renormalizar para que 1+X+2 = 1
        """
        if self.betas is None:
            return p_home_base, p_draw_base, p_away_base

        # Log-odds base para home y away
        lo_home = logit(np.clip(p_home_base, 0.01, 0.99))
        lo_away = logit(np.clip(p_away_base, 0.01, 0.99))

        # Vector de entrada: [logit_base, feats...]
        x_home = np.concatenate([[lo_home], features_vec])
        x_away = np.concatenate([[lo_away], -features_vec])  # invertir para away

        # Boost
        lo_home_b = float(x_home @ self.betas)
        lo_away_b = float(x_away @ self.betas)

        p_home_b = expit(lo_home_b)
        p_away_b = expit(lo_away_b)

        # El empate absorbe la diferencia
        p_draw_b = max(1.0 - p_home_b - p_away_b, 0.01)

        # Renormalizar
        total = p_home_b + p_draw_b + p_away_b
        p_home_b /= total
        p_draw_b /= total
        p_away_b /= total

        return (round(float(p_home_b), 4),
                round(float(p_draw_b), 4),
                round(float(p_away_b), 4))

    def predict_with_boost(self, base_prediction, games_df,
                           descanso_diff=0.0, lesiones=0.0, motivacion=0.0):
        """
        Aplica el boost completo a una predicción del ensemble.

        base_prediction: dict devuelto por EnsembleModel.predict()
        games_df       : datos históricos para calcular forma y H2H
        """
        ht = base_prediction['home_team']
        at = base_prediction['away_team']

        # Fecha más reciente del dataset (proxy de "hoy")
        max_date = pd.to_datetime(games_df['date']).max() + pd.Timedelta(days=1)

        features = build_features(
            games_df, ht, at, max_date,
            descanso_diff=descanso_diff,
            lesiones=lesiones,
            motivacion=motivacion
        )

        ph_b, pd_b, pa_b = self.apply(
            base_prediction['prob_home'],
            base_prediction['prob_draw'],
            base_prediction['prob_away'],
            features
        )

        # Calcular cuánto movió el boost en puntos de prob
        delta_home = round((ph_b - base_prediction['prob_home']) * 100, 1)
        delta_draw = round((pd_b - base_prediction['prob_draw']) * 100, 1)
        delta_away = round((pa_b - base_prediction['prob_away']) * 100, 1)

        return {
            'home_team': ht,
            'away_team': at,
            # Probabilidades ajustadas
            'prob_home': ph_b,
            'prob_draw': pd_b,
            'prob_away': pa_b,
            # Deltas respecto al base
            'delta_home': delta_home,
            'delta_draw': delta_draw,
            'delta_away': delta_away,
            # Features usadas
            'features': {
                'forma_diff':    round(float(features[0]), 3),
                'h2h':           round(float(features[1]), 3),
                'descanso_norm': round(float(features[2]), 3),
                'lesiones_norm': round(float(features[3]), 3),
                'motivacion':    round(float(features[4]), 3),
            },
            # Betas del modelo
            'betas': self.fit_stats.get('betas', {}),
            'n_train': self.n_train,
        }

    def predict_value_boosted(self, base_pred, boosted_pred, markets,
                               min_value_pct=10.0):
        """Detección de valor usando las probabilidades boosteadas."""
        picks = []
        for label, prob, odds in [
            ('1', boosted_pred['prob_home'], markets.get('odds_home')),
            ('X', boosted_pred['prob_draw'], markets.get('odds_draw')),
            ('2', boosted_pred['prob_away'], markets.get('odds_away')),
        ]:
            if not odds or odds <= 1.0:
                continue
            ev = (prob * odds) - 1.0
            prob_mkt = 1.0 / odds
            value_pct = (prob - prob_mkt) / prob_mkt * 100
            if value_pct >= min_value_pct:
                picks.append({
                    'partido':      f"{base_pred['home_team']} vs {base_pred['away_team']}",
                    'pick':         label,
                    'prob_modelo':  round(prob * 100, 1),
                    'prob_base':    round(base_pred[f'prob_{"home" if label=="1" else "draw" if label=="X" else "away"}'] * 100, 1),
                    'prob_mercado': round(prob_mkt * 100, 1),
                    'cuota':        odds,
                    'valor_pct':    round(value_pct, 1),
                    'ev':           round(ev * 100, 1),
                    'modelo':       'Benter Boost',
                })
        return picks


# ── FUNCIÓN DE CONVENIENCIA ───────────────────────────────────────────

def quick_fit_from_backtest_results(games_df, backtest_results_df):
    """
    Ajusta el BenterBoost directamente con los resultados del backtester.
    backtest_results_df: el 'res' DataFrame devuelto por run_backtest()
    """
    # Preparar base_probs_df en el formato que espera fit()
    base_df = backtest_results_df[
        ['date', 'home_team', 'away_team', 'p_home', 'real_result']
    ].rename(columns={'p_home': 'p_home_base'}).copy()

    boost = BenterBoost()
    boost.fit(games_df, base_df)
    return boost
