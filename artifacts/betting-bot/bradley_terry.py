"""
Bradley-Terry Model para apuestas deportivas
Basado en "Statistical Sports Models in Excel" - Andrew Mack

Implementación en Python con MLE (Maximum Likelihood Estimation)
usando SciPy como equivalente al Solver de Excel.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


class BradleyTerryModel:
    """
    Modelo pairwise de comparación que estima la fuerza latente de cada
    equipo a partir de resultados observados. Usa MLE para encontrar
    los ratings que maximizan la probabilidad de los resultados históricos.

    Fórmula central (del libro, pág. 6):
        P(home_win) = 1 / (1 + exp(-(HFA + rating_home - rating_away)))
    """

    def __init__(self, hfa_prior=0.1):
        self.hfa_prior = hfa_prior      # Home Field Advantage inicial
        self.ratings = {}               # {equipo: rating}
        self.hfa = hfa_prior
        self.reg_intercept = None       # Coeficientes de la regresión lineal
        self.reg_coef = None
        self.reg_std_error = None
        self.teams = []
        self.is_fitted = False

    # ------------------------------------------------------------------ #
    #  FUNCIONES INTERNAS                                                  #
    # ------------------------------------------------------------------ #

    def _logistic(self, hfa, home_rating, away_rating):
        """Función logística del libro: P(home_win) = 1/(1+exp(-(HFA+HT-AT)))"""
        return 1.0 / (1.0 + np.exp(-(hfa + home_rating - away_rating)))

    def _log_likelihood(self, params, games_df, teams):
        """
        Función de log-verosimilitud que maximizamos con MLE.
        params[0] = HFA, params[1:] = ratings de cada equipo.
        """
        hfa = params[0]
        ratings = {team: params[i + 1] for i, team in enumerate(teams)}

        ll = 0.0
        for _, row in games_df.iterrows():
            p_home = self._logistic(hfa, ratings[row['home_team']], ratings[row['away_team']])
            # 1 = home win, 0 = away win, 0.5 = draw
            result = row['result']
            if result == 1:
                ll += np.log(max(p_home, 1e-10))
            elif result == 0:
                ll += np.log(max(1 - p_home, 1e-10))
            else:  # draw → tratado como 0.5 (ajuste para fútbol)
                ll += 0.5 * np.log(max(p_home, 1e-10)) + \
                      0.5 * np.log(max(1 - p_home, 1e-10))
        return -ll  # negativo porque minimize() minimiza

    # ------------------------------------------------------------------ #
    #  ENTRENAMIENTO                                                       #
    # ------------------------------------------------------------------ #

    def fit(self, games_df):
        """
        Entrena el modelo con un DataFrame histórico de partidos.

        Columnas requeridas:
            - home_team  (str)
            - away_team  (str)
            - home_score (int)
            - away_score (int)

        El modelo genera automáticamente:
            - result (1=home win, 0=away win, 0.5=draw)
            - mov    (margin of victory del local)
        """
        df = games_df.copy()

        # Derivar resultado y margen
        df['mov'] = df['home_score'] - df['away_score']
        df['result'] = df['mov'].apply(
            lambda x: 1 if x > 0 else (0 if x < 0 else 0.5)
        )

        self.teams = sorted(set(df['home_team'].tolist() + df['away_team'].tolist()))
        n = len(self.teams)

        # Parámetros iniciales: HFA=0.1, todos los ratings=1.0
        x0 = [self.hfa_prior] + [1.0] * n

        # MLE con L-BFGS-B (equivalente al Solver de Excel)
        result = minimize(
            self._log_likelihood,
            x0,
            args=(df, self.teams),
            method='L-BFGS-B',
            options={'maxiter': 10000, 'ftol': 1e-12}
        )

        self.hfa = result.x[0]
        self.ratings = {team: result.x[i + 1] for i, team in enumerate(self.teams)}

        # Normalizar ratings (media = 0) para mejor interpretación
        mean_r = np.mean(list(self.ratings.values()))
        self.ratings = {t: r - mean_r for t, r in self.ratings.items()}

        # Calcular logistic outputs para cada partido histórico
        df['logistic'] = df.apply(
            lambda row: self._logistic(
                self.hfa,
                self.ratings[row['home_team']],
                self.ratings[row['away_team']]
            ), axis=1
        )

        # Regresión lineal: MOV ~ logistic_output (como en el libro, pág. 6)
        X = df['logistic'].values
        y = df['mov'].values
        # OLS manual
        X_aug = np.column_stack([np.ones(len(X)), X])
        beta = np.linalg.lstsq(X_aug, y, rcond=None)[0]
        self.reg_intercept = beta[0]
        self.reg_coef = beta[1]
        residuals = y - (self.reg_intercept + self.reg_coef * X)
        self.reg_std_error = np.std(residuals, ddof=2)

        self.is_fitted = True
        self._df = df  # guardar para stats
        return self

    # ------------------------------------------------------------------ #
    #  PREDICCIÓN                                                         #
    # ------------------------------------------------------------------ #

    def predict(self, home_team, away_team):
        """
        Genera predicción completa para un partido.

        Retorna dict con:
            - prob_home    : probabilidad de victoria local
            - prob_away    : probabilidad de victoria visitante
            - prob_draw    : probabilidad de empate (estimada)
            - expected_mov : margen de victoria esperado (positivo = local gana)
            - spread_line  : línea de hándicap sugerida
        """
        if not self.is_fitted:
            raise RuntimeError("El modelo no ha sido entrenado. Llama a fit() primero.")

        if home_team not in self.ratings:
            raise ValueError(f"Equipo no encontrado: {home_team}")
        if away_team not in self.ratings:
            raise ValueError(f"Equipo no encontrado: {away_team}")

        p_home_raw = self._logistic(
            self.hfa,
            self.ratings[home_team],
            self.ratings[away_team]
        )

        # MOV esperado vía regresión (como en libro)
        expected_mov = self.reg_intercept + self.reg_coef * p_home_raw

        # Convertir MOV a probabilidades usando distribución normal
        # P(home_win) = P(MOV > 0)
        prob_home = 1 - norm.cdf(0, loc=expected_mov, scale=self.reg_std_error)
        prob_away = norm.cdf(0, loc=expected_mov, scale=self.reg_std_error)

        # Estimación de empate (solo relevante para fútbol)
        # Zona ±0.5 alrededor de 0 en la distribución de MOV
        prob_draw_raw = norm.cdf(0.5, loc=expected_mov, scale=self.reg_std_error) - \
                        norm.cdf(-0.5, loc=expected_mov, scale=self.reg_std_error)

        # Ajuste: reasignar prob_draw desde home/away
        adj = prob_draw_raw / 2
        prob_home_adj = prob_home - adj
        prob_away_adj = prob_away - adj

        return {
            'home_team': home_team,
            'away_team': away_team,
            'prob_home': round(max(prob_home_adj, 0), 4),
            'prob_draw': round(prob_draw_raw, 4),
            'prob_away': round(max(prob_away_adj, 0), 4),
            'expected_mov': round(expected_mov, 2),
            'spread_line': round(-expected_mov, 2),  # línea de hándicap
            'rating_home': round(self.ratings[home_team], 4),
            'rating_away': round(self.ratings[away_team], 4),
            'hfa': round(self.hfa, 4),
        }

    def predict_value(self, home_team, away_team, odds_home, odds_draw, odds_away,
                      min_value_pct=10.0):
        """
        Calcula el valor esperado (EV) comparando probabilidades propias vs mercado.

        Parámetros:
            odds_*       : cuotas decimales (ej: 2.10)
            min_value_pct: umbral mínimo de valor en % (default: 10%)

        Retorna lista de picks con valor positivo.
        """
        pred = self.predict(home_team, away_team)
        picks = []

        markets = [
            ('1', pred['prob_home'], odds_home),
            ('X', pred['prob_draw'], odds_draw),
            ('2', pred['prob_away'], odds_away),
        ]

        for label, prob_model, odds in markets:
            if odds is None or odds <= 1.0:
                continue
            # EV = (prob_propia × cuota) - 1
            ev = (prob_model * odds) - 1.0
            # Valor como % de la cuota implícita del mercado
            prob_market = 1.0 / odds
            value_pct = (prob_model - prob_market) / prob_market * 100

            if value_pct >= min_value_pct:
                picks.append({
                    'partido': f"{home_team} vs {away_team}",
                    'pick': label,
                    'prob_modelo': round(prob_model * 100, 1),
                    'prob_mercado': round(prob_market * 100, 1),
                    'cuota': odds,
                    'valor_pct': round(value_pct, 1),
                    'ev': round(ev * 100, 1),
                })

        return picks

    # ------------------------------------------------------------------ #
    #  TABLA DE RATINGS                                                   #
    # ------------------------------------------------------------------ #

    def get_rankings(self):
        """Devuelve DataFrame con ratings ordenados de mayor a menor."""
        if not self.is_fitted:
            raise RuntimeError("Modelo no entrenado.")
        df = pd.DataFrame([
            {'equipo': t, 'rating': round(r, 4)}
            for t, r in sorted(self.ratings.items(), key=lambda x: -x[1])
        ])
        df['rank'] = range(1, len(df) + 1)
        return df[['rank', 'equipo', 'rating']]
