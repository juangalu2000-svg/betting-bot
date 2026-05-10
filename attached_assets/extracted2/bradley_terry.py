"""
Bradley-Terry Model con pesos temporales (Time Decay)
Basado en "Statistical Sports Models in Excel" - Andrew Mack

Mejora clave (cap. Ensemble + cap. 14 backtesting):
  Los partidos más recientes pesan más en el MLE.
  Fórmula de decay: w = exp(-lambda * dias_desde_partido / 365)
  lambda=0 → todos iguales | lambda=2 → hace 1 año pesa 14% de hoy
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


class BradleyTerryModel:

    def __init__(self, hfa_prior=0.1, decay_lambda=2.0, l2=0.01):
        """
        l2: penalización L2 (ridge) sobre los ratings.
            Evita que los parámetros diverjan con datos escasos.
            0.001 = muy suave | 0.01 = moderada (default) | 0.1 = fuerte
        """
        self.hfa_prior = hfa_prior
        self.decay_lambda = decay_lambda
        self.l2 = l2
        self.ratings = {}
        self.hfa = hfa_prior
        self.reg_intercept = None
        self.reg_coef = None
        self.reg_std_error = None
        self.teams = []
        self.is_fitted = False
        self.train_stats = {}

    def _compute_weights(self, df):
        if self.decay_lambda == 0:
            return np.ones(len(df))
        today = df['date'].max()
        days_ago = (today - df['date']).dt.days.values.astype(float)
        w = np.exp(-self.decay_lambda * days_ago / 365.0)
        return w / w.max()

    def _logistic(self, hfa, hr, ar):
        return 1.0 / (1.0 + np.exp(-(hfa + hr - ar)))

    def _neg_log_likelihood(self, params, df, teams, weights):
        hfa = params[0]
        ratings = {t: params[i + 1] for i, t in enumerate(teams)}
        ll = 0.0
        for idx, row in df.iterrows():
            p = self._logistic(hfa, ratings[row['home_team']], ratings[row['away_team']])
            w = weights[idx]
            r = row['result']
            if r == 1:
                ll += w * np.log(max(p, 1e-10))
            elif r == 0:
                ll += w * np.log(max(1 - p, 1e-10))
            else:
                ll += w * (0.5 * np.log(max(p, 1e-10)) +
                           0.5 * np.log(max(1 - p, 1e-10)))
        # L2 regularization: penaliza ratings extremos
        l2_penalty = self.l2 * np.sum(params[1:] ** 2)
        return -ll + l2_penalty

    def fit(self, games_df):
        df = games_df.copy().reset_index(drop=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        df['mov'] = df['home_score'] - df['away_score']
        df['result'] = df['mov'].apply(lambda x: 1 if x > 0 else (0 if x < 0 else 0.5))

        self.teams = sorted(set(df['home_team'].tolist() + df['away_team'].tolist()))
        n = len(self.teams)
        weights = self._compute_weights(df)
        df['weight'] = weights

        x0 = [self.hfa_prior] + [1.0] * n
        result = minimize(self._neg_log_likelihood, x0,
                          args=(df, self.teams, weights),
                          method='L-BFGS-B',
                          options={'maxiter': 10000, 'ftol': 1e-12})

        self.hfa = result.x[0]
        self.ratings = {t: result.x[i + 1] for i, t in enumerate(self.teams)}
        mean_r = np.mean(list(self.ratings.values()))
        self.ratings = {t: r - mean_r for t, r in self.ratings.items()}

        # Regresión WLS: MOV ~ logistic
        df['logistic'] = df.apply(
            lambda row: self._logistic(
                self.hfa, self.ratings[row['home_team']], self.ratings[row['away_team']]), axis=1)
        X = df['logistic'].values
        y = df['mov'].values
        w = weights
        X_aug = np.column_stack([np.ones(len(X)), X])
        W = np.diag(w)
        beta = np.linalg.lstsq(X_aug.T @ W @ X_aug, X_aug.T @ W @ y, rcond=None)[0]
        self.reg_intercept = beta[0]
        self.reg_coef = beta[1]
        residuals = y - (self.reg_intercept + self.reg_coef * X)
        self.reg_std_error = np.sqrt(np.average(residuals**2, weights=w))

        self.train_stats = {
            'total_games': len(df),
            'teams': len(self.teams),
            'date_range': f"{df['date'].min().date()} → {df['date'].max().date()}",
            'hfa': round(self.hfa, 4),
            'decay_lambda': self.decay_lambda,
            'effective_games': round(weights.sum(), 1),
            'recent_weight_pct': round(
                weights[weights > 0.5].sum() / weights.sum() * 100, 1),
        }
        self.is_fitted = True
        self._df = df
        return self

    def predict(self, home_team, away_team):
        if not self.is_fitted:
            raise RuntimeError("Llama a fit() primero.")
        for t in [home_team, away_team]:
            if t not in self.ratings:
                raise ValueError(f"Equipo no encontrado: '{t}'")

        p_raw = self._logistic(self.hfa, self.ratings[home_team], self.ratings[away_team])
        emov = self.reg_intercept + self.reg_coef * p_raw

        prob_home = 1 - norm.cdf(0, loc=emov, scale=self.reg_std_error)
        prob_away = norm.cdf(0, loc=emov, scale=self.reg_std_error)
        prob_draw = (norm.cdf(0.5, loc=emov, scale=self.reg_std_error) -
                     norm.cdf(-0.5, loc=emov, scale=self.reg_std_error))
        adj = prob_draw / 2
        return {
            'home_team': home_team, 'away_team': away_team,
            'prob_home': round(max(prob_home - adj, 0.001), 4),
            'prob_draw': round(prob_draw, 4),
            'prob_away': round(max(prob_away - adj, 0.001), 4),
            'expected_mov': round(emov, 2),
            'spread_line': round(-emov, 2),
            'rating_home': round(self.ratings[home_team], 4),
            'rating_away': round(self.ratings[away_team], 4),
            'hfa': round(self.hfa, 4),
        }

    def predict_value(self, home_team, away_team,
                      odds_home, odds_draw, odds_away, min_value_pct=10.0):
        pred = self.predict(home_team, away_team)
        picks = []
        for label, prob, odds in [
            ('1', pred['prob_home'], odds_home),
            ('X', pred['prob_draw'], odds_draw),
            ('2', pred['prob_away'], odds_away),
        ]:
            if not odds or odds <= 1.0:
                continue
            ev = (prob * odds) - 1.0
            prob_mkt = 1.0 / odds
            value_pct = (prob - prob_mkt) / prob_mkt * 100
            if value_pct >= min_value_pct:
                picks.append({
                    'partido': f"{home_team} vs {away_team}",
                    'pick': label,
                    'prob_modelo': round(prob * 100, 1),
                    'prob_mercado': round(prob_mkt * 100, 1),
                    'cuota': odds,
                    'valor_pct': round(value_pct, 1),
                    'ev': round(ev * 100, 1),
                })
        return picks

    def get_rankings(self):
        if not self.is_fitted:
            raise RuntimeError("Modelo no entrenado.")
        rows = []
        df = self._df
        for i, (team, rating) in enumerate(
                sorted(self.ratings.items(), key=lambda x: -x[1])):
            games = df[(df['home_team'] == team) | (df['away_team'] == team)]
            recent_w = round(games.nlargest(5, 'weight')['weight'].mean(), 2) if not games.empty else 0
            rows.append({'rank': i + 1, 'equipo': team,
                         'rating': round(rating, 4), 'peso_reciente': recent_w})
        return pd.DataFrame(rows)
