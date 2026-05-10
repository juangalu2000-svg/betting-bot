"""
ZSD — Zero-inflated Score Distribution
Basado en "Statistical Sports Models in Excel" - Andrew Mack

Modela marcadores de fútbol como dos distribuciones de Poisson independientes
con inflación de ceros (exceso de 0-0 que Poisson estándar subestima).

Ventaja sobre Bradley-Terry:
  - Probabilidad de empate calculada directamente desde la distribución
    (no estimada con normal) → mucho más precisa
  - Da la matriz completa de marcadores exactos (1-0, 0-0, 2-1, etc.)
  - Permite calcular BTTS, Over/Under, córners esperados, etc.

Parámetros del modelo:
  α_i  = fuerza de ataque del equipo i  (en escala log)
  β_i  = fuerza de defensa del equipo i (en escala log, negativo = buena defensa)
  γ    = ventaja de jugar en casa (Home Field Advantage)
  π    = probabilidad extra de 0-0 (zero inflation)

Lambdas de Poisson por partido:
  λ_home = exp(α_home + β_away + γ)    ← ataque local vs defensa visitante + HFA
  λ_away = exp(α_away + β_home)        ← ataque visitante vs defensa local
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
import warnings
warnings.filterwarnings('ignore')


class ZSDModel:

    def __init__(self, max_goals=7, l2=0.02, decay_lambda=2.0):
        """
        max_goals  : máximo de goles por equipo para la matriz de marcadores
        l2         : regularización L2 (evita sobreajuste con datos escasos)
        decay_lambda: velocidad de decay temporal (misma que Bradley-Terry)
        """
        self.max_goals = max_goals
        self.l2 = l2
        self.decay_lambda = decay_lambda

        self.attack = {}    # α_i por equipo
        self.defense = {}   # β_i por equipo
        self.hfa = 0.3      # γ
        self.pi = 0.05      # zero inflation

        self.teams = []
        self.is_fitted = False
        self.train_stats = {}

    # ------------------------------------------------------------------ #
    #  DECAY TEMPORAL (igual que Bradley-Terry)                           #
    # ------------------------------------------------------------------ #

    def _compute_weights(self, df):
        if self.decay_lambda == 0:
            return np.ones(len(df))
        today = df['date'].max()
        days_ago = (today - df['date']).dt.days.values.astype(float)
        w = np.exp(-self.decay_lambda * days_ago / 365.0)
        return w / w.max()

    # ------------------------------------------------------------------ #
    #  FUNCIONES CORE DEL MODELO                                          #
    # ------------------------------------------------------------------ #

    def _lambdas(self, home, away, attack, defense):
        """Calcula λ_home y λ_away para un partido."""
        lh = np.exp(attack[home] + defense[away] + self.hfa)
        la = np.exp(attack[away] + defense[home])
        return lh, la

    def _score_prob(self, h, a, lh, la, pi):
        """
        P(home=h, away=a) con zero inflation.
        El 0-0 recibe una probabilidad extra π.
        """
        ph = poisson.pmf(h, lh)
        pa = poisson.pmf(a, la)
        if h == 0 and a == 0:
            return pi + (1.0 - pi) * ph * pa
        return (1.0 - pi) * ph * pa

    def _neg_log_likelihood(self, params, df, teams, weights):
        n = len(teams)
        hfa = params[0]
        pi = np.clip(params[1], 0.0, 0.45)
        attack  = {t: params[2 + i]     for i, t in enumerate(teams)}
        defense = {t: params[2 + n + i] for i, t in enumerate(teams)}

        # Guardar HFA y PI temporalmente para _lambdas
        self.hfa = hfa

        ll = 0.0
        for idx, row in df.iterrows():
            lh = np.exp(attack[row['home_team']] + defense[row['away_team']] + hfa)
            la = np.exp(attack[row['away_team']] + defense[row['home_team']])
            p = self._score_prob(int(row['home_score']), int(row['away_score']), lh, la, pi)
            ll += weights[idx] * np.log(max(p, 1e-12))

        # L2 en ataque y defensa (no en HFA ni pi)
        l2_pen = self.l2 * (np.sum(np.array(list(attack.values())) ** 2) +
                             np.sum(np.array(list(defense.values())) ** 2))
        return -ll + l2_pen

    # ------------------------------------------------------------------ #
    #  ENTRENAMIENTO                                                       #
    # ------------------------------------------------------------------ #

    def fit(self, games_df):
        """
        Entrena el modelo con datos históricos de goles.
        Requiere columnas: date, home_team, away_team, home_score, away_score
        """
        df = games_df.copy().reset_index(drop=True)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # Filtrar partidos con marcador válido
        df = df.dropna(subset=['home_score', 'away_score'])
        df['home_score'] = df['home_score'].astype(int)
        df['away_score'] = df['away_score'].astype(int)

        self.teams = sorted(set(df['home_team'].tolist() + df['away_team'].tolist()))
        n = len(self.teams)
        weights = self._compute_weights(df)
        df['weight'] = weights

        # Inicializar: HFA=0.3, pi=0.05, ataque=0, defensa=0
        x0 = [0.3, 0.05] + [0.0] * n + [0.0] * n

        # Bounds: HFA libre, pi ∈ [0, 0.45], ataque/defensa libres
        bounds = [(None, None), (0.0, 0.45)] + \
                 [(None, None)] * n + [(None, None)] * n

        result = minimize(
            self._neg_log_likelihood, x0,
            args=(df, self.teams, weights),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 15000, 'ftol': 1e-12}
        )

        self.hfa = result.x[0]
        self.pi  = np.clip(result.x[1], 0.0, 0.45)
        self.attack  = {t: result.x[2 + i]     for i, t in enumerate(self.teams)}
        self.defense = {t: result.x[2 + n + i] for i, t in enumerate(self.teams)}

        # Normalizar: ataque medio = 0, defensa media = 0
        mean_atk = np.mean(list(self.attack.values()))
        mean_def = np.mean(list(self.defense.values()))
        self.attack  = {t: v - mean_atk for t, v in self.attack.items()}
        self.defense = {t: v - mean_def for t, v in self.defense.items()}

        self.train_stats = {
            'total_games': len(df),
            'teams': len(self.teams),
            'hfa': round(self.hfa, 4),
            'pi': round(self.pi, 4),
            'date_range': f"{df['date'].min().date()} → {df['date'].max().date()}",
            'effective_games': round(weights.sum(), 1),
        }

        self.is_fitted = True
        self._df = df
        return self

    # ------------------------------------------------------------------ #
    #  MATRIZ DE MARCADORES                                               #
    # ------------------------------------------------------------------ #

    def score_matrix(self, home_team, away_team):
        """
        Devuelve una matriz (max_goals+1) × (max_goals+1) con
        P(home=h, away=a) para todos los marcadores posibles.
        """
        if not self.is_fitted:
            raise RuntimeError("Llama a fit() primero.")

        lh = np.exp(self.attack[home_team] + self.defense[away_team] + self.hfa)
        la = np.exp(self.attack[away_team] + self.defense[home_team])

        mg = self.max_goals
        matrix = np.zeros((mg + 1, mg + 1))
        for h in range(mg + 1):
            for a in range(mg + 1):
                matrix[h, a] = self._score_prob(h, a, lh, la, self.pi)

        # Normalizar para que sume 1 (compensar masa truncada)
        matrix /= matrix.sum()
        return matrix, lh, la

    # ------------------------------------------------------------------ #
    #  PREDICCIÓN COMPLETA                                                #
    # ------------------------------------------------------------------ #

    def predict(self, home_team, away_team):
        """
        Devuelve probabilidades 1X2, BTTS, O/U 2.5, goles esperados
        y el top-8 de marcadores exactos más probables.
        """
        for t in [home_team, away_team]:
            if t not in self.attack:
                raise ValueError(f"Equipo no encontrado: '{t}'")

        matrix, lh, la = self.score_matrix(home_team, away_team)
        mg = self.max_goals

        # 1X2
        prob_home = float(np.sum(np.tril(matrix, -1)))   # h > a
        prob_draw = float(np.trace(matrix))               # h == a
        prob_away = float(np.sum(np.triu(matrix, 1)))     # a > h

        # BTTS (ambos equipos marcan)
        prob_btts = float(1.0 - np.sum(matrix[0, :]) - np.sum(matrix[:, 0]) + matrix[0, 0])

        # Over/Under 2.5
        prob_over25 = 0.0
        prob_under25 = 0.0
        for h in range(mg + 1):
            for a in range(mg + 1):
                total = h + a
                if total > 2.5:
                    prob_over25 += matrix[h, a]
                else:
                    prob_under25 += matrix[h, a]

        # Goles esperados
        exp_home = float(lh)
        exp_away = float(la)
        exp_total = exp_home + exp_away

        # Top 8 marcadores exactos
        flat = [(h, a, matrix[h, a]) for h in range(mg + 1) for a in range(mg + 1)]
        flat.sort(key=lambda x: -x[2])
        top_scores = [
            {'score': f"{h}-{a}", 'prob': round(float(p) * 100, 2)}
            for h, a, p in flat[:8]
        ]

        return {
            'home_team': home_team,
            'away_team': away_team,
            # 1X2
            'prob_home': round(prob_home, 4),
            'prob_draw': round(prob_draw, 4),
            'prob_away': round(prob_away, 4),
            # Mercados adicionales
            'prob_btts': round(prob_btts, 4),
            'prob_btts_no': round(1.0 - prob_btts, 4),
            'prob_over25': round(prob_over25, 4),
            'prob_under25': round(prob_under25, 4),
            # Goles esperados
            'exp_home_goals': round(exp_home, 2),
            'exp_away_goals': round(exp_away, 2),
            'exp_total_goals': round(exp_total, 2),
            # Parámetros del modelo
            'lambda_home': round(lh, 4),
            'lambda_away': round(la, 4),
            'hfa': round(self.hfa, 4),
            'pi': round(self.pi, 4),
            'atk_home': round(self.attack[home_team], 4),
            'def_home': round(self.defense[home_team], 4),
            'atk_away': round(self.attack[away_team], 4),
            'def_away': round(self.defense[away_team], 4),
            # Marcadores exactos
            'top_scores': top_scores,
        }

    def predict_value(self, home_team, away_team, markets, min_value_pct=10.0):
        """
        Calcula EV para múltiples mercados.

        markets: dict con cuotas opcionales:
          {
            'odds_home': 2.10, 'odds_draw': 3.40, 'odds_away': 3.60,
            'odds_btts_yes': 1.80, 'odds_btts_no': 1.95,
            'odds_over25': 1.90, 'odds_under25': 1.95,
          }
        """
        pred = self.predict(home_team, away_team)
        picks = []

        market_map = [
            ('1',       pred['prob_home'],    markets.get('odds_home')),
            ('X',       pred['prob_draw'],    markets.get('odds_draw')),
            ('2',       pred['prob_away'],    markets.get('odds_away')),
            ('BTTS Sí', pred['prob_btts'],    markets.get('odds_btts_yes')),
            ('BTTS No', pred['prob_btts_no'], markets.get('odds_btts_no')),
            ('Más 2.5', pred['prob_over25'],  markets.get('odds_over25')),
            ('Menos 2.5', pred['prob_under25'], markets.get('odds_under25')),
        ]

        for label, prob, odds in market_map:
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
                    'modelo': 'ZSD',
                })
        return picks

    def get_rankings(self):
        """Rankings combinados ataque + defensa."""
        if not self.is_fitted:
            raise RuntimeError("Modelo no entrenado.")
        rows = []
        for i, team in enumerate(
            sorted(self.teams, key=lambda t: -(self.attack[t] - self.defense[t]))
        ):
            rows.append({
                'rank': i + 1,
                'equipo': team,
                'ataque': round(self.attack[team], 4),
                'defensa': round(self.defense[team], 4),
                'rating_neto': round(self.attack[team] - self.defense[team], 4),
            })
        return pd.DataFrame(rows)
