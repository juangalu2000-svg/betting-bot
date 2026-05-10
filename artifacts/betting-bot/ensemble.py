"""
Ensemble Model — Bradley-Terry + ZSD
Basado en "Statistical Sports Models in Excel" - Andrew Mack (cap. Ensemble)

Combina las predicciones de ambos modelos mediante media ponderada.
Los pesos se pueden ajustar manualmente o calibrar por backtesting.

Bradley-Terry: mejor en partidos donde la diferencia de nivel es grande.
ZSD: mejor calibrando empates y mercados de goles.
Ensemble: más robusto que cualquiera de los dos solos.
"""

import numpy as np
import pandas as pd
from bradley_terry import BradleyTerryModel
from zsd_model import ZSDModel


class EnsembleModel:

    def __init__(self, bt_weight=0.40, zsd_weight=0.60,
                 decay_lambda=2.0, l2_bt=0.01, l2_zsd=0.02):
        """
        bt_weight / zsd_weight: pesos del ensemble (deben sumar 1.0).
          BT=0.4 / ZSD=0.6 → ZSD domina los mercados de goles.
          BT=0.5 / ZSD=0.5 → reparto igual.
          Ajusta según resultados del backtesting.
        """
        assert abs(bt_weight + zsd_weight - 1.0) < 1e-6, "Los pesos deben sumar 1.0"
        self.bt_weight  = bt_weight
        self.zsd_weight = zsd_weight

        self.bt  = BradleyTerryModel(decay_lambda=decay_lambda, l2=l2_bt)
        self.zsd = ZSDModel(decay_lambda=decay_lambda, l2=l2_zsd)

        self.is_fitted = False
        self.teams = []
        self.train_stats = {}

    # ------------------------------------------------------------------ #
    #  ENTRENAMIENTO                                                       #
    # ------------------------------------------------------------------ #

    def fit(self, games_df):
        """Entrena ambos modelos con los mismos datos."""
        self.bt.fit(games_df)
        self.zsd.fit(games_df)

        self.teams = self.bt.teams   # ambos tienen los mismos equipos
        self.is_fitted = True

        # Combinar estadísticas
        self.train_stats = {
            **self.bt.train_stats,
            'pi_zsd': self.zsd.train_stats['pi'],
            'bt_weight': self.bt_weight,
            'zsd_weight': self.zsd_weight,
        }
        return self

    # ------------------------------------------------------------------ #
    #  PREDICCIÓN                                                         #
    # ------------------------------------------------------------------ #

    def predict(self, home_team, away_team):
        """
        Predice probabilidades combinando BT y ZSD.

        Para 1X2: media ponderada de ambos modelos.
        Para BTTS/O-U: solo ZSD (BT no modela estos mercados).
        """
        if not self.is_fitted:
            raise RuntimeError("Llama a fit() primero.")

        bt_pred  = self.bt.predict(home_team, away_team)
        zsd_pred = self.zsd.predict(home_team, away_team)

        w_bt  = self.bt_weight
        w_zsd = self.zsd_weight

        # 1X2 ensemble
        ph = w_bt * bt_pred['prob_home'] + w_zsd * zsd_pred['prob_home']
        pd2 = w_bt * bt_pred['prob_draw'] + w_zsd * zsd_pred['prob_draw']
        pa = w_bt * bt_pred['prob_away'] + w_zsd * zsd_pred['prob_away']

        # Renormalizar para asegurar que suman 1
        total = ph + pd2 + pa
        ph /= total; pd2 /= total; pa /= total

        return {
            'home_team': home_team,
            'away_team': away_team,
            # 1X2 ensemble
            'prob_home': round(ph, 4),
            'prob_draw': round(pd2, 4),
            'prob_away': round(pa, 4),
            # Mercados adicionales (solo ZSD)
            'prob_btts':     zsd_pred['prob_btts'],
            'prob_btts_no':  zsd_pred['prob_btts_no'],
            'prob_over25':   zsd_pred['prob_over25'],
            'prob_under25':  zsd_pred['prob_under25'],
            # Goles esperados (ZSD)
            'exp_home_goals':  zsd_pred['exp_home_goals'],
            'exp_away_goals':  zsd_pred['exp_away_goals'],
            'exp_total_goals': zsd_pred['exp_total_goals'],
            # Marcadores exactos (ZSD)
            'top_scores': zsd_pred['top_scores'],
            # Detalle por modelo
            'bt': {
                'prob_home': bt_pred['prob_home'],
                'prob_draw': bt_pred['prob_draw'],
                'prob_away': bt_pred['prob_away'],
                'expected_mov': bt_pred['expected_mov'],
                'rating_home': bt_pred['rating_home'],
                'rating_away': bt_pred['rating_away'],
                'hfa': bt_pred['hfa'],
            },
            'zsd': {
                'prob_home': zsd_pred['prob_home'],
                'prob_draw': zsd_pred['prob_draw'],
                'prob_away': zsd_pred['prob_away'],
                'lambda_home': zsd_pred['lambda_home'],
                'lambda_away': zsd_pred['lambda_away'],
                'hfa': zsd_pred['hfa'],
                'pi': zsd_pred['pi'],
                'atk_home': zsd_pred['atk_home'],
                'def_home': zsd_pred['def_home'],
                'atk_away': zsd_pred['atk_away'],
                'def_away': zsd_pred['def_away'],
            },
            'weights': {'bt': self.bt_weight, 'zsd': self.zsd_weight},
        }

    def predict_value(self, home_team, away_team, markets, min_value_pct=10.0):
        """
        Detecta valor en todos los mercados disponibles.
        Usa probabilidades del ensemble para 1X2 y ZSD puro para BTTS/O-U.
        """
        pred = self.predict(home_team, away_team)
        picks = []

        market_map = [
            ('1',          pred['prob_home'],    markets.get('odds_home'),    'Ensemble'),
            ('X',          pred['prob_draw'],    markets.get('odds_draw'),    'Ensemble'),
            ('2',          pred['prob_away'],    markets.get('odds_away'),    'Ensemble'),
            ('BTTS Sí',    pred['prob_btts'],    markets.get('odds_btts_yes'),'ZSD'),
            ('BTTS No',    pred['prob_btts_no'], markets.get('odds_btts_no'), 'ZSD'),
            ('Más 2.5',    pred['prob_over25'],  markets.get('odds_over25'),  'ZSD'),
            ('Menos 2.5',  pred['prob_under25'], markets.get('odds_under25'), 'ZSD'),
        ]

        for label, prob, odds, source in market_map:
            if not odds or odds <= 1.0:
                continue
            ev = (prob * odds) - 1.0
            prob_mkt = 1.0 / odds
            value_pct = (prob - prob_mkt) / prob_mkt * 100
            if value_pct >= min_value_pct:
                picks.append({
                    'partido':      f"{home_team} vs {away_team}",
                    'pick':         label,
                    'prob_modelo':  round(prob * 100, 1),
                    'prob_mercado': round(prob_mkt * 100, 1),
                    'cuota':        odds,
                    'valor_pct':    round(value_pct, 1),
                    'ev':           round(ev * 100, 1),
                    'modelo':       source,
                })
        return picks

    def get_rankings(self):
        """
        Rankings combinados:
        - Rating BT (fuerza global)
        - Ataque ZSD
        - Defensa ZSD
        """
        if not self.is_fitted:
            raise RuntimeError("Modelo no entrenado.")

        bt_ranks  = self.bt.get_rankings().set_index('equipo')
        zsd_ranks = self.zsd.get_rankings().set_index('equipo')

        rows = []
        for team in self.teams:
            bt_r   = bt_ranks.loc[team, 'rating'] if team in bt_ranks.index else 0
            atk    = zsd_ranks.loc[team, 'ataque']  if team in zsd_ranks.index else 0
            defs   = zsd_ranks.loc[team, 'defensa'] if team in zsd_ranks.index else 0
            neto   = zsd_ranks.loc[team, 'rating_neto'] if team in zsd_ranks.index else 0
            rows.append({
                'equipo': team,
                'rating_bt': bt_r,
                'ataque_zsd': atk,
                'defensa_zsd': defs,
                'neto_zsd': neto,
            })

        df = pd.DataFrame(rows).sort_values('rating_bt', ascending=False).reset_index(drop=True)
        df.insert(0, 'rank', range(1, len(df) + 1))
        return df
