"""
Backtesting Engine — Cap. 14, "Statistical Sports Models in Excel" (Mack)

Métricas implementadas:
  - Brier Score : mide calibración probabilística (menor = mejor; 0.25 = random)
  - Log Loss    : penaliza más las predicciones muy erróneas
  - ROI simulado: rendimiento apostando cuando EV >= umbral
  - Calibración : ¿las predicciones del 60% ganan el 60% de las veces?
  - Walk-forward: entrena en el pasado, predice el futuro (sin data leakage)
"""

import numpy as np
import pandas as pd
from ensemble import EnsembleModel


# ── WALK-FORWARD BACKTESTING ──────────────────────────────────────────

def run_backtest(games_df, min_train_games=80, step=5,
                 decay_lambda=2.0, bt_weight=0.4,
                 min_value_pct=10.0, stake=1.0):
    """
    Walk-forward backtesting completo.

    Protocolo:
      1. Entrena el ensemble con los primeros `min_train_games` partidos.
      2. Predice los siguientes `step` partidos (sin haberlos visto).
      3. Avanza `step` partidos, reentrenar, predecir de nuevo.
      4. Repite hasta cubrir todo el dataset.

    Retorna:
      results_df : DataFrame fila por fila con predicciones y resultados reales
      metrics    : dict con Brier Score, Log Loss, ROI, nº picks, etc.
      equity     : lista de equity curve acumulada
    """
    df = games_df.copy().reset_index(drop=True)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df['home_score'] = df['home_score'].astype(int)
    df['away_score'] = df['away_score'].astype(int)

    n = len(df)
    if n < min_train_games + step:
        raise ValueError(f"Se necesitan al menos {min_train_games + step} partidos.")

    rows = []
    windows = range(min_train_games, n - step + 1, step)

    for train_end in windows:
        train = df.iloc[:train_end]
        test  = df.iloc[train_end:train_end + step]

        # Entrenar ensemble
        model = EnsembleModel(bt_weight=bt_weight, zsd_weight=round(1-bt_weight,2),
                               decay_lambda=decay_lambda)
        try:
            model.fit(train)
        except Exception:
            continue

        # Predecir cada partido del test
        for _, game in test.iterrows():
            ht, at = game['home_team'], game['away_team']
            if ht not in model.teams or at not in model.teams:
                continue

            try:
                pred = model.predict(ht, at)
            except Exception:
                continue

            # Resultado real
            if game['home_score'] > game['away_score']:
                real = 'home'
            elif game['home_score'] < game['away_score']:
                real = 'away'
            else:
                real = 'draw'

            rows.append({
                'date':       game['date'].date(),
                'home_team':  ht,
                'away_team':  at,
                'home_score': game['home_score'],
                'away_score': game['away_score'],
                'real_result': real,
                # Probabilidades ensemble
                'p_home': pred['prob_home'],
                'p_draw': pred['prob_draw'],
                'p_away': pred['prob_away'],
                # ZSD extras
                'p_btts':    pred['prob_btts'],
                'p_over25':  pred['prob_over25'],
                'lambda_h':  pred['exp_home_goals'],
                'lambda_a':  pred['exp_away_goals'],
                # Train window
                'train_games': train_end,
            })

    if not rows:
        raise ValueError("Sin predicciones generadas. Aumenta el dataset.")

    res = pd.DataFrame(rows)

    # ── MÉTRICAS GLOBALES ────────────────────────────────────────────

    # Brier Score (1X2): media de (prob_pred - I_outcome)²
    brier_scores = []
    log_losses   = []
    for _, r in res.iterrows():
        for outcome, prob_col in [('home','p_home'),('draw','p_draw'),('away','p_away')]:
            y = 1.0 if r['real_result'] == outcome else 0.0
            p = np.clip(r[prob_col], 1e-6, 1-1e-6)
            brier_scores.append((p - y) ** 2)
            log_losses.append(-y * np.log(p) - (1-y) * np.log(1-p))

    brier = np.mean(brier_scores)
    log_loss = np.mean(log_losses)

    # Accuracy: ¿predijo el resultado más probable?
    res['predicted'] = res[['p_home','p_draw','p_away']].idxmax(axis=1).map(
        {'p_home':'home','p_draw':'draw','p_away':'away'})
    accuracy = (res['predicted'] == res['real_result']).mean()

    # ── ROI SIMULADO (apostar cuando hay valor) ───────────────────────
    # Simula cuotas justas con 5% de margen de casa (mercado típico)
    margin = 0.05
    picks_rows = []
    bankroll = [100.0]  # equity curve: empieza en 100 unidades

    for _, r in res.iterrows():
        current = bankroll[-1]
        bet_made = False

        for label, p_col, outcome in [
            ('1', 'p_home', 'home'),
            ('X', 'p_draw', 'draw'),
            ('2', 'p_away', 'away'),
        ]:
            prob_model = r[p_col]
            # Cuota simulada: fair / (1 + margin)
            fair_odds = 1.0 / prob_model if prob_model > 0.01 else 99.0
            market_odds = fair_odds * (1.0 - margin) * (1.0 / (1.0 - margin))
            # En la práctica: cuota mercado ≈ fair × (1 - margen_porcentual)
            # Para simular: usamos prob_mercado = prob_modelo × (1 ± ruido)
            # Añadimos ruido realista ±8% sobre la prob. modelo
            noise = np.random.uniform(-0.08, 0.08)
            prob_market = np.clip(prob_model + noise, 0.05, 0.95)
            market_odds = 1.0 / prob_market

            ev = (prob_model * market_odds) - 1.0
            value_pct = (prob_model - prob_market) / prob_market * 100

            if value_pct >= min_value_pct:
                won = (r['real_result'] == outcome)
                profit = stake * market_odds - stake if won else -stake
                picks_rows.append({
                    'date': r['date'],
                    'partido': f"{r['home_team']} vs {r['away_team']}",
                    'pick': label,
                    'odds': round(market_odds, 2),
                    'prob_model': round(prob_model * 100, 1),
                    'prob_mkt': round(prob_market * 100, 1),
                    'value_pct': round(value_pct, 1),
                    'ev': round(ev * 100, 1),
                    'result': 'WIN' if won else 'LOSS',
                    'profit': round(profit, 2),
                })
                if not bet_made:
                    bankroll.append(current + profit)
                    bet_made = True

        if not bet_made:
            bankroll.append(current)

    picks_df = pd.DataFrame(picks_rows) if picks_rows else pd.DataFrame()

    n_picks = len(picks_rows)
    total_profit = picks_df['profit'].sum() if n_picks > 0 else 0.0
    roi = (total_profit / (n_picks * stake)) * 100 if n_picks > 0 else 0.0
    win_rate = (picks_df['result'] == 'WIN').mean() * 100 if n_picks > 0 else 0.0

    # ── CALIBRACIÓN POR DECILES ──────────────────────────────────────
    all_preds = []
    for _, r in res.iterrows():
        for outcome, prob_col in [('home','p_home'),('draw','p_draw'),('away','p_away')]:
            all_preds.append({
                'prob': r[prob_col],
                'outcome': 1 if r['real_result'] == outcome else 0
            })
    cal_df = pd.DataFrame(all_preds)
    cal_df['bin'] = pd.cut(cal_df['prob'], bins=10, labels=False)
    calibration = cal_df.groupby('bin').agg(
        mean_pred=('prob','mean'),
        mean_actual=('outcome','mean'),
        count=('prob','count')
    ).reset_index().dropna()

    # ── EQUITY CURVE POR PARTIDO ─────────────────────────────────────
    equity_by_date = []
    if not picks_df.empty:
        cum = 100.0
        for _, pk in picks_df.iterrows():
            cum += pk['profit']
            equity_by_date.append({'date': str(pk['date']), 'equity': round(cum, 2)})

    metrics = {
        'total_games_predicted': len(res),
        'brier_score': round(brier, 4),
        'log_loss': round(log_loss, 4),
        'accuracy': round(accuracy * 100, 1),
        'n_picks': n_picks,
        'roi': round(roi, 2),
        'total_profit': round(total_profit, 2),
        'win_rate': round(win_rate, 1),
        'brier_benchmark': 0.25,   # random baseline
        'brier_good': 0.20,        # nivel "bueno"
        'date_range': f"{res['date'].min()} → {res['date'].max()}",
    }

    return res, metrics, calibration.to_dict(orient='records'), equity_by_date, picks_df


def interpret_brier(score):
    """Interpreta el Brier Score en lenguaje natural."""
    if score < 0.18:
        return "Excelente · mejor que la mayoría de modelos comerciales"
    elif score < 0.21:
        return "Muy bueno · comparable con Pinnacle implícito"
    elif score < 0.23:
        return "Bueno · con valor potencial en mercados menos líquidos"
    elif score < 0.25:
        return "Aceptable · cerca del baseline de mercado"
    else:
        return "Por debajo del baseline · revisar datos o parámetros"
