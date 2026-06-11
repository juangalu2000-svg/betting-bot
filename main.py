from flask import Flask, render_template, request, jsonify
from ensemble import EnsembleModel
from data_client import (FootballDataClient as FootballDataOrgClient,
                          fetch_fdcuk_multi, get_sample_data, FDCUK_LEAGUES)
import pandas as pd

app = Flask(__name__, template_folder='templates')
_model  = EnsembleModel()
_boost  = None
_boost_df = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/train', methods=['POST'])
def train():
    global _model
    body    = request.json
    league  = body.get('league', 'demo_la_liga')
    seasons = body.get('seasons', [2024, 2025])
    api_key = body.get('api_key', '').strip()
    decay   = float(body.get('decay', 2.0))
    bt_w    = float(body.get('bt_weight', 0.40))

    try:
        if league.startswith('demo_'):
            df = get_sample_data(league.replace('demo_', ''))
            label = league.replace('demo_', '').replace('_', ' ').title() + ' (demo)'

        elif league.startswith('fdcuk_'):
            # football-data.co.uk — sin API key, datos reales
            real_league = league.replace('fdcuk_', '')
            print(f"Descargando {real_league} temporadas {seasons} desde football-data.co.uk...")
            df = fetch_fdcuk_multi(real_league, seasons)
            label = real_league.replace('_', ' ').title() + f' ({min(seasons)}/{max(seasons)+1})'

        else:
            # football-data.org — requiere API key, solo temporada actual gratis
            if not api_key:
                return jsonify({'error': 'Introduce una API key para football-data.org, '
                                        'o usa la fuente football-data.co.uk (gratis, sin key).'}), 400
            client = FootballDataOrgClient(api_key)
            dfs = []
            for s in seasons:
                try:
                    ds = client.get_matches(league, s)
                    if not ds.empty: dfs.append(ds)
                except Exception as e:
                    print(f"  Temporada {s}: {e}")
            if not dfs:
                return jsonify({'error': 'Sin partidos. Recuerda: football-data.org gratuito '
                                        'solo da la temporada actual.'}), 400
            df = pd.concat(dfs, ignore_index=True).drop_duplicates(
                subset=['date', 'home_team', 'away_team']
            ).sort_values('date').reset_index(drop=True)
            label = league.replace('_', ' ').title()

        if df.empty:
            return jsonify({'error': 'No se encontraron partidos para esa selección.'}), 400

        _model = EnsembleModel(bt_weight=bt_w, zsd_weight=round(1-bt_w, 2),
                               decay_lambda=decay)
        _model.fit(df)
        s = _model.train_stats

        # Cuotas Bet365 disponibles en el CSV
        has_odds = bool(df['odds_home_b365'].notna().any()) if 'odds_home_b365' in df.columns else False

        return jsonify({
            'ok': True, 'league': label,
            'games': s['total_games'], 'effective_games': s['effective_games'],
            'teams': _model.teams, 'hfa_bt': s['hfa'], 'pi_zsd': s['pi_zsd'],
            'decay': decay, 'bt_weight': bt_w, 'zsd_weight': round(1-bt_w, 2),
            'date_range': s['date_range'],
            'recent_weight_pct': s.get('recent_weight_pct', '—'),
            'has_b365_odds': has_odds,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict_route():
    if not _model.is_fitted:
        return jsonify({'error': 'Entrena el modelo primero.'}), 400
    body = request.json
    try:
        pred = _model.predict(body['home'], body['away'])
        picks, mv = [], body.get('min_value', 10)
        markets = {k: body.get(k) for k in
                   ['odds_home','odds_draw','odds_away',
                    'odds_btts_yes','odds_btts_no','odds_over25','odds_under25']}
        if any(v for v in markets.values()):
            picks = _model.predict_value(body['home'], body['away'], markets, mv)
        return jsonify({'prediction': pred, 'picks': picks, 'min_value': mv})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/rankings')
def rankings():
    if not _model.is_fitted:
        return jsonify({'error': 'Modelo no entrenado.'}), 400
    return jsonify(_model.get_rankings().to_dict(orient='records'))


@app.route('/api/scan', methods=['POST'])
def scan():
    if not _model.is_fitted:
        return jsonify({'error': 'Entrena el modelo primero.'}), 400
    body = request.json
    all_picks = []
    for g in body.get('games', []):
        try:
            markets = {k: g.get(k) for k in
                       ['odds_home','odds_draw','odds_away',
                        'odds_btts_yes','odds_btts_no','odds_over25','odds_under25']}
            picks = _model.predict_value(g['home'], g['away'], markets,
                                          body.get('min_value', 10))
            all_picks.extend(picks)
        except Exception:
            continue
    return jsonify({'picks': all_picks})


@app.route('/api/backtest', methods=['POST'])
def backtest_route():
    from backtest import run_backtest, interpret_brier
    import numpy as np
    body    = request.json
    league  = body.get('league', 'demo_la_liga')
    seasons = body.get('seasons', [2024])
    api_key = body.get('api_key', '').strip()
    decay   = float(body.get('decay', 2.0))
    bt_w    = float(body.get('bt_weight', 0.4))
    min_val = float(body.get('min_value', 10.0))
    min_tr  = int(body.get('min_train', 60))
    step    = int(body.get('step', 5))

    try:
        if league.startswith('demo_'):
            df = get_sample_data(league.replace('demo_', ''))
        elif league.startswith('fdcuk_'):
            df = fetch_fdcuk_multi(league.replace('fdcuk_', ''), seasons)
        else:
            if not api_key:
                return jsonify({'error': 'API key requerida para football-data.org.'}), 400
            client = FootballDataOrgClient(api_key)
            dfs = [client.get_matches(league, s) for s in seasons]
            df = pd.concat([d for d in dfs if not d.empty], ignore_index=True)

        np.random.seed(42)
        res, metrics, calibration, equity, picks_df = run_backtest(
            df, min_train_games=min_tr, step=step,
            decay_lambda=decay, bt_weight=bt_w, min_value_pct=min_val)

        metrics['brier_label'] = interpret_brier(metrics['brier_score'])
        top_picks = picks_df.head(20).to_dict(orient='records') if not picks_df.empty else []
        return jsonify({'ok': True, 'metrics': metrics,
                        'calibration': calibration, 'equity': equity,
                        'top_picks': top_picks})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/boost/fit', methods=['POST'])
def boost_fit():
    global _boost, _boost_df
    from benter_boost import quick_fit_from_backtest_results
    from backtest import run_backtest
    import numpy as np
    body    = request.json
    league  = body.get('league', 'demo_la_liga')
    seasons = body.get('seasons', [2024])
    api_key = body.get('api_key', '').strip()
    decay   = float(body.get('decay', 2.0))
    bt_w    = float(body.get('bt_weight', 0.4))

    try:
        if league.startswith('demo_'):
            df = get_sample_data(league.replace('demo_', ''))
        elif league.startswith('fdcuk_'):
            df = fetch_fdcuk_multi(league.replace('fdcuk_', ''), seasons)
        else:
            if not api_key:
                return jsonify({'error': 'API key requerida.'}), 400
            client = FootballDataOrgClient(api_key)
            dfs = [client.get_matches(league, s) for s in seasons]
            df = pd.concat([d for d in dfs if not d.empty], ignore_index=True)

        np.random.seed(42)
        res, *_ = run_backtest(df, min_train_games=20, step=3,
                               decay_lambda=decay, bt_weight=bt_w)
        _boost = quick_fit_from_backtest_results(df, res)
        _boost_df = df

        return jsonify({
            'ok': True, 'n_train': _boost.n_train,
            'method': _boost.fit_stats.get('method'),
            'beta_base': _boost.fit_stats.get('beta_base'),
            'betas': _boost.fit_stats.get('betas', {}),
            'mean_delta': _boost.fit_stats.get('mean_boost_delta'),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/boost/predict', methods=['POST'])
def boost_predict():
    global _boost, _boost_df
    if not _model.is_fitted:
        return jsonify({'error': 'Entrena el ensemble primero.'}), 400
    body = request.json
    try:
        base_pred  = _model.predict(body['home'], body['away'])
        descanso   = float(body.get('descanso_diff', 0))
        lesiones   = float(body.get('lesiones', 0))
        motivacion = float(body.get('motivacion', 0))
        markets    = {k: body.get(k) for k in ['odds_home','odds_draw','odds_away']}
        min_val    = float(body.get('min_value', 10))

        if _boost is None or _boost_df is None:
            boosted = {**{k: base_pred[k] for k in
                          ['home_team','away_team','prob_home','prob_draw','prob_away']},
                       'delta_home':0., 'delta_draw':0., 'delta_away':0.,
                       'features':{}, 'betas':{}, 'n_train':0}
        else:
            boosted = _boost.predict_with_boost(
                base_pred, _boost_df,
                descanso_diff=descanso, lesiones=lesiones, motivacion=motivacion)

        picks = []
        if _boost and any(markets.values()):
            picks = _boost.predict_value_boosted(base_pred, boosted, markets, min_val)

        return jsonify({'base': base_pred, 'boosted': boosted, 'picks': picks})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    print(f"Betting Bot → http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)


# ── ODDS EN TIEMPO REAL ───────────────────────────────────────────────

@app.route('/api/upcoming', methods=['POST'])
def upcoming():
    """
    Devuelve los próximos partidos de una liga con cuotas.
    Si hay API key de The Odds API → datos reales.
    Si no → datos de demo simulados.
    También ejecuta la predicción del ensemble para cada partido.
    """
    from odds_client import (OddsAPIClient, get_sample_upcoming,
                              normalize_df_teams)
    body    = request.json
    league  = body.get('league', 'la_liga')
    api_key = body.get('odds_api_key', '').strip()
    min_val = float(body.get('min_value', 10))

    try:
        # Obtener cuotas
        if api_key:
            client = OddsAPIClient(api_key)
            df = client.get_upcoming_odds(league)
            usage = client.usage_info
            source = 'The Odds API (real)'
        else:
            df = get_sample_upcoming(league)
            usage = {'used': '—', 'remaining': '—'}
            source = 'demo'

        if df.empty:
            return jsonify({'matches': [], 'source': source, 'usage': usage})

        # Normalizar nombres al formato del modelo
        if _model.is_fitted:
            df = normalize_df_teams(df, _model.teams)

        # Predicción para cada partido
        matches = []
        for _, row in df.iterrows():
            match = {
                'match_id':   row.get('match_id', ''),
                'date':       row['date'],
                'home_team':  row['home_team'],
                'away_team':  row['away_team'],
                'odds_home':  row.get('odds_home_b365') or row.get('odds_home_best'),
                'odds_draw':  row.get('odds_draw_b365') or row.get('odds_draw_best'),
                'odds_away':  row.get('odds_away_b365') or row.get('odds_away_best'),
                'bookmakers': row.get('bookmakers_available', ''),
                'prediction': None,
                'picks':      [],
            }

            # Predicción ensemble si el modelo está entrenado y ambos equipos están en él
            if _model.is_fitted:
                ht, at = row['home_team'], row['away_team']
                if ht in _model.teams and at in _model.teams:
                    try:
                        pred = _model.predict(ht, at)
                        match['prediction'] = {
                            'prob_home':    pred['prob_home'],
                            'prob_draw':    pred['prob_draw'],
                            'prob_away':    pred['prob_away'],
                            'prob_btts':    pred['prob_btts'],
                            'prob_over25':  pred['prob_over25'],
                            'exp_home_goals': pred['exp_home_goals'],
                            'exp_away_goals': pred['exp_away_goals'],
                            'top_scores':   pred['top_scores'][:3],
                        }
                        # Detectar valor
                        markets = {
                            'odds_home': match['odds_home'],
                            'odds_draw': match['odds_draw'],
                            'odds_away': match['odds_away'],
                        }
                        if any(v for v in markets.values()):
                            picks = _model.predict_value(ht, at, markets, min_val)
                            match['picks'] = picks
                    except Exception:
                        pass

            matches.append(match)

        return jsonify({'matches': matches, 'source': source, 'usage': usage})

    except Exception as e:
        return jsonify({'error': str(e)}), 500
