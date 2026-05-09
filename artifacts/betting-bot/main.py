import os
from flask import Flask, render_template, request, jsonify
from bradley_terry import BradleyTerryModel
from data_client import FootballDataClient, get_sample_data

app = Flask(__name__, template_folder='templates')

_model = BradleyTerryModel()
_trained_league = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/bot/config')
def config():
    has_key = bool(os.environ.get('FOOTBALL_DATA_API_KEY', '').strip())
    return jsonify({'has_api_key': has_key})

@app.route('/bot/train', methods=['POST'])
def train():
    global _model, _trained_league
    body = request.json
    league = body.get('league', 'demo_la_liga')
    season = int(body.get('season', 2023))
    api_key = body.get('api_key', '').strip() or os.environ.get('FOOTBALL_DATA_API_KEY', '').strip()
    try:
        if league.startswith('demo_'):
            df = get_sample_data(league.replace('demo_', ''))
            league_label = league.replace('demo_', '').replace('_', ' ').title() + ' (demo)'
        else:
            if not api_key:
                return jsonify({'error': 'Introduce una API key o usa la opción demo.'}), 400
            client = FootballDataClient(api_key)
            df = client.get_matches(league, season)
            league_label = league.replace('_', ' ').title()
        if df.empty:
            return jsonify({'error': 'No se encontraron partidos.'}), 400
        _model = BradleyTerryModel()
        _model.fit(df)
        _trained_league = league_label
        return jsonify({'ok': True, 'league': league_label, 'games': len(df),
                        'teams': _model.teams, 'hfa': round(_model.hfa, 4)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/bot/predict', methods=['POST'])
def predict_route():
    if not _model.is_fitted:
        return jsonify({'error': 'Entrena el modelo primero.'}), 400
    body = request.json
    try:
        pred = _model.predict(body['home'], body['away'])
        picks = []
        oh = body.get('odds_home'); od = body.get('odds_draw'); oa = body.get('odds_away')
        mv = body.get('min_value', 10)
        if any([oh, od, oa]):
            picks = _model.predict_value(body['home'], body['away'], oh, od, oa, mv)
        return jsonify({'prediction': pred, 'picks': picks, 'min_value': mv})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/bot/rankings')
def rankings():
    if not _model.is_fitted:
        return jsonify({'error': 'Modelo no entrenado.'}), 400
    return jsonify(_model.get_rankings().to_dict(orient='records'))

@app.route('/bot/scan', methods=['POST'])
def scan():
    if not _model.is_fitted:
        return jsonify({'error': 'Entrena el modelo primero.'}), 400
    body = request.json
    all_picks = []
    for g in body.get('games', []):
        try:
            picks = _model.predict_value(g['home'], g['away'],
                g.get('odds_home'), g.get('odds_draw'), g.get('odds_away'),
                body.get('min_value', 10))
            all_picks.extend(picks)
        except Exception:
            continue
    return jsonify({'picks': all_picks})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Betting Bot → http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
