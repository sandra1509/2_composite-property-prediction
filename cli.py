import argparse
import joblib
import pandas as pd

META = joblib.load('models/app_meta.pkl')
FEATURES = META['features']
MODEL_E = joblib.load(META['model_e'])
MODEL_S = joblib.load(META['model_s'])
RANGES = joblib.load(META['ranges'])


def safe_name(f):
    return (f.replace(' ', '_')
             .replace(',', '')
             .replace('%', 'pct')
             .replace('.', '')
             .replace('(', '')
             .replace(')', '')
             .replace('/', '_'))


parser = argparse.ArgumentParser(
    description='Прогноз свойств композита: модуль упругости и прочность')

for f in FEATURES:
    lo, hi = RANGES[f]
    help_text = f'{f} диапазон {lo:.3f}..{hi:.3f}'.replace('%', '%%')
    parser.add_argument(
        '--' + safe_name(f), type=float, required=True,
        help=help_text)

args = parser.parse_args()

values = [getattr(args, safe_name(f)) for f in FEATURES]
X = pd.DataFrame([values], columns=FEATURES)

out = [f for f, v in zip(FEATURES, values)
       if not RANGES[f][0] <= v <= RANGES[f][1]]
if out:
    print('ВНИМАНИЕ: значения вне диапазона обучающих данных:')
    for f in out:
        print(f'  - {f}: {RANGES[f][0]:.3f}..{RANGES[f][1]:.3f}')

e = MODEL_E.predict(X)[0]
s = MODEL_S.predict(X)[0]

print(f'Модуль упругости при растяжении: {e:.3f} ГПа')
print(f'Прочность при растяжении: {s:.3f} МПа')
