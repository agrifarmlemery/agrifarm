import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import joblib
import os

try:
    import mysql.connector
    HAS_MYSQL = True
except ImportError:
    HAS_MYSQL = False

ai_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(ai_dir)

crop_names = {
    0: 'Rice', 1: 'Corn', 2: 'Banana', 3: 'Sweet Potato', 4: 'Cassava', 5: 'Cacao',
    6: 'Peanuts', 7: 'Sugarcane', 8: 'Coconut', 9: 'Mango', 10: 'Pineapple', 11: 'Coffee',
    12: 'Eggplant', 13: 'Tomato', 14: 'Mungbean', 15: 'Watermelon', 16: 'Onion', 17: 'Garlic',
    18: 'Cabbage', 19: 'Papaya', 20: 'Squash', 21: 'Ampalaya', 22: 'String Beans', 23: 'Okra',
    24: 'Taro', 25: 'Ginger', 26: 'Chili', 27: 'Calamansi'
}

base_yields = {
    0: 4.2, 1: 3.8, 2: 14.0, 3: 7.5, 4: 10.5, 5: 1.5,
    6: 2.2, 7: 58.0, 8: 5.5, 9: 7.8, 10: 28.0, 11: 1.6,
    12: 13.0, 13: 14.5, 14: 1.4, 15: 18.5, 16: 11.5, 17: 4.8,
    18: 15.5, 19: 23.0, 20: 14.2, 21: 9.8, 22: 6.8, 23: 7.8,
    24: 9.2, 25: 10.5, 26: 5.8, 27: 8.2
}


def read_env():
    env_path = os.path.join(project_root, '.env')
    config = {}
    if not os.path.exists(env_path):
        return config
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, val = line.partition('=')
            config[key.strip()] = val.strip().strip('"').strip("'")
    return config


def encode_soil(soil_str):
    soil_map = {'Clay': 0, 'Loam': 1, 'Sandy': 2, 'Silt': 3}
    for k, v in soil_map.items():
        if k.lower() in soil_str.lower():
            return v
    return 1


def encode_season(season_str):
    if not season_str:
        return 1
    s = season_str.strip().lower()
    if 'wet' in s:
        return 1
    return 0


def encode_crop(crop_str):
    crop_map = {
        'rice': 0, 'palay': 0, 'humay': 0,
        'corn': 1, 'mais': 1, 'maize': 1,
        'banana': 2, 'saging': 2,
        'sweet potato': 3, 'kamote': 3, 'potato': 3, 'patatas': 3,
        'cassava': 4, 'balanghoy': 4, 'kahoy': 4,
        'cacao': 5, 'cocoa': 5, 'kakaw': 5,
        'peanut': 6, 'peanuts': 6, 'mani': 6, 'groundnut': 6,
        'sugarcane': 7, 'tubo': 7,
        'coconut': 8, 'niyog': 8, 'buko': 8,
        'mango': 9, 'mangga': 9,
        'pineapple': 10, 'pinya': 10,
        'coffee': 11, 'kape': 11,
        'eggplant': 12, 'talong': 12,
        'tomato': 13, 'kamatis': 13,
        'mungbean': 14, 'mongo': 14, 'munggo': 14, 'balatong': 14,
        'watermelon': 15, 'pakwan': 15,
        'onion': 16, 'sibuyas': 16,
        'garlic': 17, 'bawang': 17,
        'cabbage': 18, 'repolyo': 18,
        'papaya': 19,
        'squash': 20, 'kalabasa': 20, 'pumpkin': 20,
        'ampalaya': 21, 'bitter gourd': 21, 'bittermelon': 21,
        'string beans': 22, 'sitaw': 22, 'beans': 22, 'habichuelas': 22,
        'okra': 23,
        'taro': 24, 'gabi': 24,
        'ginger': 25, 'luya': 25,
        'chili': 26, 'sili': 26, 'pepper': 26,
        'calamansi': 27, 'kalamansi': 27, 'citrus': 27
    }
    c = crop_str.strip().lower()
    for k, v in crop_map.items():
        if k in c:
            return v
    return -1


def fetch_real_data(env):
    if not HAS_MYSQL:
        print("mysql-connector-python not installed. Using synthetic data only.")
        return None, None

    try:
        conn = mysql.connector.connect(
            host=env.get('DB_HOST', '127.0.0.1'),
            port=int(env.get('DB_PORT', 3306)),
            database=env.get('DB_DATABASE', 'agrifarm_sys'),
            user=env.get('DB_USERNAME', 'root'),
            password=env.get('DB_PASSWORD', ''),
            connection_timeout=5
        )
        cursor = conn.cursor(dictionary=True)

        weather_avgs = {'wet': {'rainfall': None, 'temp': None, 'humidity': None},
                        'dry': {'rainfall': None, 'temp': None, 'humidity': None}}
        try:
            cursor.execute("""
                SELECT
                    CASE WHEN MONTH(fetched_at) BETWEEN 5 AND 10 THEN 'wet' ELSE 'dry' END AS season_type,
                    AVG(rainfall) AS rainfall, AVG(temp) AS temp, AVG(humidity) AS humidity
                FROM weather_caches
                GROUP BY season_type
            """)
            for row in cursor.fetchall():
                weather_avgs[row['season_type']] = {
                    'rainfall': row['rainfall'],
                    'temp': row['temp'],
                    'humidity': row['humidity']
                }
        except Exception:
            pass

        cursor.execute("""
            SELECT
                cr.crop_name,
                cr.season,
                cr.area_planted,
                cr.yield_amount,
                fe.soil_type
            FROM crop_records cr
            LEFT JOIN farm_entries fe ON fe.user_id = cr.user_id
            WHERE cr.status = 'Harvested'
              AND cr.yield_amount IS NOT NULL
              AND cr.yield_amount > 0
        """)
        raw_harvested = cursor.fetchall()
        harvested_rows = []
        for r in raw_harvested:
            s = 'wet' if 'wet' in (r['season'] or '').lower() else 'dry'
            r['rainfall'] = weather_avgs[s]['rainfall']
            r['temp'] = weather_avgs[s]['temp']
            r['humidity'] = weather_avgs[s]['humidity']
            harvested_rows.append(r)

        cursor.execute("""
            SELECT
                cr.crop_name,
                cr.season,
                cr.area_planted,
                fe.soil_type
            FROM crop_records cr
            LEFT JOIN farm_entries fe ON fe.user_id = cr.user_id
        """)
        raw_all = cursor.fetchall()
        all_rows = []
        for r in raw_all:
            s = 'wet' if 'wet' in (r['season'] or '').lower() else 'dry'
            r['rainfall'] = weather_avgs[s]['rainfall']
            r['temp'] = weather_avgs[s]['temp']
            r['humidity'] = weather_avgs[s]['humidity']
            all_rows.append(r)

        cursor.close()
        conn.close()

        return harvested_rows, all_rows

    except Exception as e:
        print(f"DB fetch error: {e}. Falling back to synthetic data.")
        return None, None


def build_synth_weather(season_int, wet_avg_rain=None, dry_avg_rain=None):
    if season_int == 1:
        temp = np.random.uniform(23.0, 31.0)
        hum = np.random.uniform(70.0, 95.0)
        rain = wet_avg_rain if wet_avg_rain else np.random.uniform(150.0, 450.0)
    else:
        temp = np.random.uniform(26.0, 35.0)
        hum = np.random.uniform(50.0, 75.0)
        rain = dry_avg_rain if dry_avg_rain else np.random.uniform(5.0, 80.0)
    return temp, hum, rain


def generate_synthetic_data(n, wet_avg_rain=None, dry_avg_rain=None):
    rows = []
    num_crops = len(crop_names)
    for _ in range(n):
        crop = np.random.randint(0, num_crops)
        season = np.random.choice([0, 1], p=[0.45, 0.55])

        if crop in [0, 7, 24]:
            soil = np.random.choice([0, 1, 3], p=[0.40, 0.45, 0.15])
        elif crop in [3, 4, 6, 10, 14, 15, 16, 17]:
            soil = np.random.choice([1, 2, 3], p=[0.40, 0.45, 0.15])
        else:
            soil = np.random.choice([0, 1, 2, 3], p=[0.15, 0.60, 0.15, 0.10])

        temp, hum, rain = build_synth_weather(season, wet_avg_rain, dry_avg_rain)
        area = np.random.uniform(0.2, 5.0)

        base_yield = base_yields.get(crop, 4.0)
        soil_mult = 1.0
        if soil == 1:
            soil_mult = 1.15
        elif soil == 0:
            soil_mult = 1.25 if crop in [0, 7, 24] else 0.85
        elif soil == 2:
            soil_mult = 1.30 if crop in [3, 4, 6, 10, 14, 15, 16, 17] else 0.75
        elif soil == 3:
            soil_mult = 1.05

        rf_mult = 1.0
        if crop in [0, 2, 7, 24]:
            rf_mult = 1.15 if rain > 200 else (0.80 if rain < 100 else 1.0)
        elif crop in [6, 13, 14, 15, 16, 17]:
            rf_mult = 0.75 if rain > 250 else (1.15 if rain < 120 else 1.0)
        else:
            rf_mult = 1.10 if (100 <= rain <= 260) else 0.90

        yld = base_yield * area * soil_mult * rf_mult * np.random.uniform(0.88, 1.12)
        rows.append({
            'crop': crop, 'soil': soil, 'season': season,
            'temp': temp, 'humidity': hum, 'rainfall': rain,
            'area': area, 'yield': round(yld, 4)
        })
    return rows


def main():
    np.random.seed(42)
    env = read_env()

    harvested_rows, all_rows = fetch_real_data(env)

    wet_avg_rain = None
    dry_avg_rain = None

    real_yield_records = []
    real_crop_records = []

    if harvested_rows:
        for r in harvested_rows:
            crop_id = encode_crop(r['crop_name'] or '')
            if crop_id == -1:
                continue
            soil_id = encode_soil(r['soil_type'] or 'Loam')
            season_id = encode_season(r['season'] or 'Wet')
            rainfall_val = float(r['rainfall'] or (35.0 if season_id == 1 else 10.0))
            temp_val = float(r['temp'] or (27.0 if season_id == 1 else 31.0))
            hum_val = float(r['humidity'] or (82.0 if season_id == 1 else 62.0))
            area_val = float(r['area_planted'] or 1.0)
            yield_val = float(r['yield_amount'] or 0.0)
            if yield_val <= 0:
                continue
            real_yield_records.append({
                'crop': crop_id, 'soil': soil_id, 'season': season_id,
                'temp': temp_val, 'humidity': hum_val, 'rainfall': rainfall_val,
                'area': area_val, 'yield': yield_val
            })

        wet_rains = [float(r['rainfall']) for r in harvested_rows if r['rainfall'] and encode_season(r['season']) == 1]
        dry_rains = [float(r['rainfall']) for r in harvested_rows if r['rainfall'] and encode_season(r['season']) == 0]
        wet_avg_rain = float(np.mean(wet_rains)) if wet_rains else None
        dry_avg_rain = float(np.mean(dry_rains)) if dry_rains else None

    if all_rows:
        for r in all_rows:
            crop_id = encode_crop(r['crop_name'] or '')
            if crop_id == -1:
                continue
            soil_id = encode_soil(r['soil_type'] or 'Loam')
            season_id = encode_season(r['season'] or 'Wet')
            rainfall_val = float(r['rainfall'] or (35.0 if season_id == 1 else 10.0))
            temp_val = float(r['temp'] or (27.0 if season_id == 1 else 31.0))
            hum_val = float(r['humidity'] or (82.0 if season_id == 1 else 62.0))
            area_val = float(r['area_planted'] or 1.0)
            real_crop_records.append({
                'crop': crop_id, 'soil': soil_id, 'season': season_id,
                'temp': temp_val, 'humidity': hum_val, 'rainfall': rainfall_val,
                'area': area_val
            })

    TARGET_SAMPLES = 5000
    synth_needed = max(TARGET_SAMPLES - len(real_yield_records), 3000)
    synth_rows = generate_synthetic_data(synth_needed, wet_avg_rain, dry_avg_rain)
    yield_rows = ((real_yield_records * 10) if real_yield_records else []) + synth_rows

    synth_crop_rows = generate_synthetic_data(max(TARGET_SAMPLES - len(real_crop_records), 3000), wet_avg_rain, dry_avg_rain)
    crop_rows = ((real_crop_records * 10) if real_crop_records else []) + synth_crop_rows

    df_crop = pd.DataFrame([{
        'soil_type': r['soil'], 'season': r['season'],
        'temperature': r['temp'], 'humidity': r['humidity'],
        'rainfall': r['rainfall'], 'crop': r['crop']
    } for r in crop_rows])

    X_c = df_crop[['soil_type', 'season', 'temperature', 'humidity', 'rainfall']]
    y_c = df_crop['crop']
    X_c_train, X_c_test, y_c_train, y_c_test = train_test_split(X_c, y_c, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42)
    clf.fit(X_c_train, y_c_train)
    joblib.dump(clf, os.path.join(ai_dir, 'crop_recommender.joblib'), compress=3)

    df_yield = pd.DataFrame([{
        'crop': r['crop'], 'soil_type': r['soil'],
        'area_planted': r['area'], 'rainfall': r['rainfall'],
        'yield_tons': r['yield']
    } for r in yield_rows])

    X_y = df_yield[['crop', 'soil_type', 'area_planted', 'rainfall']]
    y_y = df_yield['yield_tons']
    X_y_train, X_y_test, y_y_train, y_y_test = train_test_split(X_y, y_y, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, max_depth=18, random_state=42)
    reg.fit(X_y_train, y_y_train)
    joblib.dump(reg, os.path.join(ai_dir, 'yield_predictor.joblib'), compress=3)

    print(f"AI Models trained and saved successfully in: {ai_dir}")


if __name__ == '__main__':
    main()
