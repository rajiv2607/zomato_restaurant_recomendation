import pandas as pd
import ast
from rapidfuzz import process, fuzz

# --- Data Loading ---
def load_data(path='zomato.csv'):
    df = pd.read_csv(path, encoding='latin-1')
    df = df[df["Country Code"] == 1]
    df.rename(
        columns={
            "Average Cost for two": "Average Cost",
            "Aggregate rating": "Rating"
        },
        inplace=True
    )
    city_list = sorted(df["City"].dropna().astype(str).str.strip().unique().tolist())
    valid_cuisines = extract_unique_cuisines(df["Cuisines"])
    return df, city_list, valid_cuisines

def extract_unique_cuisines(cuisine_column):
    cuisines = set()
    for value in cuisine_column.dropna():
        for c in value.split(","):
            cuisines.add(c.strip())
    return sorted(cuisines)

def normalize_city(user_city, valid_cities, threshold=60):
    if not isinstance(user_city, str) or not user_city.strip():
        return None
    user_city = user_city.strip().lower()
    choices = [c.lower() for c in valid_cities]
    match, score, idx = process.extractOne(user_city, choices, scorer=fuzz.WRatio)
    return valid_cities[idx] if score >= threshold else None

def normalize_cuisine(user_cuisine, valid_cuisines, threshold=70):
    if not isinstance(user_cuisine, str) or not user_cuisine.strip():
        return None
    match, score, _ = process.extractOne(user_cuisine, valid_cuisines, scorer=fuzz.WRatio)
    return match if score >= threshold else None

def extract_dictionary_from_string(text):
    try:
        if isinstance(text, str):
            text = text.strip()
            if text.startswith('\"') and text.endswith('\"'):
                text = text[1:-1]
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (dict, list)):
            return parsed
        return None
    except Exception:
        return None

def is_valid_preferences(prefs):
    required_keys = ['City', 'Cuisines', 'Rating', 'Cost']
    for key in required_keys:
        if prefs.get(key) is None:
            return False, key
    return True, None

def compare_restaurants_with_user(user_preferences, restaurant_df):
    if not user_preferences.get('City') or not user_preferences.get('Cuisines'):
        return []
    df = restaurant_df.copy()
    df['Average Cost'] = df['Average Cost'].astype(int)
    df['Rating'] = df['Rating'].astype(float)
    df = df[df['City'].str.lower() == user_preferences['City'].lower()]
    df = df[df['Average Cost'] <= int(user_preferences['Cost'])]
    df = df[df['Rating'] >= float(user_preferences['Rating'])]
    def cuisine_match(row_cuisines, user_cuisine):
        cuisines = [c.strip().lower() for c in row_cuisines.split(",")]
        return user_cuisine.lower() in cuisines
    df = df[df['Cuisines'].apply(lambda x: cuisine_match(x, user_preferences['Cuisines']))]
    if df.empty:
        return []
    df['Score'] = df['Rating'] - (df['Average Cost'] / user_preferences['Cost'])
    top_3 = (
        df.sort_values('Score', ascending=False)
          .head(3)
          [['Restaurant Name', 'City', 'Cuisines', 'Average Cost', 'Rating']]
    )
    return top_3.to_dict(orient='records')