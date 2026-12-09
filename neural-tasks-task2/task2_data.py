import numpy as np
import pandas as pd

FEATURE_NAMES = ['CulmenLength', 'CulmenDepth', 'FlipperLength', 'OriginLocation', 'BodyMass']
CLASS_NAMES = ['Adelie', 'Chinstrap', 'Gentoo']
_LOCATION_MAP = {'Biscoe': 0, 'Dream': 1, 'Torgersen': 2}


def read_split(csv_path):
    df = pd.read_csv(csv_path, na_values=['NA', 'na', 'N/A', ''])

    train_parts = []
    test_parts = []
    for species in CLASS_NAMES:
        rows = df[df['Species'] == species]
        train_parts.append(rows.iloc[:30])
        test_parts.append(rows.iloc[30:])

    return pd.concat(train_parts), pd.concat(test_parts)


def _encode_features(df):
    df = df[FEATURE_NAMES].copy()
    df['OriginLocation'] = df['OriginLocation'].map(_LOCATION_MAP)
    values = df.values.astype(float)
    if np.isinf(values).any():
        raise ValueError('Feature values cannot be infinite.')
    return values


def _fit_scaler(X_train):
    fill_values = np.nanmean(X_train, axis=0)
    location_index = FEATURE_NAMES.index('OriginLocation')
    locations = X_train[:, location_index]
    missing_locations = np.isnan(locations)
    locations = locations[~missing_locations]
    values, counts = np.unique(locations, return_counts=True)
    most_common = values[counts.argmax()]
    fill_values[location_index] = most_common

    missing = np.isnan(X_train)
    filled = np.where(missing, fill_values, X_train)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    return {'mean': mean, 'std': std, 'fill_values': fill_values}


def _normalize(X, scaler):
    missing = np.isnan(X)
    filled = np.where(missing, scaler['fill_values'], X)
    normalized = (filled - scaler['mean']) / scaler['std']
    return normalized


def load_and_prepare(csv_path):
    train_df, test_df = read_split(csv_path)
    X_train = _encode_features(train_df)
    X_test = _encode_features(test_df)

    label_map = {'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2}
    y_train = train_df['Species'].map(label_map).values.astype(int)
    y_test = test_df['Species'].map(label_map).values.astype(int)

    scaler = _fit_scaler(X_train)
    X_train = _normalize(X_train, scaler)
    X_test = _normalize(X_test, scaler)
    return X_train, X_test, y_train, y_test, scaler


def encode_single_sample(raw_values, scaler):
    df = pd.DataFrame([raw_values], columns=FEATURE_NAMES)
    values = _encode_features(df)
    normalized = _normalize(values, scaler)
    return normalized[0]
