from sklearn.model_selection import train_test_split


def split_data(df, target, train_ratio=0.8, random_state=42, stratify=True):
    if target not in df.columns:
        raise ValueError("Définissez d'abord la colonne cible.")
    if not 0.5 <= train_ratio < 1:
        raise ValueError("La part du train doit être entre 50 % et 99 %.")

    data = df.dropna(subset=[target])
    X = data.drop(columns=[target])
    y = data[target]

    try:
        return train_test_split(
            X, y,
            test_size=round(1 - train_ratio, 4),
            random_state=random_state,
            stratify=y if stratify else None,
        )
    except ValueError as e:
        if stratify:
            raise ValueError("Impossible de garder les proportions : une classe a moins de "
                             "2 lignes. Décochez « Garder les proportions des classes ».") from e
        raise
