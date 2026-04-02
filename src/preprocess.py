from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def load_data():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    return df


def split_data(df, target_column="MedHouseVal", test_size=0.2, random_state=42):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df.shape)