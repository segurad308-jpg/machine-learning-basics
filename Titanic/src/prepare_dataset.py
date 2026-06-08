import pandas as pd

train = pd.read_csv("data/raw/titanic/train.csv")
test = pd.read_csv("data/raw/titanic/test.csv")

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]

train = train[FEATURES + ["Survived"]]
test = test[FEATURES]

train["Sex"] = (train["Sex"] == "male").astype(int)
test["Sex"] = (test["Sex"] == "male").astype(int)

train["Age"] = train["Age"].fillna(train["Age"].median())
test["Age"] = test["Age"].fillna(test["Age"].median())

train["Fare"] = train["Fare"].fillna(train["Fare"].median())
test["Fare"] = test["Fare"].fillna(test["Fare"].median())

train.to_csv("data/processed/train_processed.csv", index=None)
test.to_csv("data/processed/test_processed.csv", index=None)

