import os
import yaml
import pickle
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class Model_training:

    def __init__(self, path="config/config.yml"):

        with open(path, "r") as f:
            self.config = yaml.safe_load(f)

        self.train_config = self.config["model_training"]

    def initialize_model_training(self):

    
        train_data = self.train_config["train_data"]

        df = pd.read_csv(train_data)

        print("Dataset loaded successfully")
        print(df.head())

        
        X = df.drop("avg_score", axis=1)
        y = df["avg_score"]

        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        
        model = LinearRegression()

        
        model.fit(X, y)

        print("Model training completed")

        
        model_dir = self.train_config["model_dir"]
        os.makedirs(model_dir, exist_ok=True)

        
        model_file = os.path.join(
            model_dir,
            self.train_config["model_file"]
        )

        with open(model_file, "wb") as f:
            pickle.dump(model, f)

        print("Model saved successfully:", model_file)


