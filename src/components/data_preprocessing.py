import yaml
import pandas as pd
import os
import joblib

from sklearn.preprocessing import OneHotEncoder

class Data_preprocess:
    def __init__(self, path="config/config.yml"):
        with open(path, "r") as f:
            self.config=yaml.safe_load(f)
    
    def initilize_preprocessing(self):
        data=self.config["data_preprocessing"]["extract_data"]
        df=pd.read_csv(data)
    

        numerical_columns = [
        "math score",
        "reading score",
        "writing score"
        ]
        categorical_columns = [
        col for col in df.columns
        if col not in numerical_columns
        ]
        encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
        )
        encoded_data = encoder.fit_transform(
        df[categorical_columns]
        )
        encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out(categorical_columns)
        )
        numerical_df = df[numerical_columns].reset_index(drop=True)
        preprocessed_df = pd.concat(
        [encoded_df, numerical_df],
        axis=1
        )
        joblib.dump(encoder, self.config["data_preprocessing"]["ohencoder_object"])
        preprocessed_df["avg_score"]= (preprocessed_df["math score"] + preprocessed_df["reading score"] + preprocessed_df["writing score"]) / 3
        preprocessed_df.drop(columns=["math score", "reading score", "writing score"], inplace=True)
        preprocessed_df.to_csv(self.config["data_preprocessing"]["processed_data"], index=False)
        









