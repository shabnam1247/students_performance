
import os
import zipfile
import subprocess
import pandas as pd
import yaml


class DataIngestion:

    def __init__(self, config_path="config/config.yml"):

        # Read YAML configuration
        with open(config_path, "r") as file:
            self.config = yaml.safe_load(file)

        self.ingestion_config = self.config["data_ingestion"]

    def download_data(self):

        dataset = self.ingestion_config["kaggle_dataset"]

        download_dir = self.ingestion_config["download_dir"]

        os.makedirs(download_dir, exist_ok=True)

        print("Downloading dataset from Kaggle...")

        # Download Kaggle dataset
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d", dataset,
                "-p", download_dir
            ],
            check=True
        )

        print("Dataset downloaded successfully!")

    def extract_data(self):

        download_dir = self.ingestion_config["download_dir"]

        zip_file = self.ingestion_config["zip_file"]

        extract_dir = self.ingestion_config["extract_dir"]

        zip_path = os.path.join(download_dir, zip_file)

        os.makedirs(extract_dir, exist_ok=True)

        print("Extracting dataset...")

        # Extract ZIP file
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        print("Dataset extracted successfully!")

    def load_data(self):

        extract_dir = self.ingestion_config["extract_dir"]

        dataset_file = self.ingestion_config["dataset_file"]

        file_path = os.path.join(extract_dir, dataset_file)

        # Load CSV
        df = pd.read_csv(file_path)

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nDataset Shape:", df.shape)

        print("\nDataset Columns:")
        print(df.columns.tolist())

        return df

    def initiate_data_ingestion(self):

        self.download_data()

        self.extract_data()

        df = self.load_data()

        print("\nData Ingestion Completed!")

        return df


