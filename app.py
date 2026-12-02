
from flask import Flask, render_template, request
import pandas as pd
import joblib
import yaml
import os

app = Flask(__name__)

# Load configuration
with open("config/config.yml", "r") as f:
    config = yaml.safe_load(f)

# Load saved encoder
encoder_path = config["data_preprocessing"]["ohencoder_object"]
encoder = joblib.load(encoder_path)

# Load saved model
model_path = os.path.join(
    config["model_training"]["model_dir"],
    config["model_training"]["model_file"]
)

model = joblib.load(model_path)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            # Collect user input
            gender = request.form["gender"]
            race = request.form["race"]
            education = request.form["education"]
            lunch = request.form["lunch"]
            preparation = request.form["preparation"]

            # Create sample DataFrame
            sample_data = pd.DataFrame({
                "gender": [gender],
                "race/ethnicity": [race],
                "parental level of education": [education],
                "lunch": [lunch],
                "test preparation course": [preparation]
            })

            # Apply saved encoder
            encoded_data = encoder.transform(sample_data)

            encoded_df = pd.DataFrame(
                encoded_data,
                columns=encoder.get_feature_names_out(
                    sample_data.columns
                )
            )

            # Match model feature order
            encoded_df = encoded_df.reindex(
                columns=model.feature_names_in_,
                fill_value=0
            )

            # Predict
            result = model.predict(encoded_df)

            prediction = round(float(result[0]), 2)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
