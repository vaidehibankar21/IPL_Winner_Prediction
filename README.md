IPL Match & Player Prediction

This repository contains a machine learning project for predicting IPL match winners and player performance using historical IPL data. The project is built with Python, Streamlit, and popular data science libraries.

🔹 Repository Contents

app.py – Streamlit web app for making predictions.

best_ipl_model.pkl – Trained machine learning model for match winner prediction.

winner_encoder.pkl – Label encoder used for encoding team names.

Players.xlsx / Players_with_prediction... – Player data for performance analysis.

requirements.txt – Python dependencies for running the project.

Procfile / setup.sh – Deployment files for hosting (Heroku or other platforms).

Other resources – Visualization and dataset files.

🔹 Technologies Used

Python

Pandas & NumPy – Data processing

Matplotlib & Seaborn – Data visualization

Scikit-learn – Machine learning models

Streamlit – Interactive web app

🔹 How to Run

Clone the repository:

git clone <repo-url>


Install dependencies:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py


Note: The app is currently not deployed online; run it locally to make predictions.
