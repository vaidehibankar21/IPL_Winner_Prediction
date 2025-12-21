import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import os

VISIT_FILE = "visit_count.txt"

if "visited" not in st.session_state:
    st.session_state.visited = True

    if not os.path.exists(VISIT_FILE):
        with open(VISIT_FILE, "w") as f:
            f.write("0")

    with open(VISIT_FILE, "r") as f:
        visit_count = int(f.read())

    visit_count += 1

    with open(VISIT_FILE, "w") as f:
        f.write(str(visit_count))
else:
    with open(VISIT_FILE, "r") as f:
        visit_count = int(f.read())
st.sidebar.metric("👀 Total Visits", visit_count)

# =========================
# Load model & encoder
# =========================
with open('best_ipl_model.pkl', 'rb') as f:
    best_model = pickle.load(f)

with open('winner_encoder.pkl', 'rb') as f:
    le_winner = pickle.load(f)

# =========================
# Load dataset
# =========================
df = pd.read_csv('Players_with_predictions.csv')

teams = df['batting_team'].unique().tolist()

# =========================
# Streamlit UI
# =========================
st.title("🏏 IPL Win Predictor")
st.write("Predict the winner of an IPL match based on the current match situation.")

# -------------------------
# User Inputs
# -------------------------
batting_team = st.selectbox("Select Batting Team", teams)
bowling_team = st.selectbox("Select Bowling Team", [t for t in teams if t != batting_team])
runs_scored = st.number_input("Runs Scored", 0, 300, 50)
overs = st.number_input("Overs Completed", 0.0, 20.0, 5.0, step=0.1)
wickets = st.number_input("Wickets Lost", 0, 10, 2)
target_runs = st.number_input("Target Runs", 0, 300, 100)

# Derived features
balls_remaining = 120 - (overs * 6)
remaining_runs = target_runs - runs_scored

# -------------------------
# Prepare input row
# -------------------------
example_row = df.iloc[[0]].copy()  # preserves column names & dtypes
example_row['batting_team_enc'] = int(df[df['batting_team'] == batting_team]['batting_team_enc'].iloc[0])
example_row['bowling_team_enc'] = int(df[df['bowling_team'] == bowling_team]['bowling_team_enc'].iloc[0])
example_row['runs_scored'] = runs_scored
example_row['overs'] = overs
example_row['wickets'] = wickets
example_row['target_runs'] = target_runs
example_row['remaining_runs'] = remaining_runs
example_row['balls_remaining'] = balls_remaining

features = ['bowling_team_enc', 'batting_team_enc', 'runs_scored', 'wickets',
            'overs', 'target_runs', 'remaining_runs', 'balls_remaining']
input_data = example_row[features]

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Winner"):
    pred_enc = best_model.predict(input_data)[0]
    pred_team = le_winner.inverse_transform([pred_enc])[0]

    st.success(f"🏆 Predicted Winner: {pred_team}")

    # Show probability for each team
    probs = best_model.predict_proba(input_data)[0]
    team_probs = pd.DataFrame({
        'Team': le_winner.inverse_transform(range(len(probs))),
        'Probability': probs
    }).sort_values(by='Probability', ascending=False)

    st.subheader("Winning Probabilities")
    st.bar_chart(team_probs.set_index('Team'))

# -------------------------
# Show past matches (optional)
# -------------------------
if st.checkbox("Show Past Matches and Predictions"):
    st.subheader("Actual vs Predicted Winners")
    st.dataframe(df[['batting_team','bowling_team','runs_scored','overs','wickets',
                     'target_runs','winner','predicted_winner']].head(20))
    st.divider()
st.subheader("⭐ Rate this App")

rating = st.slider("How would you rate this app?", 1, 5)

if st.button("Submit Rating"):
    rating_file = "ratings.csv"

    if os.path.exists(rating_file):
        ratings_df = pd.read_csv(rating_file)
    else:
        ratings_df = pd.DataFrame(columns=["rating"])

    ratings_df.loc[len(ratings_df)] = rating
    ratings_df.to_csv(rating_file, index=False)

    st.success("Thank you for your feedback!")
if os.path.exists("ratings.csv"):
    avg_rating = round(pd.read_csv("ratings.csv")["rating"].mean(), 2)
    st.sidebar.metric("⭐ Avg Rating", avg_rating)
