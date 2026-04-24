import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model and encoder
rf = joblib.load("model.pkl")
le = joblib.load("encoder.pkl")

# Title
st.title("💧 AI Water Purification Recommender")
st.caption("AI-driven system for optimizing nanomaterial-based water purification")

st.write("Select water conditions to get best filtration material")

# Inputs
initial_tds = st.slider("Initial TDS (ppm)", 100, 1500, 500)
budget = st.selectbox("Budget Level", ["low", "medium", "high"])

materials = ["Activated Carbon", "Silver Nanoparticles", "Graphene Oxide"]

# Cost & scalability mapping
def get_cost_scalability(mat):
    if mat == "Activated Carbon":
        return 2, 9
    elif mat == "Silver Nanoparticles":
        return 8, 5
    else:
        return 10, 4

# Recommendation logic
def recommend_material(initial_tds, budget):
    best_choice = None
    best_score = float('inf')

    for mat in materials:
        mat_encoded = le.transform([mat])[0]
        cost, scalability = get_cost_scalability(mat)

        if budget == "low" and cost > 3:
            continue
        if budget == "medium" and cost > 8:
            continue

        input_df = pd.DataFrame([{
            "Initial TDS": initial_tds,
            "Material_encoded": mat_encoded,
            "Cost Index": cost,
            "Scalability Score": scalability
        }])

        predicted = rf.predict(input_df)[0]

        if predicted < best_score:
            best_score = predicted
            best_choice = mat

    return best_choice, best_score

# Button action
if st.button("🔍 Recommend Best Material"):
    material, tds = recommend_material(initial_tds, budget)

    st.success(f"Recommended Material: {material}")
    st.write(f"Predicted Final TDS: {round(tds, 2)} ppm")

    # 🔥 Confidence Score
    confidence = 100 - (tds / initial_tds * 100)
    st.write(f"Model Confidence: {round(confidence, 2)}%")

    # 💡 Improved Explanation
    if material == "Activated Carbon":
        st.info("Selected due to cost-efficiency and scalability. Best suited for moderate contamination scenarios.")
    elif material == "Silver Nanoparticles":
        st.info("Selected for superior antibacterial performance and high purification efficiency.")
    else:
        st.info("Selected for advanced filtration with maximum contaminant removal capability.")

    # 📊 Visualization
    labels = ["Initial TDS", "Final TDS"]
    values = [initial_tds, tds]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_title("Water Purification Comparison")
    ax.set_ylabel("TDS (ppm)")

    st.pyplot(fig)

    # 📥 Download option
    result_df = pd.DataFrame({
        "Initial TDS": [initial_tds],
        "Predicted Final TDS": [tds],
        "Material": [material]
    })

    st.download_button(
        label="Download Results",
        data=result_df.to_csv(index=False),
        file_name="water_analysis.csv",
        mime="text/csv"
    )