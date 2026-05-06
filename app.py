import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import customtkinter as ctk
import matplotlib.pyplot as plt
import joblib

# ---------------- LOAD DATA ---------------- #
data = pd.read_csv("movie_data.csv")

le = LabelEncoder()
data['genre'] = le.fit_transform(data['genre'])

X = data[['budget', 'genre', 'cast_popularity', 'release_month']]
y = data['revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ---------------- MODEL ---------------- #
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

# Save model
joblib.dump(model, "model.pkl")

# ---------------- GUI ---------------- #
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("🎬 Movie Revenue Predictor")
app.geometry("520x700")

history = []

# ---------------- FUNCTIONS ---------------- #

def give_insight(pred):
    if pred > 500:
        return "🔥 Blockbuster Potential!"
    elif pred > 200:
        return "👍 Hit Movie Expected"
    else:
        return "⚠️ Average Performance"

def predict():
    try:
        budget = float(budget_entry.get())
        genre = genre_dropdown.get()
        cast = float(cast_entry.get())
        month = int(month_entry.get())

        genre_encoded = le.transform([genre])[0]

        # ✅ FIX: Use DataFrame instead of list
        input_data = pd.DataFrame([[budget, genre_encoded, cast, month]],
                                 columns=['budget', 'genre', 'cast_popularity', 'release_month'])

        pred = model.predict(input_data)

        insight = give_insight(pred[0])
        result_label.configure(text=f"💰 ${pred[0]:.2f}M\n{insight}")

    except:
        result_label.configure(text="⚠️ Enter valid inputs!")

def update_history():
    text = "Last Predictions:\n"
    for row in history[-5:]:
        text += f"{row}\n"
    history_label.configure(text=text)

def show_graph():
    plt.figure()
    plt.scatter(data['budget'], data['revenue'])
    plt.xlabel("Budget")
    plt.ylabel("Revenue")
    plt.title("Budget vs Revenue")
    plt.show()

def show_importance():
    importance = model.feature_importances_
    features = ['budget', 'genre', 'cast', 'month']

    plt.figure()
    plt.bar(features, importance)
    plt.title("Feature Importance")
    plt.show()

def export_csv():
    df = pd.DataFrame(history, columns=["Budget", "Genre", "Cast", "Month", "Revenue"])
    df.to_csv("prediction_history.csv", index=False)
    result_label.configure(text="✅ Exported to CSV")

def toggle_theme():
    if ctk.get_appearance_mode() == "Dark":
        ctk.set_appearance_mode("light")
    else:
        ctk.set_appearance_mode("dark")

def reset():
    budget_entry.delete(0, 'end')
    cast_entry.delete(0, 'end')
    month_entry.delete(0, 'end')
    result_label.configure(text="")

# ---------------- UI ---------------- #

title = ctk.CTkLabel(app, text="🎬 Movie Revenue Predictor", font=("Arial", 22, "bold"))
title.pack(pady=15)

budget_entry = ctk.CTkEntry(app, placeholder_text="Budget (in millions)")
budget_entry.pack(pady=10)

genre_dropdown = ctk.CTkOptionMenu(app, values=list(le.classes_))
genre_dropdown.pack(pady=10)

cast_entry = ctk.CTkEntry(app, placeholder_text="Cast Popularity (0-100)")
cast_entry.pack(pady=10)

month_entry = ctk.CTkEntry(app, placeholder_text="Release Month (1-12)")
month_entry.pack(pady=10)

predict_btn = ctk.CTkButton(app, text="Predict Revenue", command=predict)
predict_btn.pack(pady=10)

graph_btn = ctk.CTkButton(app, text="Show Graph", command=show_graph)
graph_btn.pack(pady=5)

importance_btn = ctk.CTkButton(app, text="Feature Importance", command=show_importance)
importance_btn.pack(pady=5)

export_btn = ctk.CTkButton(app, text="Export CSV", command=export_csv)
export_btn.pack(pady=5)

theme_btn = ctk.CTkButton(app, text="Toggle Theme", command=toggle_theme)
theme_btn.pack(pady=5)

reset_btn = ctk.CTkButton(app, text="Reset", fg_color="red", command=reset)
reset_btn.pack(pady=10)

result_label = ctk.CTkLabel(app, text="", font=("Arial", 16))
result_label.pack(pady=10)

accuracy_label = ctk.CTkLabel(app, text=f"Model Accuracy (R²): {accuracy:.2f}")
accuracy_label.pack(pady=5)

history_label = ctk.CTkLabel(app, text="")
history_label.pack(pady=10)

footer = ctk.CTkLabel(app, text="AI & Data Analytics Mini Project", font=("Arial", 10))
footer.pack(side="bottom", pady=10)

app.mainloop()