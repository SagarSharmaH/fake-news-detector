from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    # Unidentifiable for very short/random text
    if len(news.split()) < 6:
        return render_template(
            'index.html',
            prediction="Unidentifiable ⚠️",
            color="#ffd166",
            news=news
        )

    # Transform text
    data = vectorizer.transform([news])

    # Predict
    prediction = model.predict(data)[0]

    # Label mapping
    if prediction == 1:
        result = "Real News ✅"
        color = "#00ff88"
    else:
        result = "Fake News ❌"
        color = "#ff4d4d"

    return render_template(
        'index.html',
        prediction=result,
        color=color,
        news=news
    )


# Run app
if __name__ == "__main__":
    app.run(debug=True)