
"""
Movie Review Sentiment Analysis - Flask Application
====================================================

Pages:
    /                  -> Enter movie review
    /predict           -> Analyze review
    /download-report   -> Download prediction report

Model:
    Fine-tuned RoBERTa-base Transformer

Model Source:
    Hugging Face Hub

Repository:
    kudurupaka-sai/movie-sentiment-roberta

Classes:
    Negative
    Neutral
    Positive
"""

from io import BytesIO
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    send_file,
)

from sentiment_analyzer import (
    SentimentSystem,
    HUGGINGFACE_MODEL_ID,
)


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# MODEL
# ============================================================

MODEL = None


def get_model():
    """
    Load the sentiment model only once.

    The first prediction downloads/loads the model
    from Hugging Face Hub.

    Later predictions reuse the loaded model.
    """

    global MODEL

    if MODEL is None:

        MODEL = SentimentSystem(
            auto_load=True
        )

    return MODEL


# ============================================================
# ORDER PROBABILITIES
# ============================================================

def order_probabilities(probs):

    order = [
        "Positive",
        "Neutral",
        "Negative",
    ]

    return [
        (sentiment, probs[sentiment])
        for sentiment in order
        if sentiment in probs
    ]


# ============================================================
# CONFIDENCE LEVEL
# ============================================================

def get_confidence_strength(probabilities):

    if not probabilities:

        return "Not available"

    highest_probability = max(
        probability
        for _, probability in probabilities
    )

    percentage = (
        highest_probability * 100
    )

    if percentage >= 85:

        return "Extremely confident"

    elif percentage >= 70:

        return "Very confident"

    elif percentage >= 50:

        return "Moderately confident"

    else:

        return "Uncertain - mixed signals"


# ============================================================
# HOME PAGE
# ============================================================

@app.route(
    "/",
    methods=["GET"]
)
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# PREDICT
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    review_text = request.form.get(
        "review_text",
        ""
    ).strip()

    # --------------------------------------------------------
    # Empty review
    # --------------------------------------------------------

    if not review_text:

        return render_template(

            "index.html",

            error=(
                "Please enter a movie review "
                "before submitting."
            ),

            previous_text=review_text

        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    try:

        system = get_model()

    except Exception as error:

        return render_template(

            "index.html",

            error=(
                "Unable to load the sentiment model: "
                + str(error)
            ),

            previous_text=review_text

        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    try:

        result = system.predict(
            review_text
        )

    except Exception as error:

        return render_template(

            "index.html",

            error=(
                "Prediction failed: "
                + str(error)
            ),

            previous_text=review_text

        )

    # --------------------------------------------------------
    # Basic result information
    # --------------------------------------------------------

    label = result.get(
        "label",
        "Neutral"
    )

    word_count = len(
        review_text.split()
    )

    engine = result.get(
        "engine",
        "unknown"
    )

    model_source = result.get(
        "model_source",
        "huggingface"
    )

    # --------------------------------------------------------
    # Colors
    # --------------------------------------------------------

    color_map = {

        "Positive": {

            "text": "#059669",

            "bg": "#d1fae5",

            "border": "#6ee7b7",

            "bg_soft": (
                "linear-gradient("
                "135deg, "
                "#d1fae5 0%, "
                "#a7f3d0 100%)"
            ),
        },

        "Negative": {

            "text": "#dc2626",

            "bg": "#fee2e2",

            "border": "#fca5a5",

            "bg_soft": (
                "linear-gradient("
                "135deg, "
                "#fee2e2 0%, "
                "#fecaca 100%)"
            ),
        },

        "Neutral": {

            "text": "#4f46e5",

            "bg": "#e0e7ff",

            "border": "#c7d2fe",

            "bg_soft": (
                "linear-gradient("
                "135deg, "
                "#e0e7ff 0%, "
                "#dbeafe 100%)"
            ),
        },
    }

    colors = color_map.get(

        label,

        {
            "text": "#6b7280",
            "bg": "#f1f5f9",
            "border": "#cbd5e1",
            "bg_soft": "#f1f5f9",
        }

    )

    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    probabilities = None

    confidence_strength = (
        "Not available"
    )

    if "probabilities" in result:

        probabilities = (
            order_probabilities(
                result["probabilities"]
            )
        )

        confidence_strength = (
            get_confidence_strength(
                probabilities
            )
        )

    # --------------------------------------------------------
    # Render result page
    # --------------------------------------------------------

    return render_template(

        "result.html",

        review_text=review_text,

        label=label,

        word_count=word_count,

        engine=engine.upper(),

        model_source=model_source,

        model_id=HUGGINGFACE_MODEL_ID,

        colors=colors,

        probabilities=probabilities,

        confidence_strength=confidence_strength,

    )


# ============================================================
# DOWNLOAD REPORT
# ============================================================

@app.route(
    "/download-report",
    methods=["POST"]
)
def download_report():

    # --------------------------------------------------------
    # Get values from result page
    # --------------------------------------------------------

    review_text = request.form.get(
        "review_text",
        ""
    )

    label = request.form.get(
        "label",
        "Unknown"
    )

    engine = request.form.get(
        "engine",
        "Unknown"
    )

    model_source = request.form.get(
        "model_source",
        "Hugging Face"
    )

    word_count = request.form.get(
        "word_count",
        "0"
    )

    confidence_strength = request.form.get(
        "confidence_strength",
        "Not available"
    )

    positive = request.form.get(
        "positive",
        "0"
    )

    neutral = request.form.get(
        "neutral",
        "0"
    )

    negative = request.form.get(
        "negative",
        "0"
    )

    # --------------------------------------------------------
    # Convert probabilities to percentages
    # --------------------------------------------------------

    try:

        positive_pct = (
            float(positive) * 100
        )

        neutral_pct = (
            float(neutral) * 100
        )

        negative_pct = (
            float(negative) * 100
        )

    except (ValueError, TypeError):

        positive_pct = 0
        neutral_pct = 0
        negative_pct = 0

    # --------------------------------------------------------
    # Create report
    # --------------------------------------------------------

    report = f"""
============================================================
             MOVIE REVIEW SENTIMENT ANALYSIS
                     ANALYSIS REPORT
============================================================

Generated:
{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}


------------------------------------------------------------
YOUR MOVIE REVIEW
------------------------------------------------------------

{review_text}


------------------------------------------------------------
PREDICTION
------------------------------------------------------------

Predicted Sentiment : {label}
Confidence Level    : {confidence_strength}


------------------------------------------------------------
PREDICTION PROBABILITIES
------------------------------------------------------------

Positive : {positive_pct:.2f}%
Neutral  : {neutral_pct:.2f}%
Negative : {negative_pct:.2f}%


------------------------------------------------------------
REVIEW INFORMATION
------------------------------------------------------------

Word Count   : {word_count}
ML Engine    : {engine}
Model Source : {model_source}


------------------------------------------------------------
MODEL INFORMATION
------------------------------------------------------------

Algorithm:
RoBERTa-base

Model:
{HUGGINGFACE_MODEL_ID}

Model Repository:
https://huggingface.co/{HUGGINGFACE_MODEL_ID}

Architecture:
Fine-tuned RoBERTa-base for 3-class sentiment classification

NLP Features:
Contextual transformer representations

Sentiment Classes:
Positive / Neutral / Negative

Class Mapping:
0 = Negative
1 = Neutral
2 = Positive


------------------------------------------------------------
PROJECT DESCRIPTION
------------------------------------------------------------

This system analyzes movie review text using Natural
Language Processing and a fine-tuned RoBERTa transformer.

The review is tokenized using the RoBERTa tokenizer and
classified by the trained RoBERTa sentiment model.

The trained model is hosted on the Hugging Face Hub.

The system predicts one of three sentiment classes:

    Positive
    Neutral
    Negative


============================================================
        Movie Review Sentiment Analysis NLP System
============================================================
"""

    # --------------------------------------------------------
    # Create downloadable file
    # --------------------------------------------------------

    file_data = BytesIO()

    file_data.write(
        report.encode("utf-8")
    )

    file_data.seek(0)

    # --------------------------------------------------------
    # Send file
    # --------------------------------------------------------

    return send_file(

        file_data,

        as_attachment=True,

        download_name=(
            "movie_sentiment_report.txt"
        ),

        mimetype="text/plain"

    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("=" * 65)

    print(
        "MOVIE REVIEW SENTIMENT ANALYSIS"
    )

    print("=" * 65)

    print(
        "\nModel:"
    )

    print(
        "Fine-tuned RoBERTa-base"
    )

    print(
        "\nModel Source:"
    )

    print(
        "Hugging Face Hub"
    )

    print(
        "\nRepository:"
    )

    print(
        HUGGINGFACE_MODEL_ID
    )

    print(
        "\nSentiment classes:"
    )

    print(
        "Negative | Neutral | Positive"
    )

    print(
        "\nStarting Flask server..."
    )

    print(
        "Open: http://127.0.0.1:5000"
    )

    print("=" * 65)

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )

