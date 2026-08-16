"""
Movie Review Sentiment Analysis
================================

Main NLP Model:
    RoBERTa-base fine-tuned for 3-class sentiment classification

Classes:
    0 = Negative
    1 = Neutral
    2 = Positive

Trained model:
    final_roberta_sentiment_model/

This file is used for:
    1. Loading the trained RoBERTa model
    2. Predicting sentiment
    3. Batch prediction
    4. Model evaluation
    5. Interactive prediction
"""

# ============================================================
# IMPORTS
# ============================================================

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# TRANSFORMERS / PYTORCH
# ============================================================

try:

    import torch

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    TRANSFORMERS_AVAILABLE = True

except ImportError:

    TRANSFORMERS_AVAILABLE = False


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = (
    BASE_DIR / "final_roberta_sentiment_model"
)

DEFAULT_TEST_PATH = (
    BASE_DIR / "test_all.csv"
)


# ============================================================
# LABEL INFORMATION
# ============================================================

CLASS_ORDER = [
    "Negative",
    "Neutral",
    "Positive",
]

LABEL_TO_ID = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}

ID_TO_LABEL = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}


# ============================================================
# LABEL NORMALIZATION
# ============================================================

LABEL_MAP = {

    "0": "Negative",
    "1": "Neutral",
    "2": "Positive",

    "negative": "Negative",
    "neg": "Negative",

    "neutral": "Neutral",
    "neu": "Neutral",

    "positive": "Positive",
    "pos": "Positive",
}


def normalize_label(value):

    value = str(value).strip().lower()

    if value in LABEL_MAP:

        return LABEL_MAP[value]

    raise ValueError(
        f"""
Unknown sentiment label: {value}

Expected:

0 = Negative
1 = Neutral
2 = Positive

or:

Negative
Neutral
Positive
"""
    )


# ============================================================
# LEXICON
# ============================================================

POSITIVE_WORDS = {

    "good",
    "great",
    "excellent",
    "amazing",
    "wonderful",
    "fantastic",
    "brilliant",
    "superb",
    "outstanding",

    "delightful",
    "engaging",
    "gripping",
    "moving",
    "touching",
    "hilarious",
    "funny",
    "enjoyable",

    "beautiful",
    "stunning",
    "breathtaking",
    "impressive",
    "masterpiece",

    "love",
    "loved",
    "best",
    "perfect",

    "powerful",
    "charming",
    "heartwarming",
    "inspiring",

    "thrilling",
    "captivating",
    "fascinating",

    "solid",
    "strong",
    "satisfying",
    "fun",
    "witty",
    "clever",

    "genuine",
    "memorable",
    "polished",
    "compelling",

    "recommend",
    "recommended",
    "triumph",
    "flawless",

    "refreshing",
    "entertaining",
}


NEGATIVE_WORDS = {

    "bad",
    "terrible",
    "awful",
    "horrible",
    "poor",

    "boring",
    "dull",
    "weak",
    "worst",
    "waste",

    "disappointing",
    "disappointment",
    "bland",
    "flat",

    "cringe",
    "predictable",
    "confusing",
    "messy",

    "shallow",
    "lazy",
    "forced",
    "annoying",
    "cheap",

    "wooden",
    "hollow",
    "painful",
    "mediocre",

    "unoriginal",
    "forgettable",
    "hate",
    "hated",

    "fail",
    "failed",
    "ruined",
    "disjointed",
    "clunky",

    "overrated",
    "pretentious",
    "tedious",
    "uninspired",

    "sloppy",
    "stale",
    "dreadful",
    "atrocious",
}


NEGATIONS = {

    "not",
    "no",
    "never",
    "cannot",
    "cant",

    "isn't",
    "wasn't",
    "aren't",
    "weren't",

    "don't",
    "doesn't",
    "didn't",

    "won't",
    "couldn't",
    "shouldn't",
    "wouldn't",
}


INTENSIFIERS = {

    "very": 1.5,
    "extremely": 1.8,
    "incredibly": 1.7,
    "really": 1.3,
    "so": 1.3,
    "absolutely": 1.8,
    "utterly": 1.7,
    "totally": 1.5,

}


class LexiconSentimentAnalyzer:

    """
    Small rule-based sentiment analyzer.

    IMPORTANT:
        This is NOT used for the main RoBERTa prediction.

    It is only used to calculate a simple lexicon score
    that can be displayed in the application.
    """

    def score(self, text):

        text = str(text).lower()

        words = re.findall(
            r"\b[\w']+\b",
            text
        )

        if not words:
            return 0.0

        score = 0.0

        for index, word in enumerate(words):

            multiplier = 1.0

            # Look at previous two words
            previous_words = words[
                max(0, index - 2):index
            ]

            for previous in previous_words:

                if previous in INTENSIFIERS:

                    multiplier *= (
                        INTENSIFIERS[previous]
                    )

            if word in POSITIVE_WORDS:

                word_score = (
                    1.0 * multiplier
                )

            elif word in NEGATIVE_WORDS:

                word_score = (
                    -1.0 * multiplier
                )

            else:

                continue

            # Check negation
            negated = any(
                previous in NEGATIONS
                for previous in previous_words
            )

            if negated:

                word_score *= -1

            score += word_score

        # Normalize approximately to -1 ... +1
        normalized = (
            score / max(len(words), 1)
        )

        return round(
            float(normalized),
            4
        )

    def predict(self, text):

        value = self.score(text)

        if value > 0.15:

            label = "Positive"

        elif value < -0.15:

            label = "Negative"

        else:

            label = "Neutral"

        return {

            "label": label,

            "probabilities": {
                "Negative": 0.0,
                "Neutral": 0.0,
                "Positive": 0.0,
            },

            "engine": "lexicon",

            "lexicon_score": value,
        }


# ============================================================
# ROBERTA SENTIMENT ANALYZER
# ============================================================

class MLSentimentAnalyzer:

    """
    Main machine-learning sentiment analyzer.

    Uses:
        RoBERTa-base

    Fine-tuned for:
        Negative / Neutral / Positive

    Model folder:
        final_roberta_sentiment_model/
    """

    MODEL_NAME = "roberta-base"

    DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH

    MAX_LENGTH = 256

    LABEL_TO_ID = {
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2,
    }

    ID_TO_LABEL = {
        0: "Negative",
        1: "Neutral",
        2: "Positive",
    }

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        model_path=None,
    ):

        self.model_path = (
            Path(model_path)
            if model_path
            else self.DEFAULT_MODEL_PATH
        )

        self.tokenizer = None

        self.model = None

        self.is_trained = False

        self.device = None


    # ========================================================
    # REQUIRE TRANSFORMERS
    # ========================================================

    def _require_transformers(self):

        if not TRANSFORMERS_AVAILABLE:

            raise RuntimeError(
                """
Transformers/PyTorch are not installed.

Activate your virtual environment and run:

pip install torch transformers
"""
            )


    # ========================================================
    # LOAD SAVED ROBERTA MODEL
    # ========================================================

    def load(self, path=None):

        self._require_transformers()

        path = Path(
            path
            if path
            else self.model_path
        )

        # Convert relative path to absolute
        if not path.is_absolute():

            path = BASE_DIR / path

        # ----------------------------------------------------
        # Check model folder
        # ----------------------------------------------------

        if not path.is_dir():

            raise FileNotFoundError(
                f"""
RoBERTa model folder not found:

{path}

Expected folder:

final_roberta_sentiment_model

Make sure it contains files such as:

config.json
model.safetensors
tokenizer_config.json
tokenizer.json
"""
            )

        print("=" * 65)

        print(
            "LOADING ROBERTA SENTIMENT MODEL"
        )

        print("=" * 65)

        print(
            f"\nModel path:\n{path}"
        )

        # ----------------------------------------------------
        # Load tokenizer
        # ----------------------------------------------------

        print(
            "\nLoading tokenizer..."
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                str(path),
                local_files_only=True
            )
        )

        # ----------------------------------------------------
        # Load model
        # ----------------------------------------------------

        print(
            "Loading RoBERTa model..."
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                str(path),
                local_files_only=True
            )
        )

        # ----------------------------------------------------
        # Select device
        # ----------------------------------------------------

        self.device = torch.device(

            "cuda"
            if torch.cuda.is_available()
            else "cpu"

        )

        self.model.to(
            self.device
        )

        # ----------------------------------------------------
        # Evaluation mode
        # ----------------------------------------------------

        self.model.eval()

        self.is_trained = True

        print(
            f"\nDevice: {self.device}"
        )

        print(
            "RoBERTa model loaded successfully."
        )

        print(
            f"Classes: {CLASS_ORDER}"
        )


    # ========================================================
    # PREDICT ONE REVIEW
    # ========================================================

    def predict(self, text):

        # ----------------------------------------------------
        # Model must be loaded
        # ----------------------------------------------------

        if not self.is_trained:

            self.load()

        text = str(text).strip()

        # ----------------------------------------------------
        # Empty input
        # ----------------------------------------------------

        if not text:

            return {

                "label": "Neutral",

                "probabilities": {

                    "Negative": 0.0,

                    "Neutral": 1.0,

                    "Positive": 0.0,

                },

                "engine": "roberta",

            }

        # ----------------------------------------------------
        # Tokenize
        # ----------------------------------------------------

        inputs = self.tokenizer(

            text,

            truncation=True,

            max_length=self.MAX_LENGTH,

            padding=True,

            return_tensors="pt",

        )

        # ----------------------------------------------------
        # Move tensors to device
        # ----------------------------------------------------

        inputs = {

            key: value.to(
                self.device
            )

            for key, value in inputs.items()

        }

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        with torch.no_grad():

            outputs = self.model(
                **inputs
            )

            probabilities = torch.softmax(

                outputs.logits,

                dim=1,

            )[0]

        # ----------------------------------------------------
        # Convert probabilities to NumPy
        # ----------------------------------------------------

        probabilities = (

            probabilities
            .cpu()
            .numpy()

        )

        # ----------------------------------------------------
        # Find highest probability class
        # ----------------------------------------------------

        predicted_id = int(

            np.argmax(
                probabilities
            )

        )

        # ----------------------------------------------------
        # Probability dictionary
        # ----------------------------------------------------

        probability_dict = {

            self.ID_TO_LABEL[index]:

            round(

                float(
                    probabilities[index]
                ),

                6,

            )

            for index in range(3)

        }

        # ----------------------------------------------------
        # Final result
        # ----------------------------------------------------

        return {

            "label":
                self.ID_TO_LABEL[
                    predicted_id
                ],

            "probabilities":
                probability_dict,

            "engine":
                "roberta",

        }


    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_batch(
        self,
        texts,
        batch_size=16,
    ):

        if not self.is_trained:

            self.load()

        texts = [

            str(text)
            for text in texts

        ]

        all_predictions = []

        total = len(texts)

        for start in range(
            0,
            total,
            batch_size,
        ):

            batch = texts[
                start:
                start + batch_size
            ]

            # ------------------------------------------------
            # Tokenize
            # ------------------------------------------------

            inputs = self.tokenizer(

                batch,

                padding=True,

                truncation=True,

                max_length=self.MAX_LENGTH,

                return_tensors="pt",

            )

            # ------------------------------------------------
            # Move tensors
            # ------------------------------------------------

            inputs = {

                key: value.to(
                    self.device
                )

                for key, value
                in inputs.items()

            }

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            with torch.no_grad():

                outputs = self.model(
                    **inputs
                )

                probabilities = torch.softmax(

                    outputs.logits,

                    dim=1,

                )

                predictions = torch.argmax(

                    probabilities,

                    dim=1,

                )

            predictions = (

                predictions
                .cpu()
                .numpy()
                .tolist()

            )

            for prediction in predictions:

                all_predictions.append(

                    self.ID_TO_LABEL[
                        int(prediction)
                    ]

                )

        return all_predictions


    # ========================================================
    # BATCH NUMERIC PREDICTION
    # ========================================================

    def predict_batch_ids(
        self,
        texts,
        batch_size=16,
    ):

        if not self.is_trained:

            self.load()

        texts = [

            str(text)
            for text in texts

        ]

        all_predictions = []

        total = len(texts)

        for start in range(
            0,
            total,
            batch_size,
        ):

            batch = texts[
                start:
                start + batch_size
            ]

            # ------------------------------------------------
            # Tokenization
            # ------------------------------------------------

            inputs = self.tokenizer(

                batch,

                padding=True,

                truncation=True,

                max_length=self.MAX_LENGTH,

                return_tensors="pt",

            )

            # ------------------------------------------------
            # Move tensors
            # ------------------------------------------------

            inputs = {

                key: value.to(
                    self.device
                )

                for key, value
                in inputs.items()

            }

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            with torch.no_grad():

                outputs = self.model(
                    **inputs
                )

                predictions = torch.argmax(

                    outputs.logits,

                    dim=1,

                )

            all_predictions.extend(

                predictions
                .cpu()
                .numpy()
                .tolist()

            )

        return all_predictions


    # ========================================================
    # EVALUATE MODEL
    # ========================================================

    def evaluate(
        self,
        test_path,
        batch_size=16,
    ):

        self._require_transformers()

        if not self.is_trained:

            self.load()

        print(
            "\n"
            + "=" * 65
        )

        print(
            "ROBERTA MODEL EVALUATION"
        )

        print(
            "=" * 65
        )

        # ----------------------------------------------------
        # Test path
        # ----------------------------------------------------

        test_path = Path(
            test_path
        )

        if not test_path.is_absolute():

            test_path = (
                BASE_DIR / test_path
            )

        if not test_path.exists():

            raise FileNotFoundError(
                f"""
Test dataset not found:

{test_path}
"""
            )

        print(
            f"\nLoading test dataset:\n{test_path}"
        )

        # ----------------------------------------------------
        # Load CSV
        # ----------------------------------------------------

        df = pd.read_csv(
            test_path
        )

        print(
            "\nDataset columns:"
        )

        print(
            df.columns.tolist()
        )

        # ----------------------------------------------------
        # Find review column
        # ----------------------------------------------------

        text_column = None

        possible_text_columns = [

            "review",
            "text",
            "sentence",
            "content",

        ]

        for column in possible_text_columns:

            if column in df.columns:

                text_column = column

                break

        if text_column is None:

            raise ValueError(
                """
Could not find review/text column.

Your test CSV must contain one of:

review
text
sentence
content
"""
            )

        # ----------------------------------------------------
        # Find label column
        # ----------------------------------------------------

        label_column = None

        possible_label_columns = [

            "label",
            "sentiment",
            "target",
            "class",

        ]

        for column in possible_label_columns:

            if column in df.columns:

                label_column = column

                break

        if label_column is None:

            raise ValueError(
                """
Could not find sentiment label column.

Your test CSV must contain one of:

label
sentiment
target
class
"""
            )

        # ----------------------------------------------------
        # Remove missing values
        # ----------------------------------------------------

        df = df[
            [text_column, label_column]
        ].dropna().copy()

        df[text_column] = (
            df[text_column]
            .astype(str)
        )

        # ----------------------------------------------------
        # Normalize labels
        # ----------------------------------------------------

        df["normalized_label"] = (

            df[label_column]
            .apply(normalize_label)

        )

        # ----------------------------------------------------
        # Number of samples
        # ----------------------------------------------------

        print(
            f"\nTest samples: {len(df):,}"
        )

        # ----------------------------------------------------
        # True labels
        # ----------------------------------------------------

        y_true = [

            self.LABEL_TO_ID[
                label
            ]

            for label
            in df["normalized_label"]

        ]

        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        print(
            "\nRunning predictions..."
        )

        y_pred = (

            self.predict_batch_ids(

                df[text_column].tolist(),

                batch_size=batch_size,

            )

        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(

            y_true,

            y_pred,

        )

        precision = precision_score(

            y_true,

            y_pred,

            average="weighted",

            zero_division=0,

        )

        recall = recall_score(

            y_true,

            y_pred,

            average="weighted",

            zero_division=0,

        )

        f1 = f1_score(

            y_true,

            y_pred,

            average="weighted",

            zero_division=0,

        )

        # ----------------------------------------------------
        # Classification report
        # ----------------------------------------------------

        report = classification_report(

            y_true,

            y_pred,

            labels=[
                0,
                1,
                2,
            ],

            target_names=CLASS_ORDER,

            digits=4,

            zero_division=0,

        )

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        matrix = confusion_matrix(

            y_true,

            y_pred,

            labels=[
                0,
                1,
                2,
            ],

        )

        # ----------------------------------------------------
        # Display results
        # ----------------------------------------------------

        print(
            "\n"
            + "=" * 65
        )

        print(
            "FINAL RESULTS"
        )

        print(
            "=" * 65
        )

        print(
            f"\nAccuracy  : "
            f"{accuracy * 100:.2f}%"
        )

        print(
            f"Precision : "
            f"{precision * 100:.2f}%"
        )

        print(
            f"Recall    : "
            f"{recall * 100:.2f}%"
        )

        print(
            f"F1 Score  : "
            f"{f1 * 100:.2f}%"
        )

        print(
            "\nClassification Report:"
        )

        print(
            report
        )

        print(
            "Confusion Matrix:"
        )

        print(
            matrix
        )

        # ----------------------------------------------------
        # Return results
        # ----------------------------------------------------

        return {

            "accuracy":
                float(accuracy),

            "precision":
                float(precision),

            "recall":
                float(recall),

            "f1":
                float(f1),

            "classification_report":
                report,

            "confusion_matrix":
                matrix.tolist(),

            "n_test":
                len(df),

        }


    # ========================================================
    # SAVE MODEL
    # ========================================================

    def save(self, path):

        self._require_transformers()

        if self.model is None:

            raise RuntimeError(
                "No RoBERTa model is loaded."
            )

        path = Path(path)

        if not path.is_absolute():

            path = BASE_DIR / path

        path.mkdir(

            parents=True,

            exist_ok=True,

        )

        # Save model
        self.model.save_pretrained(
            path
        )

        # Save tokenizer
        self.tokenizer.save_pretrained(
            path
        )

        # Save configuration
        with open(

            path /
            "sentiment_model_config.json",

            "w",

            encoding="utf-8",

        ) as file:

            json.dump(

                {

                    "model_type":
                        "roberta-base",

                    "max_length":
                        self.MAX_LENGTH,

                    "class_order":
                        CLASS_ORDER,

                },

                file,

                indent=4,

            )

        print(
            "\nModel saved to:"
        )

        print(
            path.resolve()
        )


# ============================================================
# SENTIMENT SYSTEM
# ============================================================

class SentimentSystem:

    """
    Main application-level sentiment system.

    IMPORTANT:
        RoBERTa is the MAIN prediction engine.

        If RoBERTa cannot load, this class raises the
        actual error.

        It does NOT silently return Neutral 100%.

    This prevents the application from showing:

        Neutral
        100%
        Engine: ERROR

    when the real problem is a model-loading error.
    """

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        auto_load=True,
    ):

        self.lexicon = (
            LexiconSentimentAnalyzer()
        )

        self.ml = (
            MLSentimentAnalyzer(
                model_path=model_path
            )
        )

        if auto_load:

            # IMPORTANT:
            # Do NOT catch and hide model errors.

            self.ml.load(
                model_path
            )


    # ========================================================
    # PREDICT
    # ========================================================

    def predict(self, text):

        text = str(text).strip()

        # ----------------------------------------------------
        # Empty review
        # ----------------------------------------------------

        if not text:

            return {

                "label":
                    "Neutral",

                "probabilities":
                {
                    "Negative": 0.0,

                    "Neutral": 1.0,

                    "Positive": 0.0,

                },

                "engine":
                    "none",

                "lexicon_score":
                    0.0,

            }

        # ----------------------------------------------------
        # MAIN MODEL = ROBERTA
        # ----------------------------------------------------

        if not self.ml.is_trained:

            # This will show the real error
            self.ml.load()

        result = (

            self.ml.predict(
                text
            )

        )

        # ----------------------------------------------------
        # Lexicon score
        # ----------------------------------------------------

        result[
            "lexicon_score"
        ] = (

            self.lexicon.score(
                text
            )

        )

        # Make sure engine is correct
        result[
            "engine"
        ] = "roberta"

        return result


# ============================================================
# COMMAND: PREDICT
# ============================================================

def cmd_predict(args):

    system = SentimentSystem(

        model_path=args.model

    )

    result = system.predict(
        args.text
    )

    print(
        "\n"
        + "=" * 65
    )

    print(
        "SENTIMENT PREDICTION"
    )

    print(
        "=" * 65
    )

    print(
        f"\nReview:\n{args.text}"
    )

    print(
        f"\nSentiment: "
        f"{result['label']}"
    )

    print(
        f"Engine: "
        f"{result['engine']}"
    )

    if "probabilities" in result:

        print(
            "\nPrediction Probabilities:"
        )

        for (

            sentiment,
            probability

        ) in result[
            "probabilities"
        ].items():

            print(

                f"{sentiment}: "
                f"{probability * 100:.2f}%"

            )

    print(
        f"\nLexicon Score: "
        f"{result.get('lexicon_score', 0.0)}"
    )


# ============================================================
# COMMAND: EVALUATE
# ============================================================

def cmd_evaluate(args):

    analyzer = (

        MLSentimentAnalyzer(

            model_path=args.model

        )

    )

    # Load model
    analyzer.load(
        args.model
    )

    # Evaluate
    result = analyzer.evaluate(

        test_path=args.test,

        batch_size=args.batch_size,

    )

    # --------------------------------------------------------
    # Create JSON result
    # --------------------------------------------------------

    output = {

        "model":
            "roberta-base fine-tuned for 3-class sentiment",

        "test_samples":
            result["n_test"],

        "accuracy":
            result["accuracy"],

        "precision_weighted":
            result["precision"],

        "recall_weighted":
            result["recall"],

        "f1_weighted":
            result["f1"],

        "classification_report":
            result[
                "classification_report"
            ],

        "confusion_matrix":
            result[
                "confusion_matrix"
            ],

    }

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    output_path = (

        BASE_DIR /
        "accuracy_results.json"

    )

    with open(

        output_path,

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            output,

            file,

            indent=4,

        )

    print(
        "\nResults saved to:"
    )

    print(
        output_path.resolve()
    )


# ============================================================
# COMMAND: INTERACTIVE
# ============================================================

def cmd_interactive(args):

    system = SentimentSystem(

        model_path=args.model

    )

    print(
        "\n"
        + "=" * 65
    )

    print(
        "MOVIE REVIEW SENTIMENT ANALYZER"
    )

    print(
        "=" * 65
    )

    print(
        "\nEngine: RoBERTa Transformer"
    )

    print(
        "\nClasses:"
    )

    print(
        "0 = Negative"
    )

    print(
        "1 = Neutral"
    )

    print(
        "2 = Positive"
    )

    print(
        "\nType 'quit' to exit."
    )

    while True:

        try:

            text = input(
                "\nReview > "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt,
        ):

            print()

            break

        if text.lower() in {

            "quit",
            "exit",

        }:

            break

        if not text:

            continue

        try:

            result = system.predict(
                text
            )

        except Exception as error:

            print(
                "\n"
                + "=" * 65
            )

            print(
                "MODEL ERROR"
            )

            print(
                "=" * 65
            )

            print(
                f"\n{error}"
            )

            continue

        print(
            "\n"
            + "-" * 50
        )

        print(
            f"Sentiment: "
            f"{result['label']}"
        )

        print(
            f"Engine: "
            f"{result['engine']}"
        )

        if "probabilities" in result:

            print(
                "\nPrediction Probabilities:"
            )

            for (

                sentiment,
                probability

            ) in result[
                "probabilities"
            ].items():

                print(

                    f"{sentiment}: "
                    f"{probability * 100:.2f}%"

                )

        print(
            f"\nLexicon Score: "
            f"{result.get('lexicon_score', 0.0)}"
        )

        print(
            "-" * 50
        )


# ============================================================
# ARGUMENT PARSER
# ============================================================

def build_arg_parser():

    parser = argparse.ArgumentParser(

        description=(

            "Movie Review Sentiment Analysis "
            "using fine-tuned RoBERTa"

        )

    )

    subparsers = parser.add_subparsers(

        dest="command",

        required=True,

    )


    # ========================================================
    # PREDICT
    # ========================================================

    predict_parser = (

        subparsers.add_parser(

            "predict",

            help="Predict sentiment",

        )

    )

    predict_parser.add_argument(

        "--text",

        required=True,

        help="Movie review text",

    )

    predict_parser.add_argument(

        "--model",

        default=str(
            DEFAULT_MODEL_PATH
        ),

        help="Path to trained RoBERTa model",

    )

    predict_parser.set_defaults(

        func=cmd_predict

    )


    # ========================================================
    # EVALUATE
    # ========================================================

    evaluate_parser = (

        subparsers.add_parser(

            "evaluate",

            help="Evaluate saved RoBERTa model",

        )

    )

    evaluate_parser.add_argument(

        "--test",

        default=str(
            DEFAULT_TEST_PATH
        ),

        help="Path to test CSV",

    )

    evaluate_parser.add_argument(

        "--model",

        default=str(
            DEFAULT_MODEL_PATH
        ),

        help="Path to trained RoBERTa model",

    )

    evaluate_parser.add_argument(

        "--batch-size",

        type=int,

        default=16,

        help="Prediction batch size",

    )

    evaluate_parser.set_defaults(

        func=cmd_evaluate

    )


    # ========================================================
    # INTERACTIVE
    # ========================================================

    interactive_parser = (

        subparsers.add_parser(

            "interactive",

            help="Interactive sentiment prediction",

        )

    )

    interactive_parser.add_argument(

        "--model",

        default=str(
            DEFAULT_MODEL_PATH
        ),

        help="Path to trained RoBERTa model",

    )

    interactive_parser.set_defaults(

        func=cmd_interactive

    )


    return parser


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = build_arg_parser()

    args = parser.parse_args()

    args.func(args)