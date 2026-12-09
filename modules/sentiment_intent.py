
import re
from collections import Counter

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Initialise VADER
sentiment_analyzer = SentimentIntensityAnalyzer()


def analyse_sentiment(text):
    """
    Analyse the sentiment of a text using VADER.
    """

    if not text or not text.strip():
        raise ValueError("No text available for sentiment analysis.")

    scores = sentiment_analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "sentiment": sentiment,
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "compound": compound
    }


def analyse_intent(text):
    """
    Identify the likely communicative intent of a document.
    """

    if not text or not text.strip():
        raise ValueError("No text available for intent analysis.")

    text = text.lower()

    intent_keywords = {
        "Informative": [
            "explains", "describes", "presents", "provides",
            "information", "overview", "introduction"
        ],

        "Analytical": [
            "analysis", "analyses", "examines", "investigates",
            "evaluates", "findings", "results", "data",
            "relationship", "correlation"
        ],

        "Persuasive": [
            "should", "must", "need to", "recommend",
            "argue", "propose", "advocate", "encourage"
        ],

        "Critical": [
            "criticism", "criticises", "criticizes", "limitations",
            "weaknesses", "challenges", "problems", "failure",
            "ineffective", "shortcomings"
        ],

        "Instructional": [
            "steps", "instructions", "procedure", "guidelines",
            "how to", "first", "next", "finally"
        ]
    }

    scores = {}

    for intent, keywords in intent_keywords.items():
        score = sum(
            len(re.findall(r"\b" + re.escape(keyword) + r"\b", text))
            for keyword in keywords
        )

        scores[intent] = score

    total_matches = sum(scores.values())

    if total_matches == 0:
        return {
            "dominant_intent": "Undetermined",
            "intent_scores": scores
        }

    dominant_intent = max(scores, key=scores.get)

    return {
        "dominant_intent": dominant_intent,
        "intent_scores": scores
    }


def analyse_document(text):
    """
    Perform sentiment and intent analysis together.
    """

    sentiment_results = analyse_sentiment(text)
    intent_results = analyse_intent(text)

    return {
        "sentiment": sentiment_results,
        "intent": intent_results
    }
