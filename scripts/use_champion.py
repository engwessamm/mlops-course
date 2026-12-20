"""Plays the website: it asks for @champion and never names a version."""
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://localhost:5000")

model = mlflow.sklearn.load_model("models:/ArabicSentiment@champion")
reviews = ["المنتج رائع وجودة عالية", "التوصيل اتأخر والمنتج مضروب", "عادي"]
print(model.predict(reviews))