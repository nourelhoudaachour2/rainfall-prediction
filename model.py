import mlflow.sklearn
import pickle

# Load model from MLflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5001/")
prod_model_uri = "models:/rainfall-prediction-production@champion"
loaded_model = mlflow.sklearn.load_model(prod_model_uri)

# Save as pickle file
with open('rainfall_model.pkl', 'wb') as f:
    pickle.dump(loaded_model, f)

print("Model saved successfully!")