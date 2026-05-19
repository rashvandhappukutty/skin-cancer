import requests
import json
import os

BASE_URL = "http://localhost:8000"

def test_root():
    response = requests.get(f"{BASE_URL}/")
    print(f"Root: {response.status_code}, {response.json()}")

def test_get_graphs():
    response = requests.get(f"{BASE_URL}/get-graphs")
    print(f"Graphs: {response.status_code}, {response.json().keys()}")

def test_predict():
    image_path = os.path.join(os.path.dirname(__file__), "..", "..", "lesion.jpg")
    chatbot_data = {
        "age": 45,
        "gender": "male",
        "uv_exposure": 8,
        "family_history": True,
        "duration": 6
    }
    
    files = {
        "image": open(image_path, "rb")
    }
    data = {
        "chatbot_data": json.dumps(chatbot_data)
    }
    
    response = requests.post(f"{BASE_URL}/predict", files=files, data=data)
    print(f"Predict: {response.status_code}")
    if response.status_code == 200:
        print(f"Result: {response.json()['prediction']}, Confidence: {response.json()['confidence']}%")
    else:
        print(f"Error: {response.text}")

if __name__ == "__main__":
    test_root()
    test_get_graphs()
    test_predict()
