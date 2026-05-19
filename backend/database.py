import motor.motor_asyncio
import os
from dotenv import load_dotenv

load_dotenv()

MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
DB_NAME = "skinfuse_db"

client = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URL)
db = client[DB_NAME]

async def save_prediction(data):
    """
    Save prediction result to MongoDB
    """
    try:
        result = await db.predictions.insert_one(data)
        return str(result.inserted_id)
    except Exception as e:
        print(f"Error saving to DB: {e}")
        return None

async def get_all_results():
    """
    Retrieve all historical predictions
    """
    cursor = db.predictions.find().sort("_id", -1)
    results = await cursor.to_list(length=100)
    for res in results:
        res["_id"] = str(res["_id"])
    return results

async def get_stats():
    """
    Generate statistics for the dashboard
    """
    # This would aggregate data from DB for the graphs
    # For now, we'll return the research data requested
    return {}
