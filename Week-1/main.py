from dotenv import load_dotenv
import os
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

orders = {
    "A123": {"status": "Shipped"},
    "B456": {"status": "Delivered"},
    "C789": {"status": "Processing"},
    "D101": {"status": "Cancelled"},
    "E202": {"status": "Out for Delivery"}
}

def lookup_order_status(order_id: str):
    """
    Look up the current shipping status of an order using its order ID.
    """
    return orders.get(
        order_id,
        {"error": "Order not found"}
    )

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="What's the status of order A123?",
        config=types.GenerateContentConfig(
            tools=[lookup_order_status]
        )
    )

    print("\n=== RAW RESPONSE ===")
    print(response)

    print("\n=== FINAL ANSWER ===")
    print(response.text)

except Exception as e:
    print("Error:", e)