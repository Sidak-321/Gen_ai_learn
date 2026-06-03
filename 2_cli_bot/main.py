from google import genai
from dotenv import load_dotenv
import os

# Load env variables
load_dotenv()

# Create client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Conversation memory
messages = []

print("Gemini Chatbot Started")
print("Type 'exit' to quit\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Store user message
    messages.append(f"User: {user_input}")

    # Create conversation string
    conversation = "\n".join(messages)

    # Generate response
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=conversation
    )

    ai_reply = response.text

    print("\nAI:", ai_reply, "\n")

    # Store AI reply
    messages.append(f"AI: {ai_reply}")