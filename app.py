from typing import Dict, List

import traceback
import ollama

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins during development
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request Model
class UserInput(BaseModel):
    message: str
    conversation_id: str


# Conversation Memory
class Conversation:
    def __init__(self):
        self.messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant."
            }
        ]


conversations: Dict[str, Conversation] = {}


def get_conversation(conversation_id: str):
    if conversation_id not in conversations:
        conversations[conversation_id] = Conversation()
    return conversations[conversation_id]


@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Backend Running"
    }


@app.post("/chat/")
def chat(user_input: UserInput):

    print("=" * 50)
    print("New Request Received")
    print("Conversation ID:", user_input.conversation_id)
    print("User:", user_input.message)

    conversation = get_conversation(user_input.conversation_id)

    conversation.messages.append(
        {
            "role": "user",
            "content": user_input.message
        }
    )

    try:

        print("Sending request to Ollama...")

        response = ollama.chat(
            model="llama3.2",
            messages=conversation.messages,
        )

        print("Response received from Ollama")

        answer = response["message"]["content"]

        conversation.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        print("Assistant:", answer)
        print("=" * 50)

        return {
            "response": answer,
            "conversation_id": user_input.conversation_id,
        }

    except Exception as e:

        print("\nERROR OCCURRED\n")
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )