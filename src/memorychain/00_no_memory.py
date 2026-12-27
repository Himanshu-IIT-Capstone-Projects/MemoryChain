"""
00_no_memory.py
----------------
Concept: Interactive Chatbot WITHOUT Memory

Purpose:
Let learners chat live in the terminal and see that the model forgets previous inputs.

LangChain Concept: Direct LLM call (no memory)

How to Use:
$ python 00_no_memory.py

Type messages and press Enter.
Type 'exit' or 'quit' to end the chat.
"""

import os
from dotenv import load_dotenv
from memorychain.utility.loadllm import load_llm

# Must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Get llm from loadllm.py file
llm = load_llm()

parser = StrOutputParser()

# ==========================================
# 2️⃣ Define Prompt
# ==========================================
prompt = ChatPromptTemplate.from_template(
    "You are a friendly and professional customer support assistant.\n"
    "User message: {user_message}\n"
    "Respond politely and helpfully."
)

chain = prompt | llm | parser

# ==========================================
# 3️⃣ Live Chat Loop
# ==========================================
print("\n💬 CUSTOMER SUPPORT CHAT — NO MEMORY")
print("Type 'exit' or 'quit' to end.\n")
print("----------------------------------------")

while True:
    user_input = input("👤 You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        print("\n👋 Chat ended. Thanks for testing!")
        break

    if not user_input:
        continue

    # Invoke LLM chain for each message — no memory
    response = chain.invoke({"user_message": user_input})
    print(f"🤖 Assistant: {response}\n")
