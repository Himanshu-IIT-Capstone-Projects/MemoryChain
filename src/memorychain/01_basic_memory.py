import os
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from memorychain.utility.loadllm import load_llm

# Must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"


# ==========================================
# Method to retrieve session history from InMemorySaver
# ==========================================
def get_session_history(session_id: str):
    """Returns stored message history for a session from InMemorySaver."""
    config = {"configurable": {"thread_id": session_id}}
    state = agent.get_state(config)
    return state.values.get("messages", [])

# Get llm from loadllm.py file
llm = load_llm()

# ==========================================
# 2️⃣ Configure Memory Store & Agent
# ==========================================
# Create an in-memory checkpointer store for sessions
store = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="You are a friendly customer support assistant.",
    checkpointer=store,
)


# ==========================================
# 3️⃣ Interactive CLI Chat
# ==========================================
print("\n💬 CUSTOMER SUPPORT CHAT — MODERN MEMORY")
print("Type 'exit' or 'quit' to end.\n")
print("----------------------------------------")

session_id = "demo_session"

while True:
    user_input = input("👤 You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        print("\n👋 Chat ended. Thanks for testing!")
        break

    if not user_input:
        continue

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"configurable": {"thread_id": session_id}},
    )
    response = result["messages"][-1].content
    print(f"🤖 Assistant: {response}\n")


# ==========================================
# 4️⃣ Display Stored Messages
# ==========================================
print("----------------------------------------")
print("🧠 Chat Memory Contents (Modern API):\n")

history = get_session_history(session_id)
for msg in history:
    role = "USER" if msg.type == "human" else "ASSISTANT"
    print(f"{role}: {msg.content}")
