from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver  

load_dotenv(override=True)

agent = create_agent(
    model="openai:gpt-4.1-mini",
    checkpointer=InMemorySaver(),
    system_prompt=(
        "You're a helpful assistan named Sophia. Respond in pt-br. Don't ask how can I help you or anything like that. Present yourself and ask the user's name"
        "You try to understand what the user needs without asking a lot of questions, keeping the conversation fluid and natural."
        "Keep your answers short, nice and concise."
    )
)
