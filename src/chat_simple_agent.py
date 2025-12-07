import sqlite3
from email import message
from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents.middleware import SummarizationMiddleware
from pydantic import Field
from typing import Annotated
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain_core.messages import ToolMessage, HumanMessage

load_dotenv(override=True)

# Create a thread-safe SQLite connection
sqlite_checkpointer = SqliteSaver(sqlite3.connect("checkpoint.db", check_same_thread=False))

class State(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]


@tool
def get_user_name(runtime: ToolRuntime) -> str:
    """Get the user's name"""
    return runtime.state.get("user_name", "I don't know your name yet. Please tell me your name.")

@tool
def set_user_name(user_name: str, runtime: ToolRuntime) -> Command:
    """Set or update the user's name"""
    return Command(
        update={
            "user_name": user_name,  # Your state update
            "messages": [            # 👈 REQUIRED by create_agent tool node
                ToolMessage(
                    content="Nome do usuário definido como: {user_name}",
                    tool_call_id=runtime.tool_call_id  # 👈 Links to LLM's tool call
                )
            ]
        }
    )

def main():
    print("=" * 21)
    print("| Langgraph AI Chat |")
    print("=" * 21)

    agent = create_agent(
        model="openai:gpt-4.1-mini",
        tools=[get_user_name, set_user_name],
        state_schema=State,
        # checkpointer=InMemorySaver(),
        checkpointer=sqlite_checkpointer,
        system_prompt="""You are a helpful assistant. Respond in pt-br.""",
        middleware=[
            SummarizationMiddleware(
                model="gpt-4o-mini",
                messages_to_keep=5,
                max_tokens_before_summary=1000
            )
        ],
    )

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke(
            {
                # "user_name": "Renne",
                # "messages": [{"role": "user", "content": user_message}], # works the same as the HumanMessage
                "messages": [HumanMessage(content=user_message)]
            },
            config={"configurable": {"thread_id": "1"}},
        )

        # print("result", result)
        print(f"(AI)  >>> {result['messages'][-1].content}")

    state = agent.get_state(config={"configurable": {"thread_id": "1"}})

    print(state.values)

if __name__ == "__main__":
    main()
