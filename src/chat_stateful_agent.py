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
from agents.state_agent import StatefulAgent
from utils.agent_result_parser import get_token_usage

load_dotenv(override=True)

class State(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]

def main():
    print("=" * 21)
    print("| Langgraph AI Chat |")
    print("=" * 21)

    state = State()
    print(state)

    agent = StatefulAgent[State](
        system_prompt="You are a helpful assistant. Respond in pt-br.",
        # checkpointer=InMemorySaver(),
    )

    # Dictionary to accumulate token usage
    total_token_usage = {"input": 0, "output": 0, "total": 0}

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke(input_message=user_message, context_state=state, config={"configurable": {"thread_id": "1"}})

        # Accumulate token usage from the result
        current_usage = get_token_usage(result)
        total_token_usage["input"] += current_usage.get("input", 0)
        total_token_usage["output"] += current_usage.get("output", 0)
        total_token_usage["total"] += current_usage.get("total", 0)

        state = result['structured_response'].model_dump()
        
        print("token usage", current_usage)
        print(f"(AI)  >>> {result['structured_response'].system_response}")

    print("\n" + "=" * 50)
    print("Total Token Usage Summary")
    print("=" * 50)
    print(f"  Input tokens:  {total_token_usage['input']:,}")
    print(f"  Output tokens: {total_token_usage['output']:,}")
    print(f"  Total tokens:  {total_token_usage['total']:,}")
    print("=" * 50)
    print("\nResult:")
    print(result)
    # state = agent.get_state(config={"configurable": {"thread_id": "1"}})

    # print(state.values)

if __name__ == "__main__":
    main()
