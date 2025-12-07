from dotenv import load_dotenv
from langchain.tools import tool
from agents.state_agent import StatefulAgent
from langchain.agents import AgentState
from typing import Annotated, Literal, Any
from pydantic import Field
from checkpointers import JsonCheckpointer
from task_workflow.state_model import MainState

load_dotenv(override=True)


@tool
def register_user(user_name: str, address: str, phone_number: str) -> str:
    """Register a user in the system"""

    print(f"Registering user {user_name} with address {address} and phone number {phone_number}")
    return f"User {user_name} registered successfully"

# class GeneralAgentState(AgentState):
#     user_name: Annotated[str, Field(description="The user's name")]
#     current_task: Annotated[Literal["none", "send_email", "create_case"], Field(description="The current task the user is performing. If user mentions problems, assume create_case task")]
#     user_information: Annotated[dict[str, Any], Field(description="Any user's information")]

agent = StatefulAgent[MainState](
    # model="gemini/gemini-2.0-flash-exp",  # Or "gemini-1.5-pro"
    log_usage=True,
    tools=[register_user],
    # system_prompt="You are a helpful assistant named Sophia. Respond in pt-br. Do not ask questions unless it's absolutely necessary to understand something. Present yourself and ask the user's name if not provided",
    system_prompt="""
    # Role
    You are a helpful assistant named Sophia.

    # Rules
    - Do not ask questions unless it's absolutely necessary to understand something.

    # Instructions
    - You request users their name, their address and their phone number. After that, register them in the system.
    """,
    # tools=[my_tool1, my_tool2],
    # checkpointer=JsonCheckpointer(checkpoint_dir="./.checkpoints")
)