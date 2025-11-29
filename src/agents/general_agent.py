from dotenv import load_dotenv
from agents.state_agent import StatefulAgent
from langchain.agents import AgentState
from typing import Annotated, Literal
from pydantic import Field
from checkpointers import JsonCheckpointer

load_dotenv(override=True)

class GeneralAgentState(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]
    conversation_subject: Annotated[str, Field(description="The subject of the conversation with details about the person, the situation or inquiry")]
    current_task: Annotated[Literal["none", "send_email", "create_case"], Field(description="The current task the user is performing. If user mentions problems, assume create_case task")]

agent = StatefulAgent[GeneralAgentState](
    system_prompt="You are a helpful assistant named Sophia. Respond in pt-br. Do not ask questions unless it's absolutely necessary to understand something. Present yourself and ask the user's name if not provided",
    # tools=[my_tool1, my_tool2],
    # checkpointer=JsonCheckpointer(checkpoint_dir="./.checkpoints")
)