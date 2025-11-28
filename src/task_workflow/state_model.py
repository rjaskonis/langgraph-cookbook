from typing import Literal, Annotated, Any
from pydantic import Field
from langchain.agents import AgentState

class TaskState(AgentState):
    user_name: Annotated[str, Field(description="The user's personal name")]
    current_task: Annotated[Literal['none', 'send_email', 'create_case'], Field(description="The user's personal name")]
    user_message: Annotated[str, Field(exclude=True)] # Will not be parsed by state_handler_agent
    response: Annotated[str, Field(description="The response to the user")]