from typing import Literal, Annotated, Any
from pydantic import Field
from langchain.agents import AgentState

class TaskState(AgentState):
    user_name: Annotated[str, Field(description="The user's personal name")]
    current_task: Annotated[Literal['none', 'send_email', 'create_case'], Field(description="The user's personal name")]
    user_message: Annotated[str, Field(exclude=True)] # Will not be parsed by state_handler_agent
    conversation_subject: Annotated[str, Field(description="The subject of the conversation with details about the person, the situation or inquiry")]
    system_response: Annotated[str, Field(exclude=True)] # Always returned by the stateful agent
    summarized_chat_history: Annotated[str, Field(exclude=True)] # Returned by the stateful agent if summarize_history is True