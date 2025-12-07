from typing import Literal, Annotated, Any
from pydantic import Field
from langchain.agents import AgentState
from pydantic import BaseModel

TASK_STEP_TYPES = Literal['action', 'require_information', 'human_approval']
TASK_NAMES = Literal['none', 'send_email', 'create_case']

class TaskStep(BaseModel):
    number: Annotated[int, Field(description="The number (order) of the task step")]
    description: Annotated[str, Field(description="The description of the task step")]
    type: Annotated[TASK_STEP_TYPES, Field(description="The type of the task step")]

class Task(BaseModel):
    name: Annotated[TASK_NAMES, Field(description="The name of the task")]
    steps:  Annotated[list[TaskStep], Field(description="List of steps to complete the task")]

class TaskState(AgentState):
    current_task: Annotated[TASK_NAMES, Field(description="Current task informations")]
    current_task_step: Annotated[int, Field(description="Current task step")]
    task_specs: Annotated[Task, Field(description="Task informations")]

class MainState(AgentState, TaskState):
    user_message: Annotated[str, Field(description="The user's message")]
    system_response: Annotated[str, Field(description="The system's response")]
    user_name: Annotated[str, Field(description="The user's personal name")]
    user_information: Annotated[dict[str, Any], Field(description="Any user's information")]

    # current_task: Annotated[Literal['none', 'send_email', 'create_case'], Field(description="Current task")]
    # task_metadata: Annotated[dict[str, Any], Field(exclude=True)] # Will not be parsed by state_handler_agent
    # task_steps: Annotated[dict[str, Any], Field(exclude=True)] # Will not be parsed by state_handler_agent
    # task_required_information: Annotated[dict[str, Any], Field(exclude=True)] # Will not be parsed by state_handler_agent