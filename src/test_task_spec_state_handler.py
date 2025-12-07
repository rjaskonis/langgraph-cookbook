import json
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents import AgentState
from typing import Annotated, Any, Literal
from pydantic import Field, BaseModel
import asyncio

load_dotenv(override=True)

TASK_STEP_TYPES = Literal['action', 'require_information', 'human_approval']
TASK_NAMES = Literal['none', 'send_email', 'create_case']

class TaskStep(BaseModel):
    number: Annotated[int, Field(description="The number (order) of the task step")]
    description: Annotated[str, Field(description="The description of the task step")]
    type: Annotated[TASK_STEP_TYPES, Field(description="The type of the task step")]

class Task(BaseModel):
    name: Annotated[TASK_NAMES, Field(description="The name of the task")]
    steps:  Annotated[list[TaskStep], Field(description="List of steps to complete the task")]

class State(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]
    current_task: Annotated[TASK_NAMES, Field(description="Current task informations")]
    current_task_step: Annotated[int, Field(description="Current task step")]
    task_specs: Annotated[Task, Field(description="Task informations")]


# Example 1: Using StateHandlerAgent to parse task description
from agents.state_agent import StateHandlerAgent

state_handler_agent = StateHandlerAgent[State]()

result = state_handler_agent.invoke(
    input_message="\n".join([
        "Task: send email",
        "Required information: email address, subject, overall objective",
        "Steps: 1. Gather information, 2. Write email, 3. Required Human approval, 4. Send email if approved"
    ]),
)

print(f"Parsed state: {json.dumps(result['structured_response'].model_dump(), indent=2)}\n")

