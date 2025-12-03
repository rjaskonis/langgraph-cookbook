from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents import AgentState
from typing import Annotated, Any, Literal
from pydantic import Field, BaseModel

TASK_NAMES = Literal['none', 'send_email', 'create_case']

class Task(BaseModel):
    name: Annotated[TASK_NAMES, Field(description="The name of the task")]
    steps: list[str] = Field(description="List of steps to complete the task")

class State(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]
    current_task: Annotated[TASK_NAMES, Field(description="Current task informations")]
    current_task_step: Annotated[int, Field(description="Current task step")]
    task_specs: Annotated[Task, Field(description="Task informations")]


# load_dotenv(override=True)

# agent = create_agent(model="openai:gpt-4.1-mini", state_schema=AgentState)

# result = agent.invoke({ 
#     "user_name": "John Doe" ,
#     "messages": [{"role": "user", "content": "What's the weather in San Francisco? Do you know my name?"}]
# })

# print(f"result: {result}") # won't know the user's name

from agents.state_agent import StateHandlerAgent

state_handler_agent = StateHandlerAgent[State]()

result = state_handler_agent.invoke(
    input_message="\n".join([
        "Task: send email",
        "Required information: email address, subject, overall objective",
        "Steps: 1. Gather information, 2. Write email, 3. Required Human approval, 4. Send email if approved"
    ]),
    # context_state={"the motherfucker's mom's name": "John Doe"}
)

print(f"result: {result['structured_response']}") # will know the user's name