from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.agents import AgentState
from typing import Annotated, Any, Literal
from pydantic import Field, BaseModel
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from agents.state_agent import StatefulAgent, StateHandlerAgent
from langchain.tools import tool
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage
from utils.agent_result_parser import get_token_usage

load_dotenv(override=True)

class StructuredOutput(BaseModel):
    intention: Annotated[str, Field(description="The user's intention")]
    response: Annotated[str, Field(description="The response to the user")]

@tool(description="If not provided, request user's name")
def request_user_name() -> str:
    # Pause and collect
    user_data = interrupt(f"Please say your name")

    print('*continue*\n\n') # will immediately print after above line (won't wait resume)

    return user_data

config = {
    "configurable": {"thread_id": "user_123"}
}

agent = create_agent(
    model="openai:gpt-4.1-mini",
    # response_format=ProviderStrategy(StructuredOutput)
    tools=[request_user_name],
    checkpointer=InMemorySaver(),
    system_prompt=""""You are a friendly assistant. Respond in pt-br.
    Greet users by name if they provide it. 
    ONLY ask for name using the tool if they say a generic 'Hi' or 'Hello' without mentioning their name.
    If user says 'Ola, me chamo Renne' - respond 'Olá Renne! How can I help?' directly."""
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Ola!"}]
    # "messages": [{"role": "user", "content": "Ola, me chamo Renne"}]
}, config=config)

token_usage = get_token_usage(result)

print(f"Token usage: {token_usage}")
# # print(result["messages"][-1]) # for non structured output
print(result, "\n")

if "__interrupt__" in result:
    result_interrupt = result["__interrupt__"]
    print(f"Action pending: {result_interrupt[0].value}\n")

    result = agent.invoke(Command(resume="My name is Renne"), config=config)

    print_token_usage(result)
    print(f"result after resume: {result}")



# agent = StatefulAgent[AgentState](model="openai:gpt-4.1-mini")
# agent = StateHandlerAgent[AgentState](model="openai:gpt-4.1-mini")

# result = agent.invoke(input_message="Ola")

# print(result)
