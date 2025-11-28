from agents.state_agent import StatefulAgent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import AgentState
from typing import Annotated, Literal
from pydantic import Field

# Define your state
class MyState(AgentState):
    user_name: Annotated[str, Field(description="The user's name")]
    conversation_subject: Annotated[str, Field(description="The subject of the conversation")]
    current_task: Annotated[Literal["none", "send_email", "create_case"], Field(description="The current task the user is performing. Talking about problems should be handled as cases to be created")]

# Create agent with custom prompt, tools, and memory
agent = StatefulAgent[MyState](
    system_prompt="You are a helpful assistant. Respond in pt-br. Don't ask how can I help you or anything like that. Present yourself and ask the user's name if not provided",
    # tools=[my_tool1, my_tool2],
    # checkpointer=InMemorySaver()
)

# Invoke with state context
result = agent.invoke(
    "Hello! I got a big problem to solve",
    context_state={"user_name": "John"},
    # thread_id="thread-123"  # For memory persistence
)

# print(f"result: {result}\n\n")
print(f"structured_response: {result['structured_response']}\n\n")

# Access the response
print(result["structured_response"].system_response)