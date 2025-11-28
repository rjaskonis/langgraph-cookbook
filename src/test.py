from pydantic import BaseModel, Field
from langchain.agents import AgentState
from typing import TypedDict, Literal, Annotated
from agents.state_agent import StateHandlerAgent

class SomeState(AgentState):
    subject: Annotated[Literal["none", "send_email", "case"], Field(description="The subject of the conversation. Problems are cases")]
    # some_name:  Annotated[str, Field(description="The user's personal name")]
    user_country_name:  Annotated[str, Field(description="The country where the user lives")]
    friend_country_name:  Annotated[str, Field(description="The country where the friend lives")]
    response: Annotated[str, Field(description="The response to the user")]


# No need to define TaskOutput separately - StateHandlerAgent will create it automatically
# from SomeState, converting it to a BaseModel (excluding 'messages')

# state_handler_agent = StateHandlerAgent[SomeState](model="openai:gpt-4.1-mini")

# result = state_handler_agent.invoke({ 
#     "messages": [{"role": "user", "content": "Ola! Meu nome é Renne e moro no Brasil. Vamos falar de um problema que está acontecendo" }]
# })

result = StateHandlerAgent[SomeState]().invoke(
    input_message="Ola! sabe onde eu moro? Me amigo Fulano da Silva mora no Brasil. Vamos falar de um problema que está acontecendo",
    context_state={ "user_country_name": "France" }
)
print("result", result)
print("\n\nstructured_response", result["structured_response"])