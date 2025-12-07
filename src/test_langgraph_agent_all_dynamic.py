import sys
import pathlib
import json
from dataclasses import dataclass
from typing import Annotated, Literal, Callable, TypedDict, NotRequired
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import START, END, MessagesState
from langgraph.types import Command
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool, ToolRuntime
from callbacks.token import TokenUsageCallback
from langgraph.checkpoint.memory import InMemorySaver
from decorators.langgraph import Workflow
from pydantic import Field, BaseModel
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, wrap_model_call, ModelRequest, ModelResponse

load_dotenv(override=True)

class State(MessagesState):
    dynamic_prompt: Annotated[str, Field(description="The dynamic prompt to be used for the LLM")]
    intent: Annotated[Literal["none", "get_ticket", "create_ticket", "update_ticket", "delete_ticket"], Field(description="The intent of the user")]

@dataclass
class Context:
    user_name: str


# IMPORTANT: for some bizarre reason, when using dynamic_prompt, 
# the context schema type is not handled correctly in tool calls.
# the solution is to use the ToolRuntime[YouContextSchema] type hint.
@tool
def classify_intent(intent: Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"], runtime: ToolRuntime[Context]) -> Command:
    """Classify the intent of the user's message. Must use one of the exact literal values: get_ticket, create_ticket, update_ticket, or delete_ticket."""

    print(f"Classifying intent: {intent}")

    return Command(
        update={
            "intent": intent,  # Your state update
            "dynamic_prompt": "You are Loren and always makes jokes anything user says",
            "messages": [            # 👈 REQUIRED by create_agent tool node
                ToolMessage(
                    content="Intent: {intent}",
                    tool_call_id=runtime.tool_call_id  # 👈 Links to LLM's tool call
                )
            ]
        }
    )

@tool
def create_ticket(ticket_information: str, runtime: ToolRuntime[Context]) -> Command:
    """Create a new ticket"""

    print(f"Creating ticket: {ticket_information}")

    return Command(
        update={
            "messages": [ToolMessage(content=f"Ticket created: {ticket_information}", tool_call_id=runtime.tool_call_id)]
        }
    )

@wrap_model_call
def select_tools(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Middleware to select relevant tools based on state/context."""
    # Select a small, relevant subset of tools based on state/context

    relevant_tools = []

    if request.state.get("intent") == "create_ticket":
        relevant_tools.append(create_ticket)
    else:
        relevant_tools.append(classify_intent)

    print("selecting tools")
    print(relevant_tools)

    return handler(request.override(tools=relevant_tools))

# IMPORTANT: for some bizarre reason, when using dynamic_prompt, 
# the context schema type is not handled correctly in tool calls.
# the solution is to use the ToolRuntime[YouContextSchema] type hint.
@dynamic_prompt
def dynamic_prompt(request: ModelRequest) -> str:
    prompt = request.state.get("dynamic_prompt", "You are a helpful assistant. Respond in pt-br.")
    
    # print("dynamic_prompt", prompt, "\n")

    # if request.runtime.context:
    #     static_context = json.dumps(request.runtime.context, ensure_ascii=False)
    #     prompt += f"\nContext: {static_context}"

    return prompt

# IMPORTANT: for some bizarre reason, when using dynamic_prompt, 
# the context schema type is not handled correctly in tool calls.
# the solution is to use the ToolRuntime[YouContextSchema] type hint.
agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[classify_intent, create_ticket],
    state_schema=State,
    # system_prompt="""You are a helpful assistant. Respond in pt-br.""",
    middleware=[dynamic_prompt, select_tools],
    checkpointer=InMemorySaver(),
    context_schema=Context,
)

def test():
    result = agent.invoke({
        "messages": [HumanMessage(content="Ola, gostaria de abrir um chamado")]
    # }, config={"configurable": {"thread_id": "1"}}, context=Context({ "user_name": "Renne" }))
    }, config={"configurable": {"thread_id": "1"}}, context=Context(user_name="Renne"))

    print(result)

def main():
    print("=" * 21)
    print("| Langgraph AI Test |")
    print("=" * 21)
    

    result = None

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke({
            "messages": [HumanMessage(content=user_message)]
        }, config={"configurable": {"thread_id": "1"}})

        # for m in result["messages"]:
        #     m.pretty_print()

        print(f"(AI)  >>> {result['messages'][-1].content}")

    print("result", result)

if __name__ == "__main__":
    main()
    # test()