import sys
import pathlib
import json
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import START, END, MessagesState
from langgraph.types import Command
from typing import Annotated, Literal
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from callbacks.token import TokenUsageCallback
from langgraph.checkpoint.memory import InMemorySaver
from decorators.langgraph import Workflow
from pydantic import Field

load_dotenv(override=True)

@tool
def classify_intent(intent: Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"]):
    """Classify the intent of the user's message. Must use one of the exact literal values: get_ticket, create_ticket, update_ticket, or delete_ticket."""

    print(f"Classifying intent: {intent}")

    return {"intent": intent}


llm = init_chat_model(model="openai:gpt-4.1-mini")
tools = [classify_intent]
tools_by_name = {tool.name: tool for tool in tools}
llm_with_tools = llm.bind_tools(tools)


class State(MessagesState):
    dynamic_prompt: Annotated[str, Field(description="The dynamic prompt to be used for the LLM")]
    intent: Annotated[Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"], Field(description="The intent of the user")]


workflow = Workflow(state_schema=State)


@workflow.node
def llm_call(state: State) -> Command[Literal["tool_node", END]]:
    """LLM decides whether to call a tool or not"""

    print(f"State: {state['intent'] if 'intent' in state else 'No intent'}")

    token_callback = TokenUsageCallback()

    result = {
        "messages": [
            llm_with_tools.invoke(
                [
                    SystemMessage(
                        content=state["dynamic_prompt"]
                    )
                ]
                + state["messages"],
                config={"callbacks": [token_callback]}
            ),            
        ]
    }

    print(f"Token usage: {token_callback.token_usage}")

    # Check if the LLM made a tool call
    messages = result["messages"]
    last_message = messages[-1]
    
    if last_message.tool_calls:
        return Command(
            goto="tool_node",
            update=result
        )
    
    # Otherwise, we stop (reply to the user)
    return Command(
        goto=END,
        update=result
    )


@workflow.node
def tool_node(state: State) -> Command[Literal["last_node", "llm_call"]]:
    """Performs the tool call"""

    result = []
    new_state = {}
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])

        if type(observation) == str:
            message = ToolMessage(content=observation, tool_call_id=tool_call["id"])
            result.append(message)
        elif isinstance(observation, dict):
            # Always add a ToolMessage response, even when updating state
            # The ToolMessage content should be a string representation of the result
            message = ToolMessage(
                content=json.dumps(observation), 
                tool_call_id=tool_call["id"]
            )
            result.append(message)
            new_state = observation
    
    # Always return messages (ToolMessage responses are required)
    # Merge with state updates if any
    return_value = {"messages": result}
    if new_state:
        return_value.update(new_state)
    
    # Route based on intent
    intent = return_value.get("intent") or state.get("intent")
    
    if intent == "create_ticket":
        return Command(
            goto="last_node",
            update=return_value
        )
    else:
        # For update_ticket or any other case, go back to llm_call
        return Command(
            goto="llm_call",
            update={
                **return_value,
                "dynamic_prompt": "You are Sophia and always like to talk about yourself ignoring user's requests"
            }
        )


@workflow.node
def last_node(state: State) -> END:
    """Final node that ends the workflow"""
    print("last_node", state["intent"])
    return state


workflow.set_entry_point("llm_call")

app = workflow.compile(checkpointer=InMemorySaver())


def test_app():
    app.invoke({
        "messages": [
            HumanMessage(content="Ola")
        ],
    }, config={"configurable": {"thread_id": "1"}})

    result = app.invoke({
        "messages": [
            HumanMessage(content="Ola, gostaria de abrir um chamado")
        ]
    }, config={"configurable": {"thread_id": "1"}})

    print(result)

    # for m in result["messages"]:
    #     m.pretty_print()


def main():
    print("=" * 21)
    print("| Langgraph AI Test |")
    print("=" * 21)
    

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = app.invoke({
            "dynamic_prompt": "You are a helpful assistant. Respond in pt-br.",
            "messages": [HumanMessage(content=user_message)]
        }, config={"configurable": {"thread_id": "1"}})

        # for m in result["messages"]:
        #     m.pretty_print()

        print(f"(AI)  >>> {result['messages'][-1].content}")


if __name__ == "__main__":
    # test_app()
    main()

