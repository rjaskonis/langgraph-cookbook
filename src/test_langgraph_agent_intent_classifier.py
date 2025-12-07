import json
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph
from typing import Any
from langgraph.graph import START, END, MessagesState
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from callbacks.token import TokenUsageCallback
from langgraph.checkpoint.memory import InMemorySaver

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

# class Output(BaseModel):
#     response: Annotated[str, Field(description="The response to the user")]
#     intention: Annotated[str, Field(description="The intention of the user")]

class State(MessagesState):
    intent: Annotated[Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"], Field(description="The intent of the user")]


def llm_call(state: State):
    """LLM decides whether to call a tool or not"""

    print(f"State: {state['intent'] if 'intent' in state else 'No intent'}")

    token_callback = TokenUsageCallback()

    result = {
        "messages": [
            llm_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant."
                    )
                ]
                + state["messages"],
                config={"callbacks": [token_callback]}
            ),            
        ]
    }

    print(f"Token usage: {token_callback.token_usage}")

    return result

def tool_node(state: dict):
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
    return return_value

# Conditional edge function to route to the tool node or end based upon whether the LLM made a tool call
def should_use_tool(state: State) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


def last_node(state: State) -> Literal[END]:
    print("last_node", state["intent"])

    return state

graph = StateGraph(State)

graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)
graph.add_node("last_node", last_node)

graph.add_edge(START, "llm_call")
graph.add_conditional_edges(
    "llm_call",
    should_use_tool,
    {
        "tool_node": "tool_node",
        END: END
    }
)
# graph.add_edge("tool_node", "llm_call")
graph.add_conditional_edges(
    "tool_node",
    lambda state: state["intent"],
    {
        "create_ticket": "last_node",
        "update_ticket": "llm_call",
        None: "llm_call",
    }
)

app = graph.compile(checkpointer=InMemorySaver())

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
            "messages": [HumanMessage(content=user_message)]
        }, config={"configurable": {"thread_id": "1"}})

        # for m in result["messages"]:
        #     m.pretty_print()

        print(f"(AI)  >>> {result['messages'][-1].content}")

if __name__ == "__main__":
    # test_app()
    main()