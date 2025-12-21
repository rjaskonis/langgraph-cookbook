import json
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph
from typing import Any
from langgraph.graph import START, END, MessagesState
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing import Annotated, Literal, TypedDict
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from callbacks.token import TokenUsageCallback
from callbacks.prompt import PromptCaptureCallback
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(override=True)

@tool
def classify_intent(intent: Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"]):
    """Classify the intent of the user's message. Must use one of the exact literal values: get_ticket, create_ticket, update_ticket, or delete_ticket."""

    print(f"Classifying intent: {intent}")

    return {"intent": intent}

class State(TypedDict):
    strategy: Annotated[Literal["tool", "output"], Field(description="The strategy to use")]
    user_message: Annotated[str, Field(description="The user's message")]
    intent: Annotated[Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"], Field(description="The intent of the user")]
    
class Output(BaseModel):
    intent: Annotated[Literal["get_ticket", "create_ticket", "update_ticket", "delete_ticket"], Field(description="The intent of the user")]

llm = init_chat_model(model="openai:gpt-4.1-mini")
tools = [classify_intent]
tools_by_name = {tool.name: tool for tool in tools}
llm_with_tools = llm.bind_tools(tools)
llm_with_output = llm.with_structured_output(Output)


def format_and_print_prompt(prompt_callback):
    """Format and print the captured prompt information."""
    prompt_info = {}
    if prompt_callback.messages:
        # Convert messages to a readable format
        prompt_info['messages'] = [
            {
                'role': msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', 'unknown'),
                'content': msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', str(msg))
            }
            for msg in prompt_callback.messages
        ]
    elif prompt_callback.prompts:
        prompt_info['prompts'] = prompt_callback.prompts
    
    print("\n" + "="*50)
    print("Prompt Sent to API:")
    print("="*50)
    if prompt_info:
        if "messages" in prompt_info:
            for msg in prompt_info["messages"]:
                print(f"  {msg.get('role', 'unknown').upper()}: {msg.get('content', '')}")
        elif "prompts" in prompt_info:
            for i, p in enumerate(prompt_info["prompts"]):
                print(f"  Prompt {i+1}: {p}")
        else:
            print(f"  {prompt_info}")
    print("="*50)


def llm_call(state):
    if 'strategy' not in state:
        return state
        
    print(f"Calling LLM with strategy: {state['strategy']}")

    token_callback = TokenUsageCallback()
    prompt_callback = PromptCaptureCallback()

    match state["strategy"]:
        case "tool":
            result = llm_with_tools.invoke(
                state["user_message"],
                config={"callbacks": [token_callback, prompt_callback]}
            )
            print(f"Token usage: {token_callback.token_usage}")
            format_and_print_prompt(prompt_callback)
            # Convert AIMessage to dict for JSON serialization
            return {"result": result.model_dump() if hasattr(result, "model_dump") else result.dict()}

        case "structured_output":
            result = llm_with_output.invoke(
                state["user_message"],
                config={"callbacks": [token_callback, prompt_callback]}
            )
            print(f"Token usage: {token_callback.token_usage}")
            format_and_print_prompt(prompt_callback)
            # Convert Pydantic model to dict for JSON serialization
            return {"result": result.model_dump() if hasattr(result, "model_dump") else result.dict()}
            
        case _:
            raise ValueError(f"Invalid strategy: {state['strategy']}")


def tool_node(state):
    """Performs the tool call"""

    tool_calls = state["result"].get("tool_calls", [])

    for tool_call in tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        return {"result": observation}

def should_use_tool(state) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    tool_calls = state["result"].get("tool_calls", [])

    # If the LLM makes a tool call, then perform an action
    if tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

graph = StateGraph(dict[str, Any])

graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)

graph.add_edge(START, "llm_call")
graph.add_conditional_edges(
    "llm_call",
    should_use_tool,
    {
        "tool_node": "tool_node",
        END: END
    }
)
graph.add_edge("tool_node", "llm_call")
graph.add_edge("llm_call", END)

app = graph.compile()

result = app.invoke({
    "user_message": "Ola, gostaria de abrir um chamado",
    "strategy": "tool"
    # "strategy": "structured_output"
})

print(json.dumps(result, indent=4))