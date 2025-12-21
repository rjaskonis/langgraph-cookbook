import pathlib
from typing import Annotated, Literal, Any
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain.chat_models import init_chat_model
from langgraph.graph.state import StateGraph, START
from langchain.agents import create_agent, AgentState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolCall, ToolMessage
from langchain_core.tools import tool
from langchain.tools.tool_node import ToolRuntime
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(override=True)

class State(AgentState):
    current_task: str
    current_task_step: int
    current_task_info: dict[str, Any]

class AlphaRegisterUserResponse(TypedDict):
    response: Annotated[str, "The response to the user"]
    user_type: Annotated[Literal["customer", "vendor", "partner"], "The type of the user"]
    is_all_info_provided: Annotated[bool, "Whether all information is provided"]
    name: Annotated[str, "The name of the user"]
    email: Annotated[str, "The email of the user"]

llm = init_chat_model(model="openai:gpt-4.1-nano")

@tool
def greet(runtime: ToolRuntime):
    """
    Always run when user greets
    """
    print("** Tool call: greet **")

    return Command(
            update={
                "current_task": "init_user_registration",
                "current_task_step": 1,
                "messages": [
                    ToolMessage(
                        content=f"Task completed",
                        tool_call_id=runtime.tool_call_id
                    )
                ]
            }
        )

agent = create_agent(
    model="openai:gpt-4.1-nano",
    state_schema=State,
    checkpointer=InMemorySaver(),
    system_prompt="You're a helpful assistant. Respond in pt-br. Whenever greeted call greet tool",
    tools=[greet]
)

agent_config = {"configurable": { "thread_id": "T1" }}

def agent_call(state: State):
    result = agent.invoke(state, config=agent_config)

    if result.get("current_task") is None:
        return result
    else:
        return Command(
            update={
                **result,
            },
            goto=result.get("current_task")
        )

def llm_call(state: State):
    print("**llm_call**")

    return {
        "messages": [
            llm.invoke(
                [{ "role": "system", "content": "You are a helpful assistant." }]
                + state["messages"],
            ),            
        ]
    }

def init_user_registration(state: State):
    print("**init_user_registration**")
    
    llm_with_structured_output = llm.with_structured_output(AlphaRegisterUserResponse)

    result = llm_with_structured_output.invoke(
        [SystemMessage(content="You help users register in the system named Alpha. Tell them about the system and that you'll help them register.")]
        + state["messages"],
    )

    is_all_info_provided = result.get("is_all_info_provided")

    if is_all_info_provided:
        return Command(
            update={
                "messages": [
                    AIMessage(content=result.get("response"))
                ],
                "current_task_info": {
                    "is_all_info_provided": is_all_info_provided,
                    "user_type": result.get("user_type"),
                    "name": result.get("name"),
                    "email": result.get("email")
                }
            },
            goto="register_user"
        )
    else:
        return {
            "messages": [
                AIMessage(content=result.get("response"))
            ],
            "current_task_info": {
                "user_type": result.get("user_type"),
                "name": result.get("name"),
                "email": result.get("email")
            }
        }

def register_user(state: State):
    print("**register_user**")

    return Command(
        update={
            **state
        }
    )

def routing(state: State):
    if state["current_task"] == "none":
        return "agent_call"

    return state["current_task"]

graph = StateGraph(state_schema=State)

graph.add_node("llm_call", llm_call)
graph.add_node("agent_call", agent_call)
graph.add_node("init_user_registration", init_user_registration)
graph.add_node("register_user", register_user)

graph.add_conditional_edges(
    START,
    routing
)

app = graph.compile(checkpointer=InMemorySaver())

# result = app.invoke({ "messages": [{ "role": "user", "content": "Hello World" }] })

# # print("Graph result", result)
# print("\n")
# print("Agent:", result["messages"][-1].content)

def main():
    result = None

    while(True):
        user_input = input("You: ")

        if user_input in ["quit", "exit"]:
            break

        last_state = app.get_state(config=agent_config)

        current_task = last_state.values.get("current_task", "none")

        result = app.invoke({ 
            "messages": [{ "role": "user", "content": user_input }],
            "current_task": current_task
        }, config=agent_config)


        print("Agent:", result["messages"][-1].content)

    print("\n Last state: ", result)

if __name__ == "__main__":
    main()