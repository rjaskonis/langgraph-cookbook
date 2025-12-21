import pathlib
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain.chat_models import init_chat_model
from langgraph.graph.state import StateGraph, START
from langchain.agents import create_agent, AgentState
from langchain_core.messages import HumanMessage, AIMessage, ToolCall, ToolMessage
from langchain_core.tools import tool
from langchain.tools.tool_node import ToolRuntime
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(override=True)

class State(AgentState):
    current_step: str

llm = init_chat_model(model="openai:gpt-4.1-nano")

@tool
def greet(runtime: ToolRuntime):
    """
    Always run when user greets
    """
    print("** Tool call: greet **")

    return Command(
            update={
                "current_step": "llm_call",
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
    return agent.invoke(state, config=agent_config)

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

def routing(state: State):
    return state["current_step"]

routes = {
    "llm_call": "llm_call",
    "agent_call": "agent_call"
}

graph = StateGraph(state_schema=State)

graph.add_node("llm_call", llm_call)
graph.add_node("agent_call", agent_call)

graph.add_conditional_edges(
    START,
    routing,
    routes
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

        current_step = last_state.values.get("current_step", "agent_call")

        result = app.invoke({ 
            "messages": [{ "role": "user", "content": user_input }],
            "current_step": current_step
        }, config=agent_config)


        print("Agent:", result["messages"][-1].content)

    print("\n Last state: ", result)

if __name__ == "__main__":
    main()