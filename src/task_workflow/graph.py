import sys
import pathlib
import json

src_path = pathlib.Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import asyncio
from dataclasses import dataclass
from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send
from langgraph.runtime import Runtime
from langgraph.checkpoint.memory import InMemorySaver
from decorators.langgraph import Workflow
from langgraph.checkpoint.memory import InMemorySaver
from agents.state_agent import StateHandlerAgent, StatefulAgent
from .state_model import TaskState
from langchain.agents import AgentState
# from agents.general_agent import agent as general_agent
from utils.langgraph_callbacks import NodeExecutionHandler
from pydantic import Field
from langchain_core.messages import AIMessage

# from hook_checkpointer import HookCheckpointer
# from node_callback_handler import NodeExecutionHandler

file_name = pathlib.Path(__file__).stem

# class GeneralAgentState(AgentState):
#     conversation_subject: Annotated[str, Field(description="The subject of the conversation with details about the person, the situation or inquiry")]

state_handler_agent = StateHandlerAgent[TaskState]()
general_agent = StatefulAgent[TaskState](
    system_prompt="You are a helpful assistant named Sophia. Respond in pt-br. Do not ask questions unless it's absolutely necessary to understand something. Present yourself and ask the user's name if not provided",
    checkpointer=InMemorySaver(),
    summarize_history=True
)

workflow = Workflow(state_schema=TaskState)

@workflow.node
def input(state: TaskState) -> Command[Literal["state_handler"]]:
    return Command(
        update=state,
        goto="state_handler"
    )

@workflow.node
def state_handler(state: TaskState) -> Command[Literal["router"]]:
    result = state_handler_agent.invoke(input_message=state["user_message"], context_state=state)

    response = result["structured_response"]

    # Find the AIMessage which contains usage_metadata
    ai_message = next((msg for msg in result["messages"] if isinstance(msg, AIMessage)), None)
    if ai_message and hasattr(ai_message, 'usage_metadata') and ai_message.usage_metadata:
        print(f"total_tokens: {ai_message.usage_metadata.get('total_tokens', 'N/A')}")

    parsed_state = response.model_dump()

    # print("response", parsed_state, "\n\n")

    if "next_node" in state:
        """Will do something here later"""

    return Command(
        goto="router",
        update={ **state, **parsed_state },
    )

@workflow.node
def router(state: TaskState) -> Command[Literal["none", "send_email", "create_case"]]:
    return Command(
        goto=state["current_task"],
        update=state,
    )

@workflow.node
def none(state: TaskState) -> END:
    # last_state = general_agent.get_state(config={"configurable": {"thread_id": "1"}})
    # print("last_state", json.dumps(last_state.values, default=str), "\n\n")

    # result = general_agent.invoke(input_message=state["user_message"], context_state={}, config={"configurable": {"thread_id": "1"}})
    result = general_agent.invoke(input_message=state["user_message"], context_state=state)

    ai_message = next((msg for msg in result["messages"] if isinstance(msg, AIMessage)), None)
    if ai_message and hasattr(ai_message, 'usage_metadata') and ai_message.usage_metadata:
        print(f"total_tokens: {ai_message.usage_metadata.get('total_tokens', 'N/A')}")


    response = result["structured_response"]

    parsed_state = response.model_dump()

    # print("agent.respponse", parsed_state, "\n")
    # print("agent.response.system_response", parsed_state["system_response"], "\n\n")

    return { 
        **state, 
        "system_response": parsed_state["system_response"],
        "summarized_chat_history": parsed_state["summarized_chat_history"]
    }

@workflow.node
def send_email(state: TaskState) -> Command[Literal[END]]:
    print("Sending email")

    return Command(goto=END, update=state)

@workflow.node
def create_case(state: TaskState) -> Command[Literal[END]]:
    print("Creating case")

    return Command(goto=END)

workflow.set_entry_point("input")

app = workflow.compile(checkpointer=InMemorySaver())

with open(f"{file_name}.png", "wb") as f:
    f.write(app.get_graph(xray=True).draw_mermaid_png())

async def main():
    async for chunk in app.astream(
        {"user_message": "Ola me chamo Renne. Quero enviar um email"}, 
        config={
            "configurable": {"thread_id": "1"},
            # "callbacks": [NodeExecutionHandler()]
        },
    ):
        print(chunk)

if __name__ == "__main__":
    # asyncio.run(main())
    result = asyncio.run(app.ainvoke(
        {"user_message": "Ola me chamo Renne!"}, 
        # {"user_message": "Ola me chamo Renne. Quero enviar um email"}, 
        config={
            "configurable": {"thread_id": "1"},
            # "callbacks": [NodeExecutionHandler()]
        },
    ))
    print(f"result: {result}")
    # print(f"result: {result['response']}")

    # result = asyncio.run(app.ainvoke({ "user_message": "Sabe meu nome?" }, config={"configurable": {"thread_id": "1"}}))

    # print(f"result: {result}")