import sys
import pathlib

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
from agents.state_agent import StateHandlerAgent
from .state_model import TaskState

# from hook_checkpointer import HookCheckpointer
# from node_callback_handler import NodeExecutionHandler

file_name = pathlib.Path(__file__).stem

state_handler_agent = StateHandlerAgent[TaskState]()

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
    return state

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

if __name__ == "__main__":
    result = asyncio.run(app.ainvoke({ "user_message": "Ola me chamo Renne. Quero enviar um email" }, config={"configurable": {"thread_id": "1"}}))

    print(f"result: {result}")
    # print(f"result: {result['response']}")

    result = asyncio.run(app.ainvoke({ "user_message": "Sabe meu nome?" }, config={"configurable": {"thread_id": "1"}}))

    print(f"result: {result}")