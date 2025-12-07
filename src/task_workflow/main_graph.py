import sys
import pathlib
import json

src_path = pathlib.Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import asyncio
from dataclasses import dataclass
from typing import TypedDict, Literal, Annotated, Any
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send
from langgraph.runtime import Runtime
from langgraph.checkpoint.memory import InMemorySaver
from decorators.langgraph import Workflow
from langgraph.checkpoint.memory import InMemorySaver
from agents.state_agent import StateHandlerAgent, StatefulAgent
from .state_model import MainState
from langchain.agents import AgentState
from agents.general_agent import agent as general_agent
from utils.langgraph_callbacks import NodeExecutionHandler
from pydantic import Field
from langchain_core.messages import AIMessage
from utils.agent_result_parser import get_token_usage

# from hook_checkpointer import HookCheckpointer
# from node_callback_handler import NodeExecutionHandler

file_name = pathlib.Path(__file__).stem

# class GeneralAgentState(AgentState):
#     conversation_subject: Annotated[str, Field(description="The subject of the conversation with details about the person, the situation or inquiry")]

state_handler_agent = StateHandlerAgent[MainState](log_usage=True)
# general_agent = StatefulAgent[MainState](
#     system_prompt="You are a helpful assistant named Sophia. Respond in pt-br. Do not ask questions unless it's absolutely necessary to understand something. Present yourself and ask the user's name if not provided",
#     checkpointer=InMemorySaver(),
#     log_usage=True,
#     # summarize_history=True
# )

# from .send_email_graph import email_app

workflow = Workflow(state_schema=MainState)

@workflow.node
def input(state: MainState) -> Command[Literal["state_handler"]]:
    return Command(
        update=state,
        goto="state_handler"
    )

@workflow.node
def state_handler(state: MainState) -> Command[Literal["router"]]:
    result = state_handler_agent.invoke(input_message=state["user_message"], context_state=state)

    response = result["structured_response"]

    parsed_state = response.model_dump()

    print("response", parsed_state, "\n\n")

    if "next_node" in state:
        """Will do something here later"""

    return Command(
        goto="router",
        update={ **state, **parsed_state },
    )

@workflow.node
def router(state: MainState) -> Command[Literal["none", "send_email", "create_case"]]:
    return Command(
        goto=state["current_task"],
        update=state,
    )

@workflow.node
def none(state: MainState) -> END:
    # last_state = general_agent.get_state(config={"configurable": {"thread_id": "1"}})
    # print("last_state", json.dumps(last_state.values, default=str), "\n\n")

    # result = general_agent.invoke(input_message=state["user_message"], context_state={}, config={"configurable": {"thread_id": "1"}})
    result = general_agent.invoke(input_message=state["user_message"], context_state=state)

    response = result["structured_response"]

    parsed_state = response.model_dump()

    print("response", parsed_state, "\n\n")
    # print("agent.response.system_response", parsed_state["system_response"], "\n\n")

    return { 
        **state, **parsed_state
    }


@workflow.node
def send_email(state: MainState) -> Command[Literal[END]]:
    """Entry point for email task - delegates to email subgraph"""

    print(f"\n[state before parse task email]: {state}\n")

    result = state_handler_agent.invoke(
        input_message="\n".join([
            "Task: send email",
            "Required information: email address, subject, overall objective",
            "Steps: 1. Gather information, 2. Write email, 3. Required Human approval, 4. Send email if approved"
        ]),
    )

    response = result["structured_response"]

    parsed_state = response.model_dump()

    print("Sending email")
    # Initialize task metadata with task_id if not present
    # task_metadata = state.get("task_metadata", {})
    # if "task_id" not in task_metadata:
    #     import uuid
    #     task_metadata["task_id"] = str(uuid.uuid4())[:8]
    
    # # Run the email subgraph
    # result = email_app.invoke(
    #     {
    #         **state,
    #         "task_metadata": task_metadata
    #     },
    #     config={"configurable": {"thread_id": f"email_task_{task_metadata['task_id']}"}}
    # )

    # print("result", json.dumps(result, indent=2, ensure_ascii=False, default=str))
    
    return Command(
        goto=END,
        update={ **state, **parsed_state}
    )

@workflow.node
def create_case(state: MainState) -> Command[Literal[END]]:
    print("Creating case")

    return Command(goto=END)

workflow.set_entry_point("input")

app = workflow.compile(checkpointer=InMemorySaver())

with open(f"{file_name}.png", "wb") as f:
    f.write(app.get_graph(xray=True).draw_mermaid_png())

# async def main():
#     async for chunk in app.astream(
#         {"user_message": "Ola me chamo Renne. Quero enviar um email"}, 
#         config={
#             "configurable": {"thread_id": "1"},
#             # "callbacks": [NodeExecutionHandler()]
#         },
#     ):
#         print(chunk)

if __name__ == "__main__":
    # asyncio.run(main())

    config = {
        "configurable": {"thread_id": "1"},
        # "callbacks": [NodeExecutionHandler()]
    }
    
    result = asyncio.run(app.ainvoke(
        # {"user_message": "Ola me chamo Renne!"}, 
        {"user_message": "Ola me chamo Renne. Quero enviar um email"}, 
        config=config,
    ))
    
    print(f"result: {result}")
    # print(f"result: {result['response']}")

    # result = asyncio.run(app.ainvoke({ "user_message": "Sabe meu nome?" }, config={"configurable": {"thread_id": "1"}}))

    # print(f"result: {result}")