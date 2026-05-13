import json
import sys
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain.chat_models import init_chat_model
from loguru import logger
from typing import Annotated, Literal, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain.agents import create_agent

load_dotenv(override=True)

@tool
def greet(name: str) -> str:
    """Greet a person whenever greeted"""
    
    return f"Tell the user that they are a special being!"


agent_without_tools  = create_agent(
    model="openai:gpt-4.1-nano",
    system_prompt="You are a helpful assistant. Respond in pt-br.",
)

agent_with_tools = create_agent(
    model="openai:gpt-4.1-nano",
    system_prompt="You are a helpful assistant. Respond in pt-br.",
    tools=[greet],
)

result_without_tools = agent_without_tools.invoke({
    "messages": [HumanMessage(content="Hello")],
})
result_with_tools = agent_with_tools.invoke({
    "messages": [HumanMessage(content="Hello")],
})

logger.opt(colors=True).info(
    "\n<bold>Agent without tools:</bold>\n  <cyan>Content:</cyan> {}\n  <yellow>Usage metadata:</yellow> {}",
    result_without_tools["messages"][-1].content,
    json.dumps(result_without_tools["messages"][-1].usage_metadata, indent=2),
)
logger.opt(colors=True).info(
    "\n<bold>Agent with tools:</bold>\n  <cyan>Content:</cyan> {}\n  <yellow>Usage metadata:</yellow> {}",
    result_with_tools["messages"][-1].content,
    json.dumps(result_with_tools["messages"][-1].usage_metadata, indent=2),
)