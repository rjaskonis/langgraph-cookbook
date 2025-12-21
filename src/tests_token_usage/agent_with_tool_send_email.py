from typing import Annotated, Literal, Any
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain.chat_models import init_chat_model
from langgraph.graph.state import StateGraph, START
from langchain.agents import create_agent, AgentState
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain.tools.tool_node import ToolRuntime
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from callbacks.token import TokenUsageCallback

load_dotenv(override=True)

class State(AgentState):
    current_task: str
    total_tokens: dict[str, int]

llm = init_chat_model(model="openai:gpt-4.1-nano")

@tool
def send_email(runtime: ToolRuntime):
    """
    Call this tool when the user wants to send an email or mentions anything related to sending emails.
    """
    print("** Tool call: send_email **")

    return Command(
        update={
            "current_task": "send_email_task",
            "messages": [
                ToolMessage(
                    content="Email task identified. Ready to send email.",
                    tool_call_id=runtime.tool_call_id
                )
            ]
        }
    )

agent = create_agent(
    model="openai:gpt-4.1-nano",
    state_schema=State,
    checkpointer=InMemorySaver(),
    system_prompt="You're a helpful assistant. If the user mentions anything related to sending an email, use the send_email tool.",
    tools=[send_email]
)

agent_config = {"configurable": {"thread_id": "T1"}}

def agent_call(state: State):
    token_callback = TokenUsageCallback()
    
    result = agent.invoke(
        state, 
        config={
            **agent_config,
            "callbacks": [token_callback]
        }
    )

    # Accumulate token usage
    current_total = state.get("total_tokens", {})
    new_usage = token_callback.token_usage or {}
    
    total_tokens = {
        "prompt_tokens": current_total.get("prompt_tokens", 0) + new_usage.get("prompt_tokens", 0),
        "completion_tokens": current_total.get("completion_tokens", 0) + new_usage.get("completion_tokens", 0),
        "total_tokens": current_total.get("total_tokens", 0) + new_usage.get("total_tokens", 0)
    }

    # Check if current_task was set by the tool (via Command)
    if result.get("current_task") == "none":
        return {
            **result,
            "total_tokens": total_tokens
        }
    else:
        return Command(
            update={
                **result,
                "total_tokens": total_tokens
            },
            goto=result.get("current_task")
        )

def send_email_task(state: State):
    print("**send_email_task**")
    
    token_callback = TokenUsageCallback()
    
    result = llm.invoke(
        state["messages"],
        config={"callbacks": [token_callback]}
    )

    # Accumulate token usage
    current_total = state.get("total_tokens", {})
    new_usage = token_callback.token_usage or {}
    
    total_tokens = {
        "prompt_tokens": current_total.get("prompt_tokens", 0) + new_usage.get("prompt_tokens", 0),
        "completion_tokens": current_total.get("completion_tokens", 0) + new_usage.get("completion_tokens", 0),
        "total_tokens": current_total.get("total_tokens", 0) + new_usage.get("total_tokens", 0)
    }

    return {
        "messages": [result],
        "current_task": "none",
        "total_tokens": total_tokens
    }

def routing(state: State):
    current_task = state.get("current_task", "none")
    
    if current_task == "none":
        return "agent_call"
    
    return current_task

graph = StateGraph(state_schema=State)

graph.add_node("agent_call", agent_call)
graph.add_node("send_email_task", send_email_task)

graph.add_conditional_edges(
    START,
    routing
)

app = graph.compile(checkpointer=InMemorySaver())

def print_token_summary(total_tokens: dict[str, int]):
    """Print token usage in a pretty format."""
    print("\n" + "="*60)
    print("TOKEN USAGE SUMMARY")
    print("="*60)
    print(f"  Prompt Tokens:     {total_tokens.get('prompt_tokens', 0):,}")
    print(f"  Completion Tokens:    {total_tokens.get('completion_tokens', 0):,}")
    print(f"  Total Tokens:       {total_tokens.get('total_tokens', 0):,}")
    print("="*60 + "\n")

def main():
    result = None

    while True:
        user_input = input("You: ")

        if user_input in ["quit", "exit"]:
            break

        last_state = app.get_state(config=agent_config)
        current_task = last_state.values.get("current_task", "none")
        total_tokens = last_state.values.get("total_tokens", {})

        result = app.invoke(
            {
                "messages": [{"role": "user", "content": user_input}],
                "current_task": current_task if current_task else "none",
                "total_tokens": total_tokens if total_tokens else {}
            },
            config=agent_config
        )

        print("Agent:", result["messages"][-1].content)

    # Print final token summary
    final_tokens = result.get("total_tokens", {}) if result else {}
    print_token_summary(final_tokens)

if __name__ == "__main__":
    main()

