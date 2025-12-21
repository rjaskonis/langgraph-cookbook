from typing import Annotated, Literal, Any
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain.chat_models import init_chat_model
from langgraph.graph.state import StateGraph, START
from langchain.agents import AgentState
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from callbacks.token import TokenUsageCallback

load_dotenv(override=True)

class State(AgentState):
    current_task: str
    total_tokens: dict[str, int]

class TaskClassification(TypedDict):
    current_task: Annotated[Literal["none", "send_email"], "The current task. Set to 'send_email' if user wants to send email, otherwise 'none'"]

llm = init_chat_model(model="openai:gpt-4.1-nano")

def classify_intent(state: State):
    print("**classify_intent**")
    
    token_callback = TokenUsageCallback()
    
    llm_with_structured_output = llm.with_structured_output(TaskClassification)
    
    result = llm_with_structured_output.invoke(
        [SystemMessage(content="You're a helpful assistant. Classify the user's intent. If the user mentions anything related to sending an email, set current_task to 'send_email', otherwise set it to 'none'.")]
        + state["messages"],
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

    current_task = result.get("current_task", "none")
    
    return Command(
        update={
            "current_task": current_task,
            "total_tokens": total_tokens
        },
        goto="llm_call"
    )

def llm_call(state: State):
    print("**llm_call**")
    
    token_callback = TokenUsageCallback()
    
    result = llm.invoke(
        [SystemMessage(content="You're a helpful assistant. Provide a natural response to the user.")]
        + state["messages"],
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

    current_task = state.get("current_task", "none")
    
    if current_task == "send_email":
        return Command(
            update={
                "messages": [result],
                "total_tokens": total_tokens
            },
            goto="send_email_task"
        )
    else:
        return {
            "messages": [result],
            "current_task": "none",
            "total_tokens": total_tokens
        }

def send_email_task(state: State):
    print("**send_email_task**")
    
    token_callback = TokenUsageCallback()
    
    result = llm.invoke(
        [SystemMessage(content="You're helping the user send an email. Provide helpful guidance.")]
        + state["messages"],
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
        return "classify_intent"
    
    return current_task

graph = StateGraph(state_schema=State)

graph.add_node("classify_intent", classify_intent)
graph.add_node("llm_call", llm_call)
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
    agent_config = {"configurable": {"thread_id": "T1"}}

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
                "current_task": current_task,
                "total_tokens": total_tokens
            },
            config=agent_config
        )

        print("Agent:", result["messages"][-1].content)

    # Print final token summary
    final_tokens = result.get("total_tokens", {}) if result else {}
    print_token_summary(final_tokens)

if __name__ == "__main__":
    main()

