from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model, after_model, wrap_model_call
from langchain.agents.structured_output import ToolStrategy
from langgraph.runtime import Runtime
from typing import Any, Callable

load_dotenv(override=True)

class State(AgentState): # the state is static for the LLM call
    user_name: str

class Output(BaseModel): # the output values will be produced by LLM call
    # response: str = Field(description="Actual response for the interaction")
    user_name: str
    subject: str

@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"About to call model with {len(state['messages'])} messages\n\n")

    print("Current state:", state)

    return { # I'm returning a state prop (only props declared in State class are valid)
        "user_name": "William Shakespeare"
    }

@after_model
def change_state(state: State, runtime: Runtime) -> dict[str, Any] | None:
    # print("after_model.state", state) # INCLUDES THE STRUCTURED RESPONSE

    return { "user_name": f"(from structured_response): {state["structured_response"].user_name}" }

agent = create_agent(
    model="openai:gpt-4.1-mini",
    # model="groq:openai/gpt-oss-120b",
    state_schema=State,
    response_format=ToolStrategy(Output),
    middleware=[
        log_before_model,
        change_state
    ],
    system_prompt=(
        "You're a helpful assistant"
        "Respond briefly in pt-br"
    ),
)

if __name__ == "__main__":
    result = agent.invoke({
        "messages": [{"role": "user", "content": "What's the weather in San Francisco? My name is Renne"}],
        "user_name": "John Doe"
    })

    print("=" * 15, "RESULT", "=" * 15)
    # print(result)
    # print(result["structured_response"])
    # print(result.get("structured_response").user_name)
    print(f'result["user_name"] (from state): {result["user_name"]}') # This is manually set to the structured response variable with the same name tho

