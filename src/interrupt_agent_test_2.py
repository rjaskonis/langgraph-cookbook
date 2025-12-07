from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage, HumanMessage
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(override=True)

# NOTE: The tool state is not update after resume, so it's required to update the state manually

@tool
def get_user_name(runtime: ToolRuntime) -> str:
    """Get the user's name"""
    print("Getting user name")
    # name = interrupt(f"Please tell me your name")

    # return f"User name: {name}!"
    user_name = runtime.state.get("user_name")

    print(f"User name: {user_name}\n")

    if not user_name:
        # despite the 'raise', this wouldn't wait the resume with values at all since there's a 'if' condition
        raise interrupt(f"Please tell me your name")
        # var = interrupt(f"Please tell me your name")
        # print(f"Interrupt result: {var}") # would never execute

    return f"Hello, {user_name}!"

agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[get_user_name],
    # tools=[read_file, write_file, run_tests],
    # middleware=[TodoListMiddleware()],
    checkpointer=InMemorySaver(),
)

config = {
    "configurable": {"thread_id": "1"}
}


def main():
    print("=" * 21)
    print("| Agent interruption test 2 |")
    print("=" * 21)

    result = agent.invoke({"messages": [HumanMessage(content="Hello")]}, config=config)

    print(f"(AI)  >>> {result['messages'][-1].content}")

    result = agent.invoke({"messages": [HumanMessage(content="Do You know my name?")]}, config=config)

    # print(result)

    # print(f"(AI)  >>> {result['messages'][-1].content}")

    if "__interrupt__" in result:
        result_interrupt = result["__interrupt__"]
        print(f"Action pending: {result_interrupt[0].value}\n")

        user_name = input(f"(You) >>> {result_interrupt[0].value} >>> ")

        agent.update_state(config=config, values={"user_name": user_name})

        result = agent.invoke(Command(resume=True), config=config)
        # result = agent.invoke(Command(resume=user_name), config=config)

        print(f"result after resume: {result}")

    state = agent.get_state(config=config)

    print(state.values)

if __name__ == "__main__":
    main()
