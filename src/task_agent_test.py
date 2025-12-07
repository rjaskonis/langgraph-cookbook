import os
import subprocess
import tempfile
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
    name = interrupt(f"Please tell me your name")

    return f"User name: {name}!"

@tool
def create_file(filename: str, content: str) -> str:
    """Create a new file with the given content.
    Args:
        filename: Name of the file to create.
        content: Content to write to the file.
    Returns:
        Confirmation message.
    """
    print(f"Creating file: {filename} with content: {content}")
    
    # Create in a temp directory for demo purposes
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, filename)
    with open(file_path, "w") as f:
        f.write(content)
    return f"Created {file_path} successfully"


@tool
def run_command(command: str) -> str:
    """Run a shell command and return the output.
    Args:
        command: Shell command to execute.
    Returns:
        Command output.
    """
    try:
        result = subprocess.run(
            command,
            shell=True,  # noqa: S602
            capture_output=True,
            text=True,
            timeout=10,
            cwd=tempfile.gettempdir(),
        )
        if result.returncode == 0:
            return f"Command succeeded:\n{result.stdout}"
        return f"Command failed (exit code {result.returncode}):\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return "Command timed out after 10 seconds"
    except Exception as e:
        return f"Error running command: {e}"

agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[get_user_name, create_file, run_command],
    # tools=[read_file, write_file, run_tests],
    # middleware=[TodoListMiddleware()],
    # checkpointer=InMemorySaver(),
)

config = {
    "configurable": {"thread_id": "1"}
}


def main():
    print("=" * 21)
    print("| Task Agent Test |")
    print("=" * 21)

    # result = agent.invoke({"messages": [HumanMessage(content="Create a file named 'test.txt' with the content 'Hello, world!'")]}, config=config)
    result = agent.invoke({"messages": [HumanMessage(content="Ask for user's name then create a file named 'test.txt' with the content 'Hello, world!' plus the user name")]}, config=config)

    # print(f"(AI)  >>> {result['messages'][-1].content}")

    # result = agent.invoke({"messages": [HumanMessage(content="Do You know my name?")]}, config=config)

    # print(result)

    # print(f"(AI)  >>> {result['messages'][-1].content}")

    if "__interrupt__" in result:
        result_interrupt = result["__interrupt__"]
        print(f"Action pending: {result_interrupt[0].value}\n")

        user_input = input(f"(You) >>> {result_interrupt[0].value} >>> ")

        result = agent.invoke(Command(resume=user_input), config=config)
        # result = agent.invoke(Command(resume=user_name), config=config)

        print(f"result after resume: {result}")

    state = agent.get_state(config=config)

    print("\n\n", state.values)

if __name__ == "__main__":
    main()
