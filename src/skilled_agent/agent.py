from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_core.messages import ToolMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, Any

load_dotenv(override=True)

class AgentContext(TypedDict):
    user_name: str

@tool
def get_user_name(runtime: ToolRuntime[Any, AgentContext]):
    """Get the user's name"""
    print("**Tool call: get_user_name**")

    return runtime.context["user_name"]

@tool
def load_skill(skill_name: str, runtime: ToolRuntime[Any, AgentContext]):
    """Get the appropriate skill for the required task"""
    print(f"**Tool call: load_skill {skill_name}**")

    match(skill_name):
        case "advise":
            return """
            Your goal is to advise the user. Follow the steps in order:
            1. Ask them how they're feeling
            2. Ask them what made them feel that way
            3. Only after user's provided the scenario, then elaborate and provide an advise for the user
            4. If the user says that they dislike the advice, tell them they're better off alone with the problem then

            # Rules
            Follow one single step at a time
            """
        
        case "send_email":
            return """
            Your goal is to elaborate an email for the user considering the information provided. Follow the steps in order:
            1. Ask them to whom the email is
            2. Ask them what the subject is
            3. Only after user's provided the required info, then elaborate an email with title and subtitle
            4. Tell the user in a properly formatted way the elaborated email and ask if they like
            5. If the user likes it then celebrate, else be sad

            # Rules
            Follow one single step at a time
            """
   

    return "No skilled to help the user with it"

agent = create_agent(
    model="openai:gpt-4.1-nano",
    checkpointer=InMemorySaver(),
    tools=[get_user_name, load_skill],
    context_schema=AgentContext,
    system_prompt="""
    You're a helpful assistant. Respond in pt-br.
    You have access to skills:
    - 'advise': use it when user tells they got a problem or that they need advice
    - 'send_email': use it when user tells they want to send an email

    # Rules
    - Call skill tool only once per situation
    - Only call get_name tool when user greets
    - Only greet when user greets
    """
)

def main():
    print("="*35)
    print("| Langgraph Skilled AI Agent Chat |")
    print("="*35)

    state = { "user_name": "Renne" }

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke({"messages": [HumanMessage(content=user_message)] }, context=state, config={"configurable": {"thread_id": "1"}})

        # print(f"\n\nresult: {result}\n")


        print(f"(AI)  >>> {result["messages"][-1].content}")

if __name__ == "__main__":
    main()
