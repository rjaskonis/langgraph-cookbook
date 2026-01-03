from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

load_dotenv(override=True)

llm = init_chat_model(model="openai:gpt-4.1-nano")

def llm_call(state):
    return {
        "messages": [
            llm.invoke(state["messages"])
        ]
    }

workflow = (
    StateGraph(AgentState)
    .add_node("llm_call", llm_call)
    .add_edge(START, "llm_call")
    # .compile()
    .compile().with_config({
        "callbacks": [LangfuseCallbackHandler()],
        "run_name": "My-Graph-1"
    })
)

def main():
    result = workflow.invoke({
        "messages": [HumanMessage(content="Hello World")]
    })

    print(result)


if __name__ == "__main__":
    main()
