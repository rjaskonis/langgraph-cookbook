from agents.general_agent import agent

def main():
    print("="*21)
    print("| Langgraph AI Chat |")
    print("="*21)

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke({ "messages": [{"role": "user", "content": user_message}] }, {"configurable": {"thread_id": "1"}})

        print(f"(AI)  >>> {result["messages"][-1].content}")

if __name__ == "__main__":
    main()