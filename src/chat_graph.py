from task_workflow.main_graph import app as workflow

def main():
    print("="*21)
    print("| Langgraph AI Chat |")
    print("="*21)

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = workflow.invoke({ "user_message": user_message }, config={"configurable": {"thread_id": "1"}})

        # print("result", result)
        print(f"(AI)  >>> {result['system_response']}")

if __name__ == "__main__":
    main()