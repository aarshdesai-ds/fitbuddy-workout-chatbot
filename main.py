import sys
from fitbuddy.graph.chat_graph import profiles, workflow
from langchain_core.messages import AIMessage, HumanMessage
from fitbuddy.graph.storage import config_for
from langgraph.types import Command

existing_users = list(profiles.keys())
users = ", ".join(existing_users)

if len(sys.argv) == 1:
        print(f"Usage: python main.py <user_id>\nUsers: {users}")
        sys.exit()
else:
        user_id = sys.argv[1].lower().strip()
        if not user_id:
            print(f"Usage: python main.py <user_id>\nUsers: {users}")
            sys.exit()
        elif user_id not in existing_users:
            print(f"Unknown user: {user_id}\nUsers: {users}")
            sys.exit()
        else:
            profile = profiles[user_id]
            name = profile['name']
            equipment =  ', '.join(profile['equipment']) if profile['equipment'] else "none"
            level = profile['level']
            injuries_list = profile['injuries']
            injuries = ", ".join(injuries_list) if injuries_list else "none"              
            print(f"FitBuddy for {name} (equipment: {equipment} | level: {level} | injuries: {injuries})")
            print("Type 'history' to see the conversation, 'exit' to quit.")


config = {**config_for(user_id), "run_name": "fitbuddy-chat", "tags": ["fitbuddy", "cli"], "metadata": {"user_id": user_id}}

while True:
    user_input = input("you> ").strip()
    if not user_input:
        continue
    if user_input.lower() == "exit":
        print(f"Bye, {name}!")
        break
    elif user_input.lower() == "history":
        snapshot = workflow.get_state(config).values
        messages = snapshot.get("messages",[])
        if not messages:
            print("No conversation yet.")
            continue
        print(f"--- Conversation with {name} ---")
        for position, message in enumerate(messages):
            next_message = messages[position + 1] if position + 1 < len(messages) else None

            if isinstance(message, HumanMessage):
                if message.name == "injury_guard":
                    continue
                print(f"you: {message.content}")

            elif isinstance(message, AIMessage):
                if message.tool_calls:
                    continue
                if next_message is not None and getattr(next_message, "name", None) == "injury_guard":
                    continue
                print(f"bot: {message.content}")
            else:
                continue
        print(f"--- end ---")
    else:
        try:
            result = workflow.invoke({"messages":[user_input], "user_id": user_id, "guard_retries":0}, config = config)
            while result.get("__interrupt__"):
                payload = result['__interrupt__'][0].value
                print(payload["question"])
                lines = [f" {line}" for line in payload['lines']]
                print('\n'.join(lines))
                answer = input("yes/no> ").strip().lower()
                while not answer:
                    answer = input("yes/no> ").strip().lower()
                result = workflow.invoke(Command(resume=answer), config = config)
                
            last_message = result['messages'][-1].content
            print(f"bot> {last_message}")
        except Exception:
            print("bot> Sorry, something went wrong...")


            
         
      