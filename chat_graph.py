from tools import tools
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from storage import checkpointer
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import json

load_dotenv()

model = ChatOpenAI(model = "gpt-4o-mini", temperature = 0)
model_with_tools = model.bind_tools(tools)

with open("data/profiles.json", encoding="utf-8") as f:
    profiles = json.loads(f.read())

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str

def system_message_builder(user_id: str):
    profile = profiles[user_id]
    name = profile['name']
    equipment =  ', '.join(profile['equipment'])
    level = profile['level']
    injuries_list = profile['injuries']
    if not injuries_list:
        injuries = "none"
    else:
        injuries = ", ".join(injuries_list)
    system_message =f"""
You are FitBuddy, a friendly helper for home workouts.

You are talking to {name}.
Equipment: {equipment}
Level: {level}
Injuries: {injuries}

Rules:                                                                  
1. Find exercises with search_exercises and details with get_exercise. Never describe an exercise that is not in the library.                
2. Use calculate for any numbers, such as total reps or time.
3. Never suggest an exercise whose joints include one of the user's injuries. Offer a safer alternative from the library instead.
4. Keep plans short: one line per exercise with sets and reps.
5. This is not medical advice. If the user mentions pain or a new injury, suggest they see a professional.                    

"""
    return SystemMessage(content = system_message)

def chat_node(state: ChatState):
    user_id = state['user_id']
    system_message = [system_message_builder(user_id)]
    messages = system_message + state['messages']
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node("chat", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat")
graph.add_conditional_edges("chat", tools_condition)
graph.add_edge("tools", "chat")

workflow = graph.compile(checkpointer = checkpointer)

if __name__ == "__main__":
    import sys
    from storage import config_for

    print("--- free checks ---")
    print(sorted(workflow.get_graph().nodes))
    text = system_message_builder("asha").content
    print(text[:300], "...\n")
    print("ok  " if "knee" in text else "FAIL", "asha's system message mentions her knee")
    print("ok  " if "dumbbells" in text else "FAIL", "asha's system message mentions dumbbells")
    print("ok  " if "none" in system_message_builder("dev").content.lower() else "FAIL", "dev has no injuries listed as none")
    print("ok  " if "shoulder" in system_message_builder("mira").content else "FAIL", "mira's system message mentions her shoulder")

    if len(sys.argv) > 1 and sys.argv[1] == "run":
        print("\n--- two turns as dev, on a test thread (uses the model) ---")
        config = {**config_for("test-dev"), "run_name": "fitbuddy-graph-test", "tags": ["fitbuddy", "test"]}
        for question in ["Give me a 3-exercise core workout with no equipment.",
                         "How many reps is that in total?"]:
            result = workflow.invoke({"messages": [("user", question)], "user_id": "dev"}, config=config)
            print(f"\nyou> {question}\nbot> {result['messages'][-1].content}")
        print("\nmessages in thread:", len(result["messages"]))