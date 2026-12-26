import os
from datetime import datetime
from llama_cpp import Llama

llm = Llama(model_path=os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=2048)
LIMIT = 1700

SYSTEM = """The user is studying machine learning. Answer in that context, briefly. Use the facts about the user when answering. Expect typos and answer the most likely meaning.
You have one tool:
get_time: returns the current date and time. It takes no arguments.
Use it only when asked for the time or date. To use it, reply with ONLY this:
<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"""

messages = [{"role": "system", "content": SYSTEM}]

if os.path.exists("memory.txt"):
    with open("memory.txt") as f:
        for line in f:
            messages[0]["content"] += "\nFact about the user: " + line.strip()


def count_tokens(messages):
    total = 0
    for m in messages:
        total += len(llm.tokenize(m["content"].encode("utf-8"))) + 4
    return total

def get_time():
    return datetime.now().strftime("%A %d %B %Y, %H:%M")

def generate():
    output = llm.create_chat_completion(messages=messages, max_tokens=300, stream=True)
    parts = []
    print("AI: ", end="")
    for chunk in output:
        piece = chunk["choices"][0]["delta"].get("content", "")
        print(piece, end="", flush=True)
        parts.append(piece)
    print()
    return "".join(parts)

while True:
    user = input("\nYou: ")
    if user.lower() in ("quit", "exit", "q"):
        break
    if user.lower() == "reset":
        messages = messages[:1]
        continue
    if user.lower() == "forget":
        with open("memory.txt", "w") as f:
            pass
        messages = [{"role": "system", "content": SYSTEM}]
        continue
    if user.lower().startswith("remember "):
        messages[0]["content"] += "\nFact about the user: " + user[9:]
        with open("memory.txt", "a") as f:
            f.write(user[9:] + "\n")
        continue

    messages.append({"role": "user", "content": user})
    while count_tokens(messages) > LIMIT and len(messages) > 2:
        del messages[1]
        while len(messages) > 2 and messages[1]["role"] != "user":
            del messages[1]

    reply = generate()
    messages.append({"role": "assistant", "content": reply})

    if "<tool_call>" in reply:
        result = get_time()
        messages.append({"role": "tool", "content": result})
        reply = generate()
        messages.append({"role": "assistant", "content": reply})
