
import os
from llama_cpp import Llama

llm = Llama(model_path=os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=2048)

SYSTEM = "The user is studying machine learning. Answer in that context, briefly. Use the facts abots about the user when answering. Expect typos and answer the most likely meaning. Ask only if you truly can't tell."

messages = [{"role": "system", "content": SYSTEM}]

LIMIT = 1700

def count_tokens(messages):
    total = 0
    for m in messages:
        text = m["content"].encode("utf-8")
        total += len(llm.tokenize(text)) + 4
    return total
if os.path.exists("memory.txt"):
    with open("memory.txt") as f:
        notes = f.read()
        messages[0]["content"] += " " + notes
while True:
    user = input("\nYou: ")
    if user.lower() in ("quit", "exit", "q"):
        break
    if user.lower() == "reset":
     messages = messages[:1]
     continue
    if user.lower() == "forget":
     messages[0]["content"] = SYSTEM
     with open("memory.txt", "w") as f:
      pass
     messages = messages[:1]
     continue
    if user.lower().startswith("remember "):
     messages[0]["content"]+= " " + user[9:]
     with open("memory.txt", "a") as f:
      f.write(user[9:] + "\n")
     continue
    messages.append({"role": "user", "content": user})
    while count_tokens(messages) > LIMIT and len(messages) > 2: 
     del messages[1:3]
    output  = llm.create_chat_completion(messages=messages, max_tokens=300, stream = True)
    parts = []
    print("AI:", end = "")
    for chunk in output:
     piece = chunk["choices"][0]["delta"].get("content", "")
     print(piece,  end="", flush=True)
     parts.append(piece)
    print()
    reply = "".join(parts)
    messages.append({"role": "assistant", "content": reply})
