
import os
from llama_cpp import Llama

llm = Llama(model_path=os.path.expanduser("~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=2048)

messages = [{"role": "system", "content": "The user is studying machine learning. Answer in that context, briefly.If you don't know what the user is referring to, say so and ask"}]

while True:
    user = input("\nYou: ")
    if user.lower() in ("quit", "exit", "q"):
        break
    if user.lower() == "reset":
     messages = messages[:1]
     continue
    messages.append({"role": "user", "content": user})
    print(messages)    # lets you see what the model receives
    output  = llm.create_chat_completion(messages=messages, stream = True)
    parts = []
    print("AI:", end = "")
    for chunk in output:
     piece = chunk["choices"][0]["delta"].get("content", "")
     print(piece,  end="", flush=True)
     parts.append(piece)
    print()
    reply = "".join(parts)
    messages.append({"role": "assistant", "content": reply})
