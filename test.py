from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:8b",
    client_kwargs={"timeout": 120}
)

response = llm.invoke(
    "Explain Artificial Intelligence in simple English."
)

print(response.content)