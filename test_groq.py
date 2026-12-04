from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq()

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": "Say Augle AI RAG auditor connected successfully!"
        }
    ]
)

print(response.choices[0].message.content)