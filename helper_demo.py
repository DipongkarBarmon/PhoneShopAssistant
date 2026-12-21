from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

config = types.GenerateContentConfig(
    temperature=0,
    system_instruction=(
        "Rewrite the customer's message as one short, clear English question "
        "for a phone shop. The message may be Bangla or Banglish "
        "(Bangla written in English letters). "
        "Keep the same meaning. Do NOT add any detail the customer did not say "
        "(no prices, no screen, no repair). If the message is unclear, keep it general. "
        "Output ONLY the question."
    ),
)

messages = [
    "Taka ferot kivabe pabo?",
    "amar fone venge gese, ki korbo?",
    "delivery te koto din lage Chattogram e?",
]

for message in messages:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=message, config=config
    )
    print(message, "  -->  ", response.text.strip())