from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Load API Key
load_dotenv()

# -----------------------------
# 1️⃣ Model Setup
# -----------------------------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

# -----------------------------
# 2️⃣ JSON Output Parser
# -----------------------------
parser = JsonOutputParser()
format_instructions = parser.get_format_instructions()

# -----------------------------
# 3️⃣ Prompt Template
# -----------------------------
prompt = PromptTemplate(
    template="""
Extract the following structured information from the resume text.

{format_instructions}

Resume Text:
{resume}
""",
    input_variables=["resume"],
    partial_variables={"format_instructions": format_instructions}
)

# -----------------------------
# 4️⃣ Chain
# -----------------------------
chain = prompt | model | parser

# -----------------------------
# 5️⃣ Run
# -----------------------------
if __name__ == "__main__":
    resume_text = input("Paste Resume Text:\n")

    try:
        result = chain.invoke({"resume": resume_text})

        print("\n=== STRUCTURED RESUME DATA ===\n")
        print(result)

    except Exception as e:
        print("Parsing Error:", str(e))
