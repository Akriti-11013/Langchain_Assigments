from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Model Setup
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

# Output Parser
parser = StrOutputParser()

# Prompt Template
prompt = PromptTemplate(
    template="""
Analyze the paragraph below and provide:

1. A short summary (3-4 lines)
2. The detected tone (Formal / Casual / Technical)
3. An improved version of the paragraph

Paragraph:
{paragraph}

Return output as plain text only.
""",
    input_variables=["paragraph"]
)

# Chain
chain = prompt | model | parser

if __name__ == "__main__":
    paragraph = input("Enter paragraph:\n")
    result = chain.invoke({"paragraph": paragraph})

    print("\n=== OUTPUT ===\n")
    print(result)
