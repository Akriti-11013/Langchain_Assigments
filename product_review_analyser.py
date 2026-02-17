from dotenv import load_dotenv
import os
from typing import List
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

# Load API key
load_dotenv()

# -----------------------------
# 1️⃣ Define Pydantic Model
# -----------------------------
class ReviewAnalysis(BaseModel):
    sentiment: str
    rating: int
    key_features: List[str]
    improvement_suggestions: List[str]

# -----------------------------
# 2️⃣ Model Setup
# -----------------------------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

# -----------------------------
# 3️⃣ Pydantic Parser
# -----------------------------
parser = PydanticOutputParser(pydantic_object=ReviewAnalysis)
format_instructions = parser.get_format_instructions()

# -----------------------------
# 4️⃣ Prompt Template
# -----------------------------
prompt = PromptTemplate(
    template="""
Analyze the product review below and extract structured insights.

{format_instructions}

Review:
{review}
""",
    input_variables=["review"],
    partial_variables={"format_instructions": format_instructions}
)

# -----------------------------
# 5️⃣ Chain
# -----------------------------
chain = prompt | model | parser

# -----------------------------
# 6️⃣ Run
# -----------------------------
if __name__ == "__main__":
    review_text = input("Enter Product Review:\n")

    try:
        result = chain.invoke({"review": review_text})

        print("\n=== REVIEW ANALYSIS ===\n")
        print(result)

    except Exception as e:
        print("Validation Error:", str(e))
